#!/usr/bin/env python3
"""
Minimal turret runner (single file):
Basler Mono8 -> SCRFD TRT -> MotorSerial (ESP32)

Design goals:
- Minimal knobs (only what you must set)
- Clear, “industrial” structure: config, state, threads, deterministic shutdown
"""

from __future__ import annotations

import logging
import math
import signal
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from pypylon import pylon

from scrfd_trt import SCRFD_TRT
from motor_serial import MotorSerial

# ------------------------- CONFIG -------------------------

@dataclass(frozen=True)
class Config:
    # Vision
    engine_path: str = "/home/russell/basler/models/scrfd_500m_640_fp16.engine"
    width: int = 640
    height: int = 640
    detect_hz: float = 105.0
    det_thresh: float = 0.40
    nms_thresh: float = 0.20
    max_num: int = 1  # keep 1 for turret lock behavior

    # Motor
    motor_enable: bool = True
    motor_port: Optional[str] = None
    motor_baud: int = 115200
    motor_hz: float = 120.0

    # Basic P-control mapping (normalized error [-1..1] -> steps/sec)
    kp_pan: float = 5000.0
    kp_tilt: float = 2000.0
    max_vel_pan: float = 15000.0
    max_vel_tilt: float = 8000.0

    # Minimal stability (not “tuning soup”)
    deadband: float = 0.03  # ignore tiny errors to reduce buzz
       # start 0.03–0.06
    center_alpha: float = 0.05      # EMA; start 0.20–0.35 (higher = smoother)
    max_dv_pan_per_sec: float = 70000.0  # steps/sec^2 start 50k–150k
    max_dv_tilt_per_sec: float = 60000.0


CFG = Config()

# ------------------------- LOGGING -------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s.%(msecs)03d %(levelname)s [%(threadName)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("turret")

# ------------------------- STATE -------------------------

class SharedState:
    """
    Minimal thread-safe handoff:
    - latest frame (copy made by detector)
    - latest detections (bboxes)
    """
    def __init__(self, h: int, w: int):
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

        self.frame = np.empty((h, w), dtype=np.uint8)
        self.frame_id = -1
        self.frame_ready = False

        self.bboxes = None  # (N,5) [x1,y1,x2,y2,score]
        self.det_ts = 0.0   # perf_counter seconds

    def write_frame(self, mono: np.ndarray) -> None:
        with self._cond:
            self.frame[:] = mono
            self.frame_id += 1
            self.frame_ready = True
            self._cond.notify_all()

    def wait_frame_copy(self, last_seen_id: int, timeout: float) -> Tuple[int, Optional[np.ndarray]]:
        """
        Returns (frame_id, frame_copy) or (last_seen_id, None) if no new frame.
        """
        with self._cond:
            if not self.frame_ready or self.frame_id == last_seen_id:
                self._cond.wait(timeout=timeout)
            if not self.frame_ready or self.frame_id == last_seen_id:
                return last_seen_id, None
            fid = self.frame_id
            return fid, self.frame.copy()

    def write_detection(self, bboxes) -> None:
        with self._lock:
            self.bboxes = bboxes
            self.det_ts = time.perf_counter()

    def read_detection(self):
        with self._lock:
            return self.bboxes, self.det_ts


# ------------------------- UTIL -------------------------

def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def best_center(bboxes) -> Optional[Tuple[float, float]]:
    if bboxes is None or len(bboxes) == 0:
        return None
    i = int(np.argmax(bboxes[:, 4]))
    x1, y1, x2, y2, _ = bboxes[i]
    return 0.5 * (float(x1) + float(x2)), 0.5 * (float(y1) + float(y2))


# ------------------------- IO (BASLER) -------------------------

def open_basler_first_camera() -> pylon.InstantCamera:
    tl = pylon.TlFactory.GetInstance()
    cam = pylon.InstantCamera(tl.CreateFirstDevice())
    cam.Open()
    try:
        cam.MaxNumBuffer = 2
    except Exception:
        pass
    cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    return cam


def grab_mono8(cam: pylon.InstantCamera, timeout_ms: int = 2000) -> Optional[np.ndarray]:
    grab = cam.RetrieveResult(timeout_ms, pylon.TimeoutHandling_ThrowException)
    try:
        if not grab.GrabSucceeded():
            return None
        img = grab.Array
    finally:
        grab.Release()

    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = img.astype(np.uint8)

    if img.ndim != 2:
        img = img[..., 0]
    return img


# ------------------------- THREADS -------------------------

def capture_loop(stop_evt: threading.Event, st: SharedState, cam: pylon.InstantCamera) -> None:
    try:
        while not stop_evt.is_set() and cam.IsGrabbing():
            mono = grab_mono8(cam)
            if mono is None:
                continue
            if mono.shape != (CFG.height, CFG.width):
                raise RuntimeError(f"Frame {mono.shape} != required {(CFG.height, CFG.width)}")
            st.write_frame(mono)
    finally:
        try:
            if cam.IsGrabbing():
                cam.StopGrabbing()
            cam.Close()
        except Exception:
            pass
        log.info("capture stopped")


def detect_loop(stop_evt: threading.Event, st: SharedState) -> None:
    det = SCRFD_TRT(CFG.engine_path, det_thresh=float(CFG.det_thresh), nms_thresh=float(CFG.nms_thresh))

    # warmup
    dummy = np.zeros((CFG.height, CFG.width), np.uint8)
    for _ in range(20):
        det.detect(dummy, max_num=CFG.max_num)

    period = 1.0 / float(CFG.detect_hz)
    next_t = time.perf_counter()
    last_seen = -1

    while not stop_evt.is_set():
        now = time.perf_counter()
        if now < next_t:
            time.sleep(min(0.001, next_t - now))
            continue
        next_t = now + period

        fid, frame = st.wait_frame_copy(last_seen, timeout=0.01)
        if frame is None:
            continue
        last_seen = fid

        bboxes, _kpss = det.detect(frame, max_num=CFG.max_num)
        st.write_detection(bboxes)

    log.info("detect stopped")


def motor_loop(stop_evt: threading.Event, st: SharedState) -> None:
    """
    Motor control loop with:
      (A) EMA filtering on measured center (cx, cy)
      (B) deadband on normalized error (nx, ny)
      (C) slew-rate limiting (accel limiting) on velocity commands

    This is the full implementation (drop-in replacement for your current motor_loop).
    """
    if not CFG.motor_enable:
        log.info("motor disabled")
        return

    ms = MotorSerial(port=CFG.motor_port, baud=CFG.motor_baud, reconnect=True)

    # image center (pixels)
    cx0 = CFG.width * 0.5
    cy0 = CFG.height * 0.5

    # scheduling
    period = 1.0 / float(CFG.motor_hz)
    next_t = time.perf_counter()

    # --- state variables (for filtering and limiting) ---
    cx_f: Optional[float] = None
    cy_f: Optional[float] = None
    vpan_prev = 0.0
    vtilt_prev = 0.0
    last_send = time.perf_counter()

    log.info("motor start")
    try:
        try:
            ms.open()
            log.info("motor serial open: %s @ %d", ms.port, CFG.motor_baud)
        except Exception as e:
            log.warning("motor serial not open yet: %s", e)

        while not stop_evt.is_set():
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(0.001, next_t - now))
                continue
            next_t = now + period

            # dt for slew limiting
            dt = now - last_send
            last_send = now
            if dt <= 0.0:
                dt = period
            if dt > 0.25:
                dt = 0.25  # avoid huge jumps after stalls

            # latest detection
            bboxes, _ts = st.read_detection()
            c = best_center(bboxes)

            # --- command generation ---
            if c is None:
                # no detection: command stop (simple + safe)
                vpan_cmd = 0.0
                vtilt_cmd = 0.0
            else:
                cx, cy = c

                # (A) EMA filter on center
                if cx_f is None:
                    cx_f, cy_f = cx, cy
                else:
                    a = float(CFG.center_alpha)
                    cx_f = (1.0 - a) * cx + a * cx_f
                    cy_f = (1.0 - a) * cy + a * cy_f

                # normalized error in [-1..1]
                nx = (cx_f - cx0) / cx0
                ny = (cy_f - cy0) / cy0

                # (B) deadband (kills buzz near center)
                if abs(nx) < float(CFG.deadband):
                    nx = 0.0
                if abs(ny) < float(CFG.deadband):
                    ny = 0.0

                # proportional mapping to steps/sec
                vpan_cmd = clamp(float(CFG.kp_pan) * nx, -float(CFG.max_vel_pan), float(CFG.max_vel_pan))
                vtilt_cmd = clamp(-float(CFG.kp_tilt) * ny, -float(CFG.max_vel_tilt), float(CFG.max_vel_tilt))

            # (C) slew-rate limit (accel limit) on velocity
            max_dv_pan = float(CFG.max_dv_pan_per_sec) * dt
            max_dv_tilt = float(CFG.max_dv_tilt_per_sec) * dt

            vpan = vpan_prev + clamp(vpan_cmd - vpan_prev, -max_dv_pan, +max_dv_pan)
            vtilt = vtilt_prev + clamp(vtilt_cmd - vtilt_prev, -max_dv_tilt, +max_dv_tilt)

            vpan_prev, vtilt_prev = vpan, vtilt

            # send
            try:
                ms.send_vel(vpan, vtilt)
            except Exception:
                # reconnect logic should be inside MotorSerial
                pass

    finally:
        # Always stop motors on exit
        try:
            for _ in range(3):
                try:
                    ms.send_vel(0.0, 0.0)
                except Exception:
                    pass
                time.sleep(0.02)
        finally:
            ms.close()
        log.info("motor stopped")


# ------------------------- MAIN -------------------------

def main() -> int:
    stop_evt = threading.Event()

    def on_sig(*_):
        stop_evt.set()

    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    st = SharedState(h=CFG.height, w=CFG.width)
    cam = open_basler_first_camera()

    threads = [
        threading.Thread(target=capture_loop, name="capture", args=(stop_evt, st, cam), daemon=True),
        threading.Thread(target=detect_loop, name="detect", args=(stop_evt, st), daemon=True),
        threading.Thread(target=motor_loop, name="motor", args=(stop_evt, st), daemon=True),
    ]
    for t in threads:
        t.start()

    try:
        while not stop_evt.is_set():
            time.sleep(0.2)
    finally:
        stop_evt.set()
        time.sleep(0.2)

    log.info("main stopped")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
