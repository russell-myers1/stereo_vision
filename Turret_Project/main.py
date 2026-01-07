#!/usr/bin/env python3
# main.py (NO ROI) — Basler Mono8 -> SCRFD TRT (full frame) -> SHM JPEG + MotorSerial
#
# Threads:
#   - capture_thread: grabs Mono8 640x640 into a small ring buffer
#   - detect_thread: runs full-frame detection at DETECT_HZ
#   - publish_thread: draws detections and writes latest JPEG into shared memory
#   - motor_thread: converts bbox center error to vel commands and sends to ESP32
#
# Protocol to ESP32:
#   vel:<pan>,<tilt>\n   where values are steps/sec (signed)

import time
import struct
import signal
import threading
from multiprocessing import shared_memory
import queue

import cv2
import numpy as np
from pypylon import pylon

from scrfd_trt import SCRFD_TRT
from motor_serial import MotorSerial

# ----------------- CONFIG -----------------
ENGINE_PATH = "/home/russell/basler/models/scrfd_500m_640_fp16.engine"

INPUT_SIZE = (640, 640)   # (w, h) required from camera

DET_THRESH = 0.30
NMS_THRESH = 0.10
MAX_NUM    = 1            # keep 1 for turret lock behavior

# Rates
DETECT_HZ  = 120          # start 30–60 for stability tuning
STREAM_FPS = 30

JPEG_QUALITY = 40

# Shared memory mailbox
SHM_NAME = "basler_latest_jpeg"
SHM_SIZE = 2 * 1024 * 1024  # 2MB

# ---------- MOTOR CONTROL CONFIG ----------
MOTOR_ENABLE = True
MOTOR_PORT = None          # None => auto (/dev/ttyACM* then /dev/ttyUSB*)
MOTOR_BAUD = 115200

MOTOR_HZ = 120              # send rate to ESP32 (60–120 typical)
MOTOR_ONLY_WHEN_DET = True # if no detection, send 0,0
DET_HOLD_SEC = 0.008  # 150 ms hold-last when det drops

# Proportional mapping from normalized error [-1..1] -> steps/sec
# Start conservative and increase slowly.
KP_PAN  = 8000.0
KP_TILT = 3000.0

MAX_VEL_PAN  = 10000.0      # keep conservative while tuning
MAX_VEL_TILT = 6000.0

DEADBAND_NORM_X = 0.025   # increase deadband reduces jitter motion
DEADBAND_NORM_Y = 0.025

# Smoothing to reduce jitter before it reaches motors
# NOTE: This is the EMA "old weight" convention used in your earlier code:
#   filtered = (1-a)*new + a*old
CENTER_EMA_ALPHA = 0.08   # higher => smoother (slower response), lower => snappier
VEL_EMA_ALPHA    = 0.18

MAX_DV_PAN_PER_SEC  = 150000.0   # 1000 * 105
MAX_DV_TILT_PER_SEC = 110000.0   #  800 * 105


# -----------------------------------------

# Ring buffer
RING_N = 3
READY_DET = 0x1
READY_PUB = 0x2
INUSE_DET = 0x1
INUSE_PUB = 0x2
# -----------------------------------------

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

# SHM header layout:
# magic(4s) seq(u32) ts_ns(u64) jpg_len(u64) reserved(u32)
HDR_FMT  = "<4sIQQI"
HDR_SIZE = struct.calcsize(HDR_FMT)
MAGIC    = b"JPG0"

stop_evt = threading.Event()

# Latest-only detection mailbox for motor thread (do NOT allow backlog)
det_q = queue.Queue(maxsize=1)

def put_latest(q: "queue.Queue", item) -> None:
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            _ = q.get_nowait()
        except queue.Empty:
            pass
        q.put_nowait(item)



# ----------------- BASLER -----------------
def open_basler_first_camera():
    tl = pylon.TlFactory.GetInstance()
    cam = pylon.InstantCamera(tl.CreateFirstDevice())
    cam.Open()

    # Latency-friendly settings (best effort)
    try:
        cam.MaxNumBuffer = 2
    except Exception:
        pass

    cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
    return cam


def grab_mono8(cam, timeout_ms=2000):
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


# ----------------- SHM -----------------
def shm_create_or_attach():
    try:
        shm = shared_memory.SharedMemory(name=SHM_NAME, create=True, size=SHM_SIZE)
        created = True
    except FileExistsError:
        shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
        created = False

    if shm.size < SHM_SIZE:
        shm.close()
        try:
            old = shared_memory.SharedMemory(name=SHM_NAME, create=False)
            old.unlink()
            old.close()
        except Exception:
            pass
        shm = shared_memory.SharedMemory(name=SHM_NAME, create=True, size=SHM_SIZE)
        created = True

    if created:
        blank = np.zeros((INPUT_SIZE[1], INPUT_SIZE[0]), dtype=np.uint8)
        ok, jpg = cv2.imencode(".jpg", blank, [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)])
        if ok:
            write_shm(shm, jpg.tobytes(), seq=0)

    return shm, created


def write_shm(shm, jpg_bytes: bytes, seq: int):
    max_payload = shm.size - HDR_SIZE
    n = len(jpg_bytes)
    if n > max_payload:
        n = max_payload
        jpg_bytes = jpg_bytes[:n]

    ts_ns = time.time_ns()
    hdr = struct.pack(HDR_FMT, MAGIC, seq, ts_ns, n, 0)
    shm.buf[:HDR_SIZE] = hdr
    shm.buf[HDR_SIZE:HDR_SIZE + n] = jpg_bytes


# ----------------- RING -----------------
class RingState:
    def __init__(self, h, w):
        self.h = h
        self.w = w
        self.frames = [np.empty((h, w), dtype=np.uint8) for _ in range(RING_N)]
        self.frame_id = [-1] * RING_N
        self.ready = [0] * RING_N
        self.inuse = [0] * RING_N
        self.last_written_id = -1

        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

        # Latest detection results
        self.det_frame_id = -1
        self.det_bboxes = None
        self.det_kpss = None


def pick_slot_for_write(rs: RingState):
    for i in range(RING_N):
        if rs.inuse[i] == 0 and rs.ready[i] == 0:
            return i
    for i in range(RING_N):
        if rs.inuse[i] == 0:
            return i
    return None


def pick_latest_ready(rs: RingState, want_ready_bit: int, want_inuse_bit: int):
    best_i = None
    best_id = -1
    for i in range(RING_N):
        if (rs.ready[i] & want_ready_bit) and not (rs.inuse[i] & want_inuse_bit):
            fid = rs.frame_id[i]
            if fid > best_id:
                best_id = fid
                best_i = i
    return best_i


# ----------------- DRAW -----------------
def draw_dets_mono(mono, bboxes, kpss):
    if bboxes is None or len(bboxes) == 0:
        return mono

    out = mono  # in-place
    for i, bb in enumerate(bboxes):
        x1, y1, x2, y2, s = bb
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(out, (x1, y1), (x2, y2), 255, 2)
        cv2.putText(
            out,
            f"{float(s):.2f}",
            (x1, max(0, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            255,
            2,
        )
        if kpss is not None and i < len(kpss):
            for (px, py) in kpss[i]:
                cv2.circle(out, (int(px), int(py)), 2, 255, -1)

    return out


def clampf(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def compute_bbox_center(dets):
    """
    dets: (N,5) [x1,y1,x2,y2,score]
    returns (cx, cy, score) for best detection.
    """
    if dets is None or len(dets) == 0:
        return None
    best_i = int(np.argmax(dets[:, 4]))
    x1, y1, x2, y2, s = dets[best_i]
    cx = 0.5 * (float(x1) + float(x2))
    cy = 0.5 * (float(y1) + float(y2))
    return cx, cy, float(s)


# ----------------- THREADS -----------------
def capture_thread(rs: RingState, cam):
    frames = 0
    dropped = 0
    last_print = time.time()

    try:
        while not stop_evt.is_set() and cam.IsGrabbing():
            mono = grab_mono8(cam)
            if mono is None:
                continue

            if (mono.shape[1], mono.shape[0]) != INPUT_SIZE:
                raise RuntimeError(
                    f"Frame {mono.shape[1]}x{mono.shape[0]} != required {INPUT_SIZE[0]}x{INPUT_SIZE[1]}"
                )

            with rs.cond:
                idx = pick_slot_for_write(rs)
                if idx is None:
                    dropped += 1
                    continue

                rs.last_written_id += 1
                fid = rs.last_written_id

                rs.frames[idx][:] = mono
                rs.frame_id[idx] = fid
                rs.ready[idx] = READY_DET | READY_PUB
                rs.inuse[idx] = 0
                rs.cond.notify_all()

            frames += 1
            now = time.time()
            if now - last_print >= 2.0:
                dt = now - last_print
                fps = frames / dt if dt > 0 else 0.0
                print(f"[cap] fps={fps:.1f} dropped={dropped}")
                frames = 0
                dropped = 0
                last_print = now

    finally:
        try:
            if cam.IsGrabbing():
                cam.StopGrabbing()
            cam.Close()
        except Exception:
            pass
        print("[cap] stopped")


def detect_thread(rs: RingState, engine_path: str):
    det = SCRFD_TRT(engine_path, det_thresh=float(DET_THRESH), nms_thresh=float(NMS_THRESH))

    # Warmup
    H, W = rs.h, rs.w
    dummy = np.zeros((H, W), np.uint8)
    for _ in range(30):
        det.detect(dummy, max_num=MAX_NUM)

    det_period = 1.0 / float(DETECT_HZ)
    next_det_t = time.perf_counter()

    det_frames = 0
    t_det_sum = 0.0
    last_print = time.time()

    while not stop_evt.is_set():
        nowp = time.perf_counter()
        if nowp < next_det_t:
            time.sleep(min(0.001, next_det_t - nowp))
            continue
        next_det_t = nowp + det_period

        with rs.cond:
            idx = pick_latest_ready(rs, READY_DET, INUSE_DET)
            if idx is None:
                rs.cond.wait(timeout=0.01)
                continue
            fid = rs.frame_id[idx]
            rs.ready[idx] &= ~READY_DET
            rs.inuse[idx] |= INUSE_DET

        mono_ref = rs.frames[idx]

        t0 = time.perf_counter()
        bboxes, kpss = det.detect(mono_ref, max_num=MAX_NUM)
        t1 = time.perf_counter()

        # Publish for publish_thread (drawing)
        with rs.cond:
            rs.det_frame_id = fid
            rs.det_bboxes = bboxes
            rs.det_kpss = kpss
            rs.inuse[idx] &= ~INUSE_DET
            rs.cond.notify_all()

        # Publish for motor_thread (latest-only queue; no backlog)
        put_latest(det_q, (t1, fid, bboxes, kpss))

        det_frames += 1
        t_det_sum += (t1 - t0)

        now = time.time()
        if now - last_print >= 2.0:
            dt = now - last_print
            fps = det_frames / dt if dt > 0 else 0.0
            det_ms = (t_det_sum / max(1, det_frames)) * 1000.0
            print(f"[det] fps={fps:.1f} det_ms={det_ms:.2f} (target_hz={DETECT_HZ})")
            det_frames = 0
            t_det_sum = 0.0
            last_print = now

    print("[det] stopped")


def publish_thread(rs: RingState, shm, encode_params):
    pub_period = 1.0 / float(STREAM_FPS)
    next_pub_t = time.perf_counter()

    seq = 1
    pub_frames = 0
    t_pub_sum = 0.0
    last_print = time.time()

    while not stop_evt.is_set():
        nowp = time.perf_counter()
        if nowp < next_pub_t:
            time.sleep(min(0.002, next_pub_t - nowp))
            continue
        next_pub_t = nowp + pub_period

        with rs.cond:
            idx = pick_latest_ready(rs, READY_PUB, INUSE_PUB)
            if idx is None:
                rs.cond.wait(timeout=0.01)
                continue

            rs.ready[idx] &= ~READY_PUB
            rs.inuse[idx] |= INUSE_PUB

            bboxes = rs.det_bboxes
            kpss = rs.det_kpss

        t0 = time.perf_counter()

        mono_out = rs.frames[idx].copy()
        draw_dets_mono(mono_out, bboxes, kpss)

        ok, jpg = cv2.imencode(".jpg", mono_out, encode_params)
        if ok:
            write_shm(shm, jpg.tobytes(), seq=seq)
            seq += 1

        t1 = time.perf_counter()

        with rs.cond:
            rs.inuse[idx] &= ~INUSE_PUB
            rs.cond.notify_all()

        pub_frames += 1
        t_pub_sum += (t1 - t0)

        now = time.time()
        if now - last_print >= 2.0:
            dt = now - last_print
            fps = pub_frames / dt if dt > 0 else 0.0
            pub_ms = (t_pub_sum / max(1, pub_frames)) * 1000.0
            print(f"[pub] fps={fps:.1f} pub_ms={pub_ms:.2f} (stream_fps={STREAM_FPS})")
            pub_frames = 0
            t_pub_sum = 0.0
            last_print = now

    print("[pub] stopped")




import math
import time

def motor_thread(rs: RingState):
    if not MOTOR_ENABLE:
        print("[motor] disabled")
        return

    # ---------- helpers ----------
    def vel_curve(n: float, kp: float, vmax: float, gamma: float = 1.6) -> float:
        # Nonlinear: gentle near 0, strong farther out
        if n == 0.0:
            return 0.0
        return clampf(kp * math.copysign(abs(n) ** gamma, n), -vmax, vmax)

    def ema_slew_limit(v_cmd: float,
                       v_prev: float,
                       ema_alpha: float,
                       max_dv_per_sec: float,
                       dt: float) -> float:
        """
        EMA smooth commanded velocity, then dt-scaled slew-rate limit.
        v_cmd/v_prev: steps/sec
        max_dv_per_sec: (steps/sec)/sec
        """
        if dt <= 0.0:
            dt = 1e-6
        if dt > 0.25:
            dt = 0.25

        v_ema = (1.0 - ema_alpha) * v_cmd + ema_alpha * v_prev
        max_dv = max_dv_per_sec * dt
        dv = clampf(v_ema - v_prev, -max_dv, +max_dv)
        return v_prev + dv

    def send_fire_best_effort() -> bool:
        """
        Works with:
          - MotorSerial.send_fire(...)
          - MotorSerial.write_line(...)
          - or direct serial write if ms.ser exists
        Returns True if we *attempted* a send.
        """
        try:
            if hasattr(ms, "send_fire"):
                ms.send_fire(cooldown_s=0.0)
                return True
            if hasattr(ms, "write_line"):
                ms.write_line("FIRE")
                return True
            if getattr(ms, "ser", None) is not None and ms.ser.is_open:
                ms.ser.write(b"FIRE\n")
                return True
        except Exception as e:
            print(f"[motor] FIRE send error: {e}")
        return False
    # ----------------------------

    ms = MotorSerial(port=MOTOR_PORT, baud=MOTOR_BAUD, reconnect=True)

    # Filtered aim point (pixels)
    cx_f = None
    cy_f = None

    # Filtered velocities (steps/sec)
    vpan_f = 0.0
    vtilt_f = 0.0

    # Motor loop timing
    send_period = 1.0 / float(MOTOR_HZ)
    next_t = time.perf_counter()
    last_send = time.perf_counter()

    # Image center
    W = float(rs.w)
    H = float(rs.h)
    cx0 = W * 0.5
    cy0 = H * 0.5

    # ---------- Detection presence hysteresis ----------
    # (prevents det flicker from spamming acquire + choppy behavior)
    DET_ON_FRAMES  = 2   # require 2 consecutive hits to "present"
    DET_OFF_FRAMES = 3   # require 3 consecutive misses to drop "present"
    on_count = 0
    off_count = 0
    present = False
    # -----------------------------------------------

    # ---------- Light pulse behavior ----------
    LIGHT_ENABLE = True
    FIRE_PERIOD_S = 3.0    # choose 2.0–5.0
    next_pulse_t = 0.0
    # ----------------------------------------

    dbg_next = time.perf_counter()
    dbg_period = 0.2

    last_pkt = None  # (t_det, fid, bboxes, kpss)

    print("[motor] thread start")
    try:
        try:
            ms.open()
            print(f"[motor] serial open: {ms.port} @ {MOTOR_BAUD}")
        except Exception as e:
            print(f"[motor] serial not open yet: {e}")

        while not stop_evt.is_set():
            nowp = time.perf_counter()
            if nowp < next_t:
                time.sleep(min(0.001, next_t - nowp))
                continue
            next_t = nowp + send_period

            dt = nowp - last_send
            last_send = nowp
            if dt <= 0.0:
                dt = send_period

            # Drain queue to latest (NO backlog)
            try:
                while True:
                    last_pkt = det_q.get_nowait()
            except queue.Empty:
                pass

            if last_pkt is None:
                bboxes = None
            else:
                _, _, bboxes, _ = last_pkt  # we only use bboxes for motion here

            c = compute_bbox_center(bboxes)
            has_det_raw = (c is not None)

            # -------- presence hysteresis --------
            if has_det_raw:
                on_count += 1
                off_count = 0
            else:
                off_count += 1
                on_count = 0

            just_acquired = False
            if (not present) and (on_count >= DET_ON_FRAMES):
                present = True
                just_acquired = True
                next_pulse_t = 0.0  # reset schedule on acquire

            if present and (off_count >= DET_OFF_FRAMES):
                present = False
                next_pulse_t = 0.0
            # ------------------------------------

            # -------- light pulses --------
            if LIGHT_ENABLE and present:
                if just_acquired:
                    if send_fire_best_effort():
                        print("[motor] FIRE (acquire)")
                    next_pulse_t = nowp + FIRE_PERIOD_S
                elif next_pulse_t > 0.0 and nowp >= next_pulse_t:
                    if send_fire_best_effort():
                        print("[motor] FIRE (periodic)")
                    next_pulse_t = nowp + FIRE_PERIOD_S
            # ----------------------------

            # -------- motion command --------
            if c is None:
                # No detection: command 0,0 but let slew limiter ramp down smoothly
                vpan_cmd = 0.0
                vtilt_cmd = 0.0
            else:
                cx, cy, _ = c

                # Smooth measured center (EMA)
                if cx_f is None:
                    cx_f, cy_f = cx, cy
                else:
                    cx_f = (1.0 - CENTER_EMA_ALPHA) * cx + CENTER_EMA_ALPHA * cx_f
                    cy_f = (1.0 - CENTER_EMA_ALPHA) * cy + CENTER_EMA_ALPHA * cy_f

                ex = cx_f - cx0
                ey = cy_f - cy0

                nx = ex / cx0
                ny = ey / cy0

                if abs(nx) < DEADBAND_NORM_X:
                    nx = 0.0
                if abs(ny) < DEADBAND_NORM_Y:
                    ny = 0.0

                # Nonlinear mapping (same as your earlier code)
                vpan_cmd  = vel_curve(nx, KP_PAN,  MAX_VEL_PAN,  gamma=1.6)
                vtilt_cmd = -vel_curve(ny, KP_TILT, MAX_VEL_TILT, gamma=1.6)

            # dt-based EMA + slew (accel) limiting
            vpan_f = ema_slew_limit(
                v_cmd=vpan_cmd,
                v_prev=vpan_f,
                ema_alpha=VEL_EMA_ALPHA,
                max_dv_per_sec=MAX_DV_PAN_PER_SEC,
                dt=dt,
            )
            vtilt_f = ema_slew_limit(
                v_cmd=vtilt_cmd,
                v_prev=vtilt_f,
                ema_alpha=VEL_EMA_ALPHA,
                max_dv_per_sec=MAX_DV_TILT_PER_SEC,
                dt=dt,
            )

            try:
                ms.send_vel(vpan_f, vtilt_f)
            except Exception as e:
                print(f"[motor] send error: {e}")

            # Debug
            if nowp >= dbg_next:
                dbg_next = nowp + dbg_period
                print(f"[motor] raw_det={has_det_raw} present={present} vel=({vpan_f:.1f},{vtilt_f:.1f})")

    finally:
        try:
            for _ in range(3):
                try:
                    ms.send_vel(0.0, 0.0)
                except Exception:
                    pass
                time.sleep(0.02)
        finally:
            ms.close()
        print("[motor] thread stop")

# ----------------- SIGNAL -----------------
def handle_sig(*_):
    stop_evt.set()


# ----------------- MAIN -----------------
def main():
    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    shm, shm_created = shm_create_or_attach()
    print(f"[main] shm: name={SHM_NAME} size={shm.size}")

    cam = open_basler_first_camera()
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)]

    rs = RingState(h=INPUT_SIZE[1], w=INPUT_SIZE[0])

    t_cap = threading.Thread(target=capture_thread, args=(rs, cam), daemon=True)
    t_det = threading.Thread(target=detect_thread, args=(rs, ENGINE_PATH), daemon=True)
    t_pub = threading.Thread(target=publish_thread, args=(rs, shm, encode_params), daemon=True)
    t_motor = threading.Thread(target=motor_thread, args=(rs,), daemon=True)

    t_cap.start()
    t_det.start()
    t_pub.start()
    t_motor.start()

    try:
        while not stop_evt.is_set():
            time.sleep(0.2)
    finally:
        stop_evt.set()
        time.sleep(0.2)

        try:
            shm.close()
        except Exception:
            pass

        if shm_created:
            try:
                shm.unlink()
            except Exception:
                pass

        print("[main] stopped")


if __name__ == "__main__":
    main()
