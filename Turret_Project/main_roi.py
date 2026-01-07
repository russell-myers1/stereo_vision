#!/usr/bin/env python3
# main.py
import time
import signal
import threading

import cv2
import numpy as np

from motor_serial import MotorSerial
from basler_camera import BaslerCamera
from jpeg_mailbox import JpegMailbox
from roi_utils import (
    compute_dynamic_roi_from_bbox,
    draw_roi_box,
    map_dets_full_to_roi_view,
    map_dets_from_roi_to_full,
)

from scrfd_trt import SCRFD_TRT  # your existing TRT wrapper that accepts Mono8

# ----------------- CONFIG -----------------
ENGINE_PATH = "/home/russell/basler/models/scrfd_500m_640_fp16.engine"

VIEW_MODE = "roi_auto"  # "full", "roi_auto", "full_with_roi_box"

INPUT_SIZE = (640, 640)   # (w, h)
DET_THRESH = 0.50
NMS_THRESH = 0.40
MAX_NUM = 1

STREAM_FPS = 20
JPEG_QUALITY = 20

# ---------- MOTOR CONTROL CONFIG ----------
MOTOR_ENABLE = True
MOTOR_PORT = None          # None => auto (/dev/ttyACM* then /dev/ttyUSB*)
MOTOR_BAUD = 115200

MOTOR_HZ = 120             # send rate to ESP32 (try 60, 100, 120)
MOTOR_ONLY_LOCK = True     # safety: only drive when ROI is LOCKed

# Proportional mapping from normalized error [-1..1] -> steps/sec
# Start conservative and increase slowly.
KP_PAN  = 2500.0
KP_TILT = 2500.0

MAX_VEL_PAN  = 6000.0      # must match / not exceed ESP32 MAX_VEL_PAN
MAX_VEL_TILT = 6000.0      # must match / not exceed ESP32 MAX_VEL_TILT

DEADBAND_NORM_X = 0.02     # normalized deadband (2% of half-width)
DEADBAND_NORM_Y = 0.02

# Smoothing to reduce jitter before it reaches motors
CENTER_EMA_ALPHA = 0.35    # bbox center smoothing (0=no smooth, 1=heavy smooth)
VEL_EMA_ALPHA    = 0.25    # velocity smoothing
# -----------------------------------------


# Shared memory mailbox for MJPEG frames
SHM_NAME = "basler_latest_jpeg"
SHM_SIZE = 2 * 1024 * 1024  # 2MB

# Ring buffer
RING_N = 3
READY_DET = 0x1
READY_PUB = 0x2
INUSE_DET = 0x1
INUSE_PUB = 0x2

# ---------- ROI TRACKING CONFIG ----------
SEARCH_HZ = 40            # full-frame reacquire rate
LOCK_HZ = 223             # ROI tracking rate (camera-limited)

LOCK_CONFIRM_FRAMES = 2   # consecutive detections to enter LOCK
LOST_TIMEOUT_MS = 350     # time without detections to fall back to SEARCH

ROI_SCALE = 2.2
ROI_MIN = 192
ROI_MAX = 640
ROI_SMOOTH_ALPHA = 0.35
# ---------------------------------------

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

stop_evt = threading.Event()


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

        self.det_frame_id = -1
        self.det_bboxes = None
        self.det_kpss = None

        self.det_mode = "SEARCH"  # "SEARCH" or "LOCK"
        self.roi = None           # (x0,y0,size) or None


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

    out = mono
    for i, bb in enumerate(bboxes):
        x1, y1, x2, y2, s = bb
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(out, (x1, y1), (x2, y2), 255, 2)
        cv2.putText(out, f"{float(s):.2f}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)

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
    Assumes dets are already sorted by score (your decode sorts desc),
    but will still pick max score safely.
    """
    if dets is None or len(dets) == 0:
        return None

    # pick best score
    best_i = int(np.argmax(dets[:, 4]))
    x1, y1, x2, y2, s = dets[best_i]
    cx = 0.5 * (float(x1) + float(x2))
    cy = 0.5 * (float(y1) + float(y2))
    return cx, cy, float(s)


# ----------------- THREADS -----------------
def capture_thread(rs: RingState, cam: BaslerCamera):
    frames = 0
    dropped = 0
    last_print = time.time()

    try:
        while not stop_evt.is_set() and cam.is_grabbing():
            mono = cam.grab_mono8()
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
        cam.close()
        print("[cap] stopped")


def detect_thread(rs: RingState, engine_path: str):
    det = SCRFD_TRT(engine_path, det_thresh=float(DET_THRESH), nms_thresh=float(NMS_THRESH))

    H, W = rs.h, rs.w
    dummy = np.zeros((H, W), np.uint8)
    for _ in range(30):
        det.detect(dummy, max_num=MAX_NUM)

    mode = "SEARCH"
    lock_hits = 0
    last_seen_ns = 0

    roi = None
    roi_resized = np.empty((INPUT_SIZE[1], INPUT_SIZE[0]), dtype=np.uint8)

    next_det_t = time.perf_counter()
    det_frames = 0
    t_det_sum = 0.0
    last_print = time.time()

    while not stop_evt.is_set():
        hz = float(SEARCH_HZ if mode == "SEARCH" else LOCK_HZ)
        det_period = 1.0 / hz if hz > 0 else 0.0

        nowp = time.perf_counter()
        if det_period > 0 and nowp < next_det_t:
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

        x0 = y0 = 0
        roi_size = INPUT_SIZE[0]

        if mode == "LOCK" and roi is not None:
            x0, y0, roi_size = roi
            roi_view = mono_ref[y0:y0 + roi_size, x0:x0 + roi_size]
            cv2.resize(roi_view, INPUT_SIZE, dst=roi_resized, interpolation=cv2.INTER_LINEAR)
            img_in = roi_resized
        else:
            img_in = mono_ref

        t0 = time.perf_counter()
        dets, kpss = det.detect(img_in, max_num=MAX_NUM)
        t1 = time.perf_counter()

        if mode == "LOCK" and roi is not None:
            dets, kpss = map_dets_from_roi_to_full(dets, kpss, x0, y0, roi_size, model_size=INPUT_SIZE[0])

        now_ns = time.time_ns()
        got = (dets is not None) and (len(dets) > 0)

        if mode == "SEARCH":
            if got:
                lock_hits += 1
                last_seen_ns = now_ns
                roi = compute_dynamic_roi_from_bbox(
                    dets[0], W, H,
                    prev_roi=roi,
                    alpha=ROI_SMOOTH_ALPHA,
                    roi_scale=ROI_SCALE,
                    roi_min=ROI_MIN,
                    roi_max=ROI_MAX
                )
                if lock_hits >= LOCK_CONFIRM_FRAMES:
                    mode = "LOCK"
            else:
                lock_hits = 0

        else:  # LOCK
            if got:
                last_seen_ns = now_ns
                roi = compute_dynamic_roi_from_bbox(
                    dets[0], W, H,
                    prev_roi=roi,
                    alpha=ROI_SMOOTH_ALPHA,
                    roi_scale=ROI_SCALE,
                    roi_min=ROI_MIN,
                    roi_max=ROI_MAX
                )
            else:
                if last_seen_ns != 0:
                    dt_ms = (now_ns - last_seen_ns) / 1e6
                    if dt_ms >= float(LOST_TIMEOUT_MS):
                        mode = "SEARCH"
                        lock_hits = 0
                        roi = None

        with rs.cond:
            rs.det_frame_id = fid
            rs.det_bboxes = dets
            rs.det_kpss = kpss
            rs.det_mode = mode
            rs.roi = roi
            rs.inuse[idx] &= ~INUSE_DET
            rs.cond.notify_all()

        det_frames += 1
        t_det_sum += (t1 - t0)

        now = time.time()
        if now - last_print >= 2.0:
            dt = now - last_print
            fps = det_frames / dt if dt > 0 else 0.0
            det_ms = (t_det_sum / max(1, det_frames)) * 1000.0
            hz_show = SEARCH_HZ if mode == "SEARCH" else LOCK_HZ
            print(f"[det] mode={mode} fps={fps:.1f} det_ms={det_ms:.2f} (target_hz={hz_show}) roi={roi}")
            det_frames = 0
            t_det_sum = 0.0
            last_print = now

    print("[det] stopped")


def publish_thread(rs: RingState, mbox: JpegMailbox, encode_params):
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
            mode = rs.det_mode
            roi = rs.roi

        t0 = time.perf_counter()

        mono_src = rs.frames[idx]

        if VIEW_MODE == "roi_auto" and mode == "LOCK" and roi is not None:
            x0, y0, s = roi
            roi_view = mono_src[y0:y0 + s, x0:x0 + s]
            mono_out = np.empty((INPUT_SIZE[1], INPUT_SIZE[0]), dtype=np.uint8)
            cv2.resize(roi_view, INPUT_SIZE, dst=mono_out, interpolation=cv2.INTER_LINEAR)

            b_view, k_view = map_dets_full_to_roi_view(bboxes, kpss, x0, y0, s, view_size=INPUT_SIZE[0])
            draw_dets_mono(mono_out, b_view, k_view)

        elif VIEW_MODE == "full_with_roi_box":
            mono_out = mono_src.copy()
            draw_roi_box(mono_out, roi)
            draw_dets_mono(mono_out, bboxes, kpss)

        else:
            mono_out = mono_src.copy()
            draw_dets_mono(mono_out, bboxes, kpss)

        ok, jpg = cv2.imencode(".jpg", mono_out, encode_params)
        if ok:
            mbox.write(jpg.tobytes(), seq=seq)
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

def motor_thread(rs: RingState):
    if not MOTOR_ENABLE:
        print("[motor] disabled")
        return

    ms = MotorSerial(port=MOTOR_PORT, baud=MOTOR_BAUD, reconnect=True)

    # filtered state (EMA)
    cx_f = None
    cy_f = None
    vpan_f = 0.0
    vtilt_f = 0.0

    send_period = 1.0 / float(MOTOR_HZ)
    next_t = time.perf_counter()

    # Use your known image size
    W = float(rs.w)
    H = float(rs.h)
    cx0 = W * 0.5
    cy0 = H * 0.5

    print("[motor] thread start")
    try:
        # Try opening once; if it fails, we keep running and retry on first send.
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

            with rs.cond:
                dets = rs.det_bboxes
                mode = rs.det_mode

            # Safety gating
            if MOTOR_ONLY_LOCK and mode != "LOCK":
                vpan_cmd = 0.0
                vtilt_cmd = 0.0
            else:
                c = compute_bbox_center(dets)
                if c is None:
                    vpan_cmd = 0.0
                    vtilt_cmd = 0.0
                else:
                    cx, cy, _ = c

                    # Smooth the measured center to reduce jitter (camera + detector)
                    if cx_f is None:
                        cx_f, cy_f = cx, cy
                    else:
                        cx_f = (1.0 - CENTER_EMA_ALPHA) * cx + CENTER_EMA_ALPHA * cx_f
                        cy_f = (1.0 - CENTER_EMA_ALPHA) * cy + CENTER_EMA_ALPHA * cy_f

                    # Pixel error
                    ex = cx_f - cx0
                    ey = cy_f - cy0

                    # Normalize to [-1..1]
                    nx = ex / cx0
                    ny = ey / cy0

                    # Deadband
                    if abs(nx) < DEADBAND_NORM_X:
                        nx = 0.0
                    if abs(ny) < DEADBAND_NORM_Y:
                        ny = 0.0

                    # Proportional mapping to steps/sec (signed)
                    vpan_cmd  = KP_PAN  * nx
                    vtilt_cmd = -KP_TILT * ny  # minus because image y increases downward

                    # Clamp to ESP32 maxima
                    vpan_cmd  = clampf(vpan_cmd,  -MAX_VEL_PAN,  MAX_VEL_PAN)
                    vtilt_cmd = clampf(vtilt_cmd, -MAX_VEL_TILT, MAX_VEL_TILT)

            # Smooth velocities (extra layer, complements ESP32 velAlpha)
            vpan_f  = (1.0 - VEL_EMA_ALPHA) * vpan_cmd  + VEL_EMA_ALPHA * vpan_f
            vtilt_f = (1.0 - VEL_EMA_ALPHA) * vtilt_cmd + VEL_EMA_ALPHA * vtilt_f

            # Send
            try:
                ms.send_vel(vpan_f, vtilt_f)
            except Exception as e:
                # Leave thread alive; will reconnect on next loop
                print(f"[motor] send error: {e}")

    finally:
        # Safety stop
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

    mbox = JpegMailbox(name=SHM_NAME, size=SHM_SIZE).create_or_attach()
    print(f"[main] shm: name={SHM_NAME} size={mbox.shm.size}")

    # Initialize blank frame once
    blank = np.zeros((INPUT_SIZE[1], INPUT_SIZE[0]), dtype=np.uint8)
    ok, jpg = cv2.imencode(".jpg", blank, [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)])
    if ok:
        mbox.write(jpg.tobytes(), seq=0)

    cam = BaslerCamera(device_index=0, max_num_buffer=2).open()
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)]

    rs = RingState(h=INPUT_SIZE[1], w=INPUT_SIZE[0])

    t_cap = threading.Thread(target=capture_thread, args=(rs, cam), daemon=True)
    t_det = threading.Thread(target=detect_thread, args=(rs, ENGINE_PATH), daemon=True)
    t_pub = threading.Thread(target=publish_thread, args=(rs, mbox, encode_params), daemon=True)

    t_cap.start()
    t_det.start()
    t_pub.start()
    
    t_motor = threading.Thread(target=motor_thread, args=(rs,), daemon=True)
    t_motor.start()

    try:
        while not stop_evt.is_set():
            time.sleep(0.2)
    finally:
        stop_evt.set()
        time.sleep(0.2)
        mbox.close()
        print("[main] stopped")


if __name__ == "__main__":
    main()
