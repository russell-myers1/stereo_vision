#!/usr/bin/env python3
import os
import time
import struct
import signal
import threading

import cv2
import numpy as np
import onnxruntime as ort
from pypylon import pylon
from insightface.model_zoo.scrfd import SCRFD
from multiprocessing import shared_memory

# ----------------- CONFIG -----------------
ONNX_PATH  = "/home/russell/basler/models/det_500m.onnx"
INPUT_SIZE = (640, 640)   # (w,h)
DET_THRESH = 0.45
NMS_THRESH = 0.30

# Threaded rates
DETECT_HZ  = 80           # try 30 / 40 / 60
STREAM_FPS = 20           # try 10 / 15

JPEG_QUALITY = 20

# Shared memory mailbox
SHM_NAME = "basler_latest_jpeg"
SHM_SIZE = 2 * 1024 * 1024  # 2MB (safe for 640x640 JPEGs)

# TRT cache
TRT_CACHE_DIR = "/home/russell/.cache/ort_trt"
TRT_FP16 = True
TRT_ENGINE_CACHE = True
TRT_TIMING_CACHE = True
# ------------------------------------------

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

# Header layout:
# magic(4s) seq(u32) ts_ns(u64) jpg_len(u32) reserved(u32)  => 24 bytes
HDR_FMT = "<4sIQQI"
HDR_SIZE = struct.calcsize(HDR_FMT)
MAGIC = b"JPG0"

# Ring buffer config
RING_N = 3
READY_DET = 0x1
READY_PUB = 0x2
INUSE_DET = 0x1
INUSE_PUB = 0x2

stop_evt = threading.Event()


def open_basler_first_camera():
    tl = pylon.TlFactory.GetInstance()
    cam = pylon.InstantCamera(tl.CreateFirstDevice())
    cam.Open()

    # Low-latency buffering (best effort)
    try:
        cam.MaxNumBuffer = 2
    except Exception:
        pass

    # Optional: limit camera FPS if supported (reduces CPU pressure)
    # try:
    #     cam.AcquisitionFrameRateEnable.SetValue(True)
    #     cam.AcquisitionFrameRate.SetValue(60.0)
    # except Exception:
    #     pass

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


def draw_dets_mono(mono, bboxes, kpss):
    if bboxes is None or len(bboxes) == 0:
        return mono
    out = mono
    for bb in bboxes:
        x1, y1, x2, y2, s = bb
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(out, (x1, y1), (x2, y2), 255, 2)
        cv2.putText(out, f"{float(s):.2f}", (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, 255, 2)
    return out


def _find_ort_session(det_obj):
    for attr in ("session", "sess", "_session", "model", "_model"):
        if hasattr(det_obj, attr):
            maybe = getattr(det_obj, attr)
            if hasattr(maybe, "set_providers") and hasattr(maybe, "get_providers"):
                return maybe
    for _, v in vars(det_obj).items():
        if hasattr(v, "set_providers") and hasattr(v, "get_providers"):
            return v
    return None


def force_trt_cuda(det_obj):
    sess = _find_ort_session(det_obj)
    print("ORT available providers:", ort.get_available_providers())
    if sess is None:
        print("Could not locate ORT session inside SCRFD wrapper.")
        return

    os.makedirs(TRT_CACHE_DIR, exist_ok=True)

    trt_opts = {
        "trt_fp16_enable": bool(TRT_FP16),
        "trt_engine_cache_enable": bool(TRT_ENGINE_CACHE),
        "trt_engine_cache_path": TRT_CACHE_DIR,
        "trt_timing_cache_enable": bool(TRT_TIMING_CACHE),
        "trt_timing_cache_path": TRT_CACHE_DIR,
    }
    cuda_opts = {"device_id": 0}

    providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    provider_options = [trt_opts, cuda_opts, {}]

    print("SCRFD session providers (before):", sess.get_providers())
    sess.set_providers(providers=providers, provider_options=provider_options)
    print("SCRFD session providers (after): ", sess.get_providers())
    print("TRT cache dir:", TRT_CACHE_DIR)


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


def handle_sig(*_):
    stop_evt.set()


class RingState:
    def __init__(self, h, w):
        self.h = h
        self.w = w
        self.frames = [np.empty((h, w), dtype=np.uint8) for _ in range(RING_N)]
        self.frame_id = [-1] * RING_N
        self.ready = [0] * RING_N   # bitmask: READY_DET/READY_PUB
        self.inuse = [0] * RING_N   # bitmask: INUSE_DET/INUSE_PUB
        self.last_written_id = -1

        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

        # Latest detection results (associated with a frame_id)
        self.det_frame_id = -1
        self.det_bboxes = None
        self.det_kpss = None


def pick_slot_for_write(rs: RingState):
    """
    Prefer a truly free slot (not inuse, and no pending ready).
    If none, allow overwriting a slot that is not inuse (dropping pending consumers).
    If all slots are inuse, return None (drop this frame).
    """
    # best: not inuse and no pending ready
    for i in range(RING_N):
        if rs.inuse[i] == 0 and rs.ready[i] == 0:
            return i
    # next: not inuse (even if ready -> will drop pending)
    for i in range(RING_N):
        if rs.inuse[i] == 0:
            return i
    return None


def pick_latest_ready(rs: RingState, want_ready_bit: int, want_inuse_bit: int):
    """
    Pick the slot with the highest frame_id that has ready_bit set and is not already inuse by this consumer.
    """
    best_i = None
    best_id = -1
    for i in range(RING_N):
        if (rs.ready[i] & want_ready_bit) and not (rs.inuse[i] & want_inuse_bit):
            fid = rs.frame_id[i]
            if fid > best_id:
                best_id = fid
                best_i = i
    return best_i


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
                    f"Camera frame size {mono.shape[1]}x{mono.shape[0]} "
                    f"does not match required {INPUT_SIZE[0]}x{INPUT_SIZE[1]}"
                )

            with rs.cond:
                idx = pick_slot_for_write(rs)
                if idx is None:
                    dropped += 1
                    continue

                rs.last_written_id += 1
                fid = rs.last_written_id

                rs.frames[idx][:] = mono  # write into ring buffer
                rs.frame_id[idx] = fid
                rs.ready[idx] = READY_DET | READY_PUB  # both consumers should see it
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


def detect_thread(rs: RingState, det: SCRFD):
    H, W = rs.h, rs.w
    frame_det = np.empty((H, W, 3), dtype=np.uint8)

    det_period = 1.0 / float(DETECT_HZ)
    next_det_t = time.perf_counter()

    det_frames = 0
    t_det_sum = 0.0
    last_print = time.time()

    while not stop_evt.is_set():
        # Rate control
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

        # Prepare 3-channel input without cvtColor, reusing buffer
        mono_ref = rs.frames[idx]  # safe: slot is inuse by detector

        frame_det[..., 0] = mono_ref
        frame_det[..., 1] = mono_ref
        frame_det[..., 2] = mono_ref

        t0 = time.perf_counter()
        bboxes, kpss = det.detect(frame_det, INPUT_SIZE, 1)
        t1 = time.perf_counter()

        with rs.cond:
            rs.det_frame_id = fid
            rs.det_bboxes = bboxes
            rs.det_kpss = kpss
            rs.inuse[idx] &= ~INUSE_DET
            rs.cond.notify_all()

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
                # If no fresh publish-ready slot, you can still publish the latest frame by ignoring READY_PUB.
                # For now: wait briefly.
                rs.cond.wait(timeout=0.01)
                continue

            fid = rs.frame_id[idx]
            rs.ready[idx] &= ~READY_PUB
            rs.inuse[idx] |= INUSE_PUB

            # Snapshot latest dets (may be for an older/newer fid; acceptable for a viewer)
            bboxes = rs.det_bboxes
            kpss = rs.det_kpss

        # Work outside lock; slot protected by INUSE_PUB
        t0 = time.perf_counter()

        mono_out = rs.frames[idx].copy()  # copy so we can draw without touching ring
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


def main():
    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    shm, shm_created = shm_create_or_attach()
    print(f"[vision] shared memory: name={SHM_NAME} size={shm.size}")

    det = SCRFD(ONNX_PATH)
    det.prepare(ctx_id=0, input_size=INPUT_SIZE)
    force_trt_cuda(det)

    det.nms_thresh = float(NMS_THRESH)
    det.det_thresh = float(DET_THRESH)

    # Warm-up
    dummy = np.zeros((INPUT_SIZE[1], INPUT_SIZE[0], 3), dtype=np.uint8)
    t0 = time.perf_counter()
    _ = det.detect(dummy, INPUT_SIZE, 1)
    t1 = time.perf_counter()
    print(f"[vision] warmup first detect: {(t1 - t0):.2f}s")

    cam = open_basler_first_camera()
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)]

    rs = RingState(h=INPUT_SIZE[1], w=INPUT_SIZE[0])

    t_cap = threading.Thread(target=capture_thread, args=(rs, cam), daemon=True)
    t_det = threading.Thread(target=detect_thread, args=(rs, det), daemon=True)
    t_pub = threading.Thread(target=publish_thread, args=(rs, shm, encode_params), daemon=True)

    t_cap.start()
    t_det.start()
    t_pub.start()

    try:
        while not stop_evt.is_set():
            time.sleep(0.2)
    finally:
        stop_evt.set()
        # Give threads a moment to exit
        time.sleep(0.2)
        shm.close()
        if shm_created:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
        print("[vision] stopped")


if __name__ == "__main__":
    main()
