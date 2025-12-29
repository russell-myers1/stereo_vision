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
DET_THRESH = 0.25
NMS_THRESH = 0.30

DETECT_EVERY_N  = 1   # keep 1 for max detection FPS
PUBLISH_EVERY_N = 4   # publish 1 out of N detections (try 4, 6, 8)

JPEG_QUALITY = 30
STREAM_FPS = 30           # how often we publish new JPEGs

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

stop_flag = False

# Header layout:
# magic(4s) seq(u32) ts_ns(u64) jpg_len(u32) reserved(u32)  => 24 bytes
HDR_FMT = "<4sIQQI"
HDR_SIZE = struct.calcsize(HDR_FMT)
MAGIC = b"JPG0"


def open_basler_first_camera():
    tl = pylon.TlFactory.GetInstance()
    cam = pylon.InstantCamera(tl.CreateFirstDevice())
    cam.Open()

    # Low-latency buffering (best effort)
    try:
        cam.MaxNumBuffer = 2
    except Exception:
        pass

    # Free-run / continuous (best effort)
    try:
        cam.TriggerSelector.SetValue("FrameStart")
        cam.TriggerMode.SetValue("Off")
        cam.AcquisitionMode.SetValue("Continuous")
    except Exception:
        pass

    # AOI
    try:
        cam.Width.SetValue(int(INPUT_SIZE[0]))
        cam.Height.SetValue(int(INPUT_SIZE[1]))
    except Exception:
        pass

    # Mono8
    try:
        cam.PixelFormat.SetValue("Mono8")
    except Exception:
        pass

    # Exposure/gain baseline
    try:
        cam.ExposureAuto.SetValue("Off")
        cam.GainAuto.SetValue("Off")
        cam.ExposureTime.SetValue(8000.0)
        cam.Gain.SetValue(min(cam.Gain.GetMax(), 6.0))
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
            for (kx, ky) in kpss[i]:
                cv2.circle(out, (int(kx), int(ky)), 2, 255, -1)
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
    # Try create. If exists, attach.
    try:
        shm = shared_memory.SharedMemory(name=SHM_NAME, create=True, size=SHM_SIZE)
        created = True
    except FileExistsError:
        shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
        created = False

    # If attached shm is too small, remove and recreate (rare but handled)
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
        # Initialize with a valid blank JPEG so stream has something immediately.
        blank = np.zeros((INPUT_SIZE[1], INPUT_SIZE[0]), dtype=np.uint8)
        ok, jpg = cv2.imencode(".jpg", blank, [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)])
        if ok:
            payload = jpg.tobytes()
            write_shm(shm, payload, seq=0)

    return shm


def write_shm(shm, jpg_bytes: bytes, seq: int):
    max_payload = shm.size - HDR_SIZE
    n = len(jpg_bytes)
    if n > max_payload:
        # If you ever hit this, bump SHM_SIZE.
        n = max_payload
        jpg_bytes = jpg_bytes[:n]

    ts_ns = time.time_ns()
    hdr = struct.pack(HDR_FMT, MAGIC, seq, ts_ns, n, 0)
    shm.buf[:HDR_SIZE] = hdr
    shm.buf[HDR_SIZE:HDR_SIZE + n] = jpg_bytes


def handle_sig(*_):
    global stop_flag
    stop_flag = True


def main():
    global stop_flag

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    shm = shm_create_or_attach()
    print(f"[vision] shared memory: name={SHM_NAME} size={shm.size}")

    det = SCRFD(ONNX_PATH)
    det.prepare(ctx_id=0, input_size=INPUT_SIZE)
    force_trt_cuda(det)

    det.nms_thresh = float(NMS_THRESH)
    det.det_thresh = float(DET_THRESH)

    # Warm-up (so “first viewer” does not wait for TRT build)
    dummy = np.zeros((INPUT_SIZE[1], INPUT_SIZE[0], 3), dtype=np.uint8)
    t0 = time.perf_counter()
    _ = det.detect(dummy, INPUT_SIZE, 1)
    t1 = time.perf_counter()
    print(f"[vision] warmup first detect: {(t1 - t0):.2f}s")

    cam = open_basler_first_camera()
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)]

    seq = 1

    # stats
    last_print = time.time()
    frames = 0
    det_frames = 0
    pub_frames = 0
    t_det_sum = 0.0
    t_pub_sum = 0.0

    # keep last detections so publish can reuse if needed
    last_bboxes, last_kpss = None, None
    n = 0

    try:
        while not stop_flag and cam.IsGrabbing():
            mono = grab_mono8(cam)
            if mono is None:
                continue

            if (mono.shape[1], mono.shape[0]) != INPUT_SIZE:
                mono = cv2.resize(mono, INPUT_SIZE, interpolation=cv2.INTER_AREA)

            n += 1
            frames += 1

            # ---------------- DETECT (max throughput) ----------------
            do_detect = (DETECT_EVERY_N <= 1) or (n % int(DETECT_EVERY_N) == 0)
            if do_detect:
                frame_det = cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)

                t0d = time.perf_counter()
                bboxes, kpss = det.detect(frame_det, INPUT_SIZE, 1)
                t1d = time.perf_counter()

                last_bboxes, last_kpss = bboxes, kpss
                det_frames += 1
                t_det_sum += (t1d - t0d)
            else:
                bboxes, kpss = last_bboxes, last_kpss

            # ---------------- PUBLISH (slow path) ----------------
            do_publish = (PUBLISH_EVERY_N <= 1) or (n % int(PUBLISH_EVERY_N) == 0)
            if do_publish:
                t0p = time.perf_counter()

                mono_out = mono.copy()
                draw_dets_mono(mono_out, bboxes, kpss)

                ok, jpg = cv2.imencode(".jpg", mono_out, encode_params)
                if ok:
                    write_shm(shm, jpg.tobytes(), seq=seq)
                    seq += 1

                t1p = time.perf_counter()
                pub_frames += 1
                t_pub_sum += (t1p - t0p)

            # ---------------- STATS ----------------
            now = time.time()
            if now - last_print >= 2.0:
                dt = now - last_print

                loop_fps = frames / dt if dt > 0 else 0.0
                det_fps  = det_frames / dt if dt > 0 else 0.0
                pub_fps  = pub_frames / dt if dt > 0 else 0.0

                det_ms = (t_det_sum / max(1, det_frames)) * 1000.0
                pub_ms = (t_pub_sum / max(1, pub_frames)) * 1000.0 if pub_frames else 0.0

                print(f"[vision] loop_fps={loop_fps:.1f}  det_fps={det_fps:.1f} det_ms={det_ms:.2f}  pub_fps={pub_fps:.1f} pub_ms={pub_ms:.2f}")

                last_print = now
                frames = 0
                det_frames = 0
                pub_frames = 0
                t_det_sum = 0.0
                t_pub_sum = 0.0

    finally:
        try:
            if cam.IsGrabbing():
                cam.StopGrabbing()
            cam.Close()
        except Exception:
            pass
        shm.close()
        print("[vision] stopped")

if __name__ == "__main__":
    main()
