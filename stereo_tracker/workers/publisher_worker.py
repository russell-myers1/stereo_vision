from __future__ import annotations

import threading
import time

import cv2

from stereo_tracker.config import RingConfig, StreamConfig
from stereo_tracker.pipeline.ring_buffer import StereoRingBuffer
from stereo_tracker.utils.shm_stream import SharedMemoryJpegStream
from stereo_tracker.vision.drawing import draw_dets_mono


class PublisherWorker:
    def __init__(
        self,
        stop_evt: threading.Event,
        ring: StereoRingBuffer,
        stream: SharedMemoryJpegStream,
        stream_cfg: StreamConfig,
        ring_cfg: RingConfig,
    ):
        self.stop_evt = stop_evt
        self.ring = ring
        self.stream = stream
        self.stream_cfg = stream_cfg
        self.ring_cfg = ring_cfg
        self.encode_params = [
            int(cv2.IMWRITE_JPEG_QUALITY),
            int(stream_cfg.jpeg_quality),
        ]
        self.thread = threading.Thread(target=self.run, daemon=True, name="publisher")

    def start(self) -> None:
        self.thread.start()

    def join(self, timeout: float | None = None) -> None:
        self.thread.join(timeout)

    def run(self) -> None:
        if not self.stream_cfg.enabled:
            print("[pub] disabled")
            return

        pub_period = 1.0 / float(self.stream_cfg.stream_fps)
        next_pub_t = time.perf_counter()

        seq = 1
        frames = 0
        pub_sum = 0.0
        last_print = time.time()

        while not self.stop_evt.is_set():
            nowp = time.perf_counter()
            if nowp < next_pub_t:
                time.sleep(min(0.002, next_pub_t - nowp))
                continue
            next_pub_t = nowp + pub_period

            lease = self.ring.acquire_latest(
                self.ring_cfg.ready_pub,
                self.ring_cfg.inuse_pub,
                timeout_s=0.01,
            )
            if lease is None:
                continue

            try:
                bboxes, kpss, depth_m, targets, selected_target = self.ring.snapshot_overlay_state()

                t0 = time.perf_counter()
                preview = draw_dets_mono(
                    lease.left,
                    bboxes,
                    kpss,
                    depth_m=depth_m,
                    targets=targets,
                    selected_target=selected_target,
                )
                ok, jpg = cv2.imencode(".jpg", preview, self.encode_params)
                if ok:
                    self.stream.write(jpg.tobytes(), seq)
                    seq += 1
                t1 = time.perf_counter()

                frames += 1
                pub_sum += t1 - t0

                now = time.time()
                if now - last_print >= 2.0:
                    dt = now - last_print
                    pub_ms = (pub_sum / max(1, frames)) * 1000.0
                    print(
                        f"[pub] fps={frames / dt:.1f} "
                        f"pub_ms={pub_ms:.2f} "
                        f"stream_fps={self.stream_cfg.stream_fps}"
                    )
                    frames = 0
                    pub_sum = 0.0
                    last_print = now

            finally:
                self.ring.release(lease.slot, self.ring_cfg.inuse_pub)

        print("[pub] stopped")
