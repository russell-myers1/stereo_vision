from __future__ import annotations

import threading
import time

from stereo_tracker.camera.basler_stereo import BaslerStereoCamera, Rectifier, grab_to_mono8
from stereo_tracker.pipeline.ring_buffer import StereoRingBuffer


class CaptureWorker:
    def __init__(
        self,
        stop_evt: threading.Event,
        camera: BaslerStereoCamera,
        rectifier: Rectifier,
        ring: StereoRingBuffer,
    ):
        self.stop_evt = stop_evt
        self.camera = camera
        self.rectifier = rectifier
        self.ring = ring
        self.thread = threading.Thread(target=self.run, daemon=True, name="capture")

    def start(self) -> None:
        self.thread.start()

    def join(self, timeout: float | None = None) -> None:
        self.thread.join(timeout)

    def run(self) -> None:
        frames_by_id = {}
        frames = 0
        dropped = 0
        old_dropped = 0
        last_print = time.time()

        try:
            while not self.stop_evt.is_set() and self.camera.is_grabbing():
                grab = self.camera.retrieve_result(200)
                if grab is None:
                    continue

                try:
                    if not grab.GrabSucceeded():
                        continue
                    idx, block_id, img = grab_to_mono8(grab)
                finally:
                    grab.Release()

                if block_id not in frames_by_id:
                    frames_by_id[block_id] = {}
                frames_by_id[block_id][idx] = img

                old_ids = [fid for fid in frames_by_id.keys() if fid < block_id - 5]
                for fid in old_ids:
                    del frames_by_id[fid]
                    old_dropped += 1

                if 0 not in frames_by_id[block_id] or 1 not in frames_by_id[block_id]:
                    continue

                left_raw = frames_by_id[block_id][0]
                right_raw = frames_by_id[block_id][1]
                del frames_by_id[block_id]

                left_rect, right_rect = self.rectifier.rectify_pair(left_raw, right_raw)
                if not self.ring.write_pair(left_rect, right_rect):
                    dropped += 1
                    continue

                frames += 1
                now = time.time()
                if now - last_print >= 2.0:
                    dt = now - last_print
                    print(
                        f"[cap] fps={frames / dt:.1f} "
                        f"dropped={dropped} old_unmatched={old_dropped}"
                    )
                    frames = 0
                    dropped = 0
                    old_dropped = 0
                    last_print = now

        finally:
            self.camera.close()
            print("[cap] stopped")
