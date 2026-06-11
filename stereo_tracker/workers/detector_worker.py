from __future__ import annotations

import queue
import threading
import time

import numpy as np

try:
    from stereo_tracker.scrfd_trt import SCRFD_TRT
except ImportError:
    from scrfd_trt import SCRFD_TRT

from stereo_tracker.config import DetectionConfig, DepthConfig, RingConfig, TargetConfig
from stereo_tracker.pipeline.ring_buffer import StereoRingBuffer
from stereo_tracker.utils.common import put_latest
from stereo_tracker.vision.depth import crop_pair_around_target
from stereo_tracker.vision.detection import compute_bbox_center
from stereo_tracker.vision.targets import TargetCandidate


class DetectorWorker:
    def __init__(
        self,
        stop_evt: threading.Event,
        ring: StereoRingBuffer,
        det_q: "queue.Queue",
        depth_q: "queue.Queue",
        det_cfg: DetectionConfig,
        depth_cfg: DepthConfig,
        ring_cfg: RingConfig,
        target_cfg: TargetConfig,
    ):
        self.stop_evt = stop_evt
        self.ring = ring
        self.det_q = det_q
        self.depth_q = depth_q
        self.det_cfg = det_cfg
        self.depth_cfg = depth_cfg
        self.ring_cfg = ring_cfg
        self.target_cfg = target_cfg
        self.thread = threading.Thread(target=self.run, daemon=True, name="detector")

    def start(self) -> None:
        self.thread.start()

    def join(self, timeout: float | None = None) -> None:
        self.thread.join(timeout)

    def _bbox_is_candidate(self, bb) -> bool:
        x1, y1, x2, y2, s = [float(v) for v in bb]
        if s < self.target_cfg.min_confidence:
            return False

        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if area < self.target_cfg.min_box_area_px:
            return False

        margin = float(self.target_cfg.edge_margin_px)
        if x1 < margin or y1 < margin or x2 > self.ring.w - margin or y2 > self.ring.h - margin:
            return False

        return True

    def _build_depth_candidates(self, lease, bboxes) -> list[TargetCandidate]:
        if bboxes is None or len(bboxes) == 0:
            return []

        # Highest confidence first, limited to keep OFA cost controlled.
        order = np.argsort(bboxes[:, 4])[::-1]
        candidates: list[TargetCandidate] = []

        for det_index in order:
            bb = bboxes[int(det_index)]

            if not self._bbox_is_candidate(bb):
                continue

            x1, y1, x2, y2, score = [float(v) for v in bb]

            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)

            (
                left_crop,
                right_crop,
                local_x,
                local_y,
                crop_x1,
                crop_y1,
            ) = crop_pair_around_target(
                lease.left,
                lease.right,
                cx,
                cy,
                self.depth_cfg.roi_size,
                return_origin=True,
            )

            local_bbox = (
                x1 - crop_x1,
                y1 - crop_y1,
                x2 - crop_x1,
                y2 - crop_y1,
            )

            candidates.append(
                TargetCandidate(
                    index=int(det_index),
                    bbox=(x1, y1, x2, y2),
                    confidence=score,
                    cx=cx,
                    cy=cy,
                    left_crop=left_crop,
                    right_crop=right_crop,
                    local_x=local_x,
                    local_y=local_y,
                    local_bbox=local_bbox,
                )
            )

            if len(candidates) >= self.target_cfg.max_candidates:
                break

        return candidates

    def run(self) -> None:
        det = SCRFD_TRT(
            self.det_cfg.engine_path,
            det_thresh=float(self.det_cfg.det_thresh),
            nms_thresh=float(self.det_cfg.nms_thresh),
        )

        dummy = np.zeros((self.ring.h, self.ring.w), np.uint8)
        print("[det] warming up...")
        for _ in range(self.det_cfg.warmup_iters):
            det.detect(dummy, max_num=self.det_cfg.max_num)

        det_period = 1.0 / float(self.det_cfg.detect_hz)
        next_det_t = time.perf_counter()

        det_frames = 0
        det_time_sum = 0.0
        last_print = time.time()

        while not self.stop_evt.is_set():
            nowp = time.perf_counter()
            if nowp < next_det_t:
                time.sleep(min(0.001, next_det_t - nowp))
                continue
            next_det_t = nowp + det_period

            lease = self.ring.acquire_latest(
                self.ring_cfg.ready_det,
                self.ring_cfg.inuse_det,
                timeout_s=0.01,
            )
            if lease is None:
                continue

            try:
                t0 = time.perf_counter()
                bboxes, kpss = det.detect(lease.left, max_num=self.det_cfg.max_num)
                t1 = time.perf_counter()

                # Temporary center until depth selects the real target.
                center = compute_bbox_center(bboxes)

                if self.depth_cfg.enabled:
                    candidates = self._build_depth_candidates(lease, bboxes)
                    if candidates:
                        put_latest(
                            self.depth_q,
                            (
                                time.perf_counter(),
                                lease.frame_id,
                                candidates,
                            ),
                        )
                    else:
                        self.ring.update_targets(lease.frame_id, [], None)

                self.ring.update_detection(lease.frame_id, bboxes, kpss, center)
                put_latest(self.det_q, (t1, lease.frame_id, bboxes, kpss))

                det_frames += 1
                det_time_sum += t1 - t0

                now = time.time()
                if now - last_print >= 2.0:
                    dt = now - last_print
                    det_ms = (det_time_sum / max(1, det_frames)) * 1000.0
                    print(
                        f"[det] fps={det_frames / dt:.1f} "
                        f"det_ms={det_ms:.2f} "
                        f"target_hz={self.det_cfg.detect_hz}"
                    )
                    det_frames = 0
                    det_time_sum = 0.0
                    last_print = now

            finally:
                self.ring.release(lease.slot, self.ring_cfg.inuse_det)

        print("[det] stopped")
