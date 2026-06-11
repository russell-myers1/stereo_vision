from __future__ import annotations

import queue
import threading
import time

from stereo_tracker.config import DepthConfig, TargetConfig
from stereo_tracker.pipeline.ring_buffer import StereoRingBuffer
from stereo_tracker.vision.depth import VPIOFADepthEstimator
from stereo_tracker.vision.targets import ClosestTargetSelector, Target


class DepthWorker:
    def __init__(
        self,
        stop_evt: threading.Event,
        ring: StereoRingBuffer,
        depth_q: "queue.Queue",
        cfg: DepthConfig,
        target_cfg: TargetConfig,
        fx: float,
        baseline_mm: float,
    ):
        self.stop_evt = stop_evt
        self.ring = ring
        self.depth_q = depth_q
        self.cfg = cfg
        self.target_cfg = target_cfg
        self.estimator = VPIOFADepthEstimator(cfg, fx, baseline_mm)
        self.selector = ClosestTargetSelector(
            switch_margin_m=target_cfg.switch_margin_m,
            same_target_px=target_cfg.same_target_px,
        )
        self.thread = threading.Thread(target=self.run, daemon=True, name="depth")

    def start(self) -> None:
        self.thread.start()

    def join(self, timeout: float | None = None) -> None:
        self.thread.join(timeout)

    
    def _estimate_targets(self, fid: int, candidates) -> list[Target]:
        targets: list[Target] = []

        for cand in candidates:
            try:
                depth_m = self.estimator.estimate_bbox(
                    cand.left_crop,
                    cand.right_crop,
                    cand.local_bbox,
                )
            except Exception as e:
                print(f"[depth] candidate error: {e}")
                depth_m = None

            if depth_m is None:
                continue

            if depth_m < self.target_cfg.min_depth_m or depth_m > self.target_cfg.max_depth_m:
                continue

            targets.append(
                Target(
                    index=cand.index,
                    bbox=cand.bbox,
                    confidence=cand.confidence,
                    cx=cand.cx,
                    cy=cand.cy,
                    depth_m=float(depth_m),
                    frame_id=fid,
                )
            )

        return targets


    def run(self) -> None:
        if not self.cfg.enabled:
            print("[depth] disabled")
            return

        depth_period = 1.0 / float(self.cfg.depth_hz)
        next_depth_t = time.perf_counter()

        frames = 0
        time_sum = 0.0
        last_print = time.time()
        last_pkt = None
        last_selected = None
        last_count = 0

        print("[depth] VPI OFA target-selection thread start")

        while not self.stop_evt.is_set():
            nowp = time.perf_counter()
            if nowp < next_depth_t:
                time.sleep(min(0.001, next_depth_t - nowp))
                continue
            next_depth_t = nowp + depth_period

            try:
                while True:
                    last_pkt = self.depth_q.get_nowait()
            except queue.Empty:
                pass

            if last_pkt is None:
                continue

            _t_req, fid, candidates = last_pkt

            t0 = time.perf_counter()
            targets = self._estimate_targets(fid, candidates)
            selected = self.selector.select(targets)
            t1 = time.perf_counter()

            self.ring.update_targets(fid, targets, selected)
            last_selected = selected
            last_count = len(targets)

            frames += 1
            time_sum += t1 - t0

            now = time.time()
            if now - last_print >= 2.0:
                dt = now - last_print
                depth_ms = (time_sum / max(1, frames)) * 1000.0

                if last_selected is None:
                    z_text = "--"
                    sel_text = "none"
                else:
                    z_text = f"{last_selected.depth_m:.2f} m"
                    sel_text = f"idx={last_selected.index} conf={last_selected.confidence:.2f}"

                print(
                    f"[depth] fps={frames / dt:.1f} "
                    f"depth_ms={depth_ms:.2f} "
                    f"targets={last_count} "
                    f"selected={sel_text} "
                    f"z={z_text}"
                )
                frames = 0
                time_sum = 0.0
                last_print = now

        print("[depth] stopped")
