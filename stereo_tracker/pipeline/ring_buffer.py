from __future__ import annotations

from dataclasses import dataclass
import threading

import numpy as np

from stereo_tracker.config import RingConfig


@dataclass(slots=True)
class FrameLease:
    slot: int
    frame_id: int
    left: np.ndarray
    right: np.ndarray


class StereoRingBuffer:
    def __init__(self, h: int, w: int, cfg: RingConfig):
        self.h = h
        self.w = w
        self.cfg = cfg

        self.left_frames = [np.empty((h, w), dtype=np.uint8) for _ in range(cfg.ring_n)]
        self.right_frames = [np.empty((h, w), dtype=np.uint8) for _ in range(cfg.ring_n)]

        self.frame_id = [-1] * cfg.ring_n
        self.ready = [0] * cfg.ring_n
        self.inuse = [0] * cfg.ring_n
        self.last_written_id = -1

        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)

        # Latest detector output. This updates at detector FPS and is the best source
        # for motor x/y control.
        self.det_frame_id = -1
        self.det_bboxes = None
        self.det_kpss = None
        self.target_center = None

        # Latest depth/selection output. This updates at depth FPS and should choose
        # which target to follow, not provide every motor control point.
        self.targets = []
        self.selected_target = None
        self.selected_frame_id = -1
        self.depth_frame_id = -1
        self.depth_m = None

    def _pick_slot_for_write_locked(self) -> int | None:
        for i in range(self.cfg.ring_n):
            if self.inuse[i] == 0 and self.ready[i] == 0:
                return i
        for i in range(self.cfg.ring_n):
            if self.inuse[i] == 0:
                return i
        return None

    def _pick_latest_ready_locked(self, ready_bit: int, inuse_bit: int) -> int | None:
        best_i = None
        best_id = -1
        for i in range(self.cfg.ring_n):
            if (self.ready[i] & ready_bit) and not (self.inuse[i] & inuse_bit):
                fid = self.frame_id[i]
                if fid > best_id:
                    best_id = fid
                    best_i = i
        return best_i

    def write_pair(self, left_rect: np.ndarray, right_rect: np.ndarray) -> bool:
        with self.cond:
            slot = self._pick_slot_for_write_locked()
            if slot is None:
                return False

            self.last_written_id += 1
            fid = self.last_written_id

            self.left_frames[slot][:] = left_rect
            self.right_frames[slot][:] = right_rect
            self.frame_id[slot] = fid
            self.ready[slot] = self.cfg.ready_det | self.cfg.ready_pub
            self.inuse[slot] = 0
            self.cond.notify_all()
            return True

    def acquire_latest(self, ready_bit: int, inuse_bit: int, timeout_s: float = 0.01) -> FrameLease | None:
        with self.cond:
            idx = self._pick_latest_ready_locked(ready_bit, inuse_bit)
            if idx is None:
                self.cond.wait(timeout=timeout_s)
                idx = self._pick_latest_ready_locked(ready_bit, inuse_bit)
                if idx is None:
                    return None

            fid = self.frame_id[idx]
            self.ready[idx] &= ~ready_bit
            self.inuse[idx] |= inuse_bit
            return FrameLease(idx, fid, self.left_frames[idx], self.right_frames[idx])

    def release(self, slot: int, inuse_bit: int) -> None:
        with self.cond:
            self.inuse[slot] &= ~inuse_bit
            self.cond.notify_all()

    def update_detection(self, frame_id: int, bboxes, kpss, target_center) -> None:
        with self.cond:
            self.det_frame_id = frame_id
            self.det_bboxes = bboxes
            self.det_kpss = kpss
            self.target_center = target_center
            self.cond.notify_all()

    def update_depth(self, frame_id: int, depth_m: float | None) -> None:
        with self.cond:
            self.depth_frame_id = frame_id
            self.depth_m = depth_m
            self.cond.notify_all()

    def update_targets(self, frame_id: int, targets: list, selected_target) -> None:
        with self.cond:
            self.depth_frame_id = frame_id
            self.targets = targets
            self.selected_target = selected_target
            self.selected_frame_id = frame_id if selected_target is not None else self.selected_frame_id
            self.depth_m = None if selected_target is None else selected_target.depth_m
            self.cond.notify_all()

    def snapshot_overlay_state(self):
        with self.cond:
            return self.det_bboxes, self.det_kpss, self.depth_m, self.targets, self.selected_target

    def snapshot_motor_state(self):
        """Return latest detector bboxes plus the latest depth-selected lock.

        Motor control should use the freshest detector bboxes for x/y aiming,
        while using selected_target only as the lock/identity chosen by depth.
        """
        with self.cond:
            return (
                self.det_frame_id,
                self.det_bboxes,
                self.selected_frame_id,
                self.selected_target,
                self.depth_m,
            )

    def get_depth(self):
        with self.cond:
            return self.depth_m

    def get_selected_target(self):
        with self.cond:
            return self.selected_target
