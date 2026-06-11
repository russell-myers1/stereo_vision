from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

@dataclass(slots=True)
class TargetCandidate:
    index: int
    bbox: tuple[float, float, float, float]
    confidence: float
    cx: float
    cy: float
    left_crop: object
    right_crop: object
    local_x: float
    local_y: float
    local_bbox: tuple[float, float, float, float]

@dataclass(slots=True)
class Target:
    index: int
    bbox: tuple[float, float, float, float]
    confidence: float
    cx: float
    cy: float
    depth_m: float
    frame_id: int
    selected: bool = False

    @property
    def center(self) -> tuple[float, float, float]:
        return self.cx, self.cy, self.confidence


class ClosestTargetSelector:
    """Selects the closest valid target but avoids jittery target switching."""

    def __init__(self, switch_margin_m: float, same_target_px: float):
        self.switch_margin_m = float(switch_margin_m)
        self.same_target_px = float(same_target_px)
        self.last_target: Target | None = None

    @staticmethod
    def _dist_px(a: Target, b: Target) -> float:
        dx = a.cx - b.cx
        dy = a.cy - b.cy
        return math.sqrt(dx * dx + dy * dy)

    def _same_target(self, a: Target, b: Target) -> bool:
        return self._dist_px(a, b) <= self.same_target_px

    def select(self, targets: list[Target]) -> Target | None:
        if not targets:
            self.last_target = None
            return None

        closest = min(targets, key=lambda t: t.depth_m)

        if self.last_target is None:
            closest.selected = True
            self.last_target = closest
            return closest

        current_matches = [t for t in targets if self._same_target(t, self.last_target)]

        if current_matches:
            current_now = min(current_matches, key=lambda t: self._dist_px(t, self.last_target))

            # Switch only when a different target is clearly closer.
            if closest is not current_now and closest.depth_m < current_now.depth_m - self.switch_margin_m:
                closest.selected = True
                self.last_target = closest
                return closest

            current_now.selected = True
            self.last_target = current_now
            return current_now

        # Old target disappeared. Pick the closest available target.
        closest.selected = True
        self.last_target = closest
        return closest
