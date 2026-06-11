from __future__ import annotations

import numpy as np
import vpi

from stereo_tracker.config import DepthConfig


def crop_pair_around_target(
    left,
    right,
    cx,
    cy,
    size,
    return_origin: bool = False,
):
    h, w = left.shape
    half = size // 2

    cx_i = int(round(cx))
    cy_i = int(round(cy))

    x1 = cx_i - half
    y1 = cy_i - half

    x1 = max(0, min(x1, w - size))
    y1 = max(0, min(y1, h - size))

    x2 = x1 + size
    y2 = y1 + size

    left_crop = left[y1:y2, x1:x2]
    right_crop = right[y1:y2, x1:x2]

    local_x = cx_i - x1
    local_y = cy_i - y1

    if return_origin:
        return (
            np.ascontiguousarray(left_crop, dtype=np.uint8),
            np.ascontiguousarray(right_crop, dtype=np.uint8),
            local_x,
            local_y,
            x1,
            y1,
        )

    return (
        np.ascontiguousarray(left_crop, dtype=np.uint8),
        np.ascontiguousarray(right_crop, dtype=np.uint8),
        local_x,
        local_y,
    )

class VPIOFADepthEstimator:
    def __init__(self, cfg: DepthConfig, fx: float, baseline_mm: float):
        self.cfg = cfg
        self.fx = float(fx)
        self.baseline_mm = float(baseline_mm)

    def compute_disparity(self, left_crop, right_crop) -> np.ndarray:
        left_crop = np.ascontiguousarray(left_crop, dtype=np.uint8)
        right_crop = np.ascontiguousarray(right_crop, dtype=np.uint8)

        left_cpu = vpi.asimage(left_crop, vpi.Format.Y8)
        right_cpu = vpi.asimage(right_crop, vpi.Format.Y8)

        with vpi.Backend.VIC:
            left_bl = left_cpu.convert(vpi.Format.Y8_BL)
            right_bl = right_cpu.convert(vpi.Format.Y8_BL)

        with vpi.Backend.OFA:
            disp_vpi = vpi.stereodisp(
                left_bl,
                right_bl,
                backend=vpi.Backend.OFA,
                downscale=self.cfg.downscale,
                window=self.cfg.window_size,
                maxdisp=self.cfg.max_disparity,
                mindisp=self.cfg.min_disparity,
                quality=self.cfg.quality,
                numpasses=self.cfg.num_passes,
            )

        with disp_vpi.rlock_cpu() as disp_cpu:
            disp = np.asarray(disp_cpu).astype(np.float32) / 32.0

        return disp

    def depth_at_target_from_disparity(self, disp, local_x: int, local_y: int) -> float | None:
        h, w = disp.shape
        box = self.cfg.sample_box

        x1 = max(0, int(local_x) - box)
        x2 = min(w, int(local_x) + box)
        y1 = max(0, int(local_y) - box)
        y2 = min(h, int(local_y) + box)

        region = disp[y1:y2, x1:x2]
        valid = region[
            np.isfinite(region)
            & (region > 1.0)
            & (region < self.cfg.max_disparity)
        ]

        if valid.size == 0:
            return None

        disparity_px = float(np.median(valid))
        depth_mm = (self.fx * self.baseline_mm) / disparity_px
        depth_m = depth_mm / 1000.0

        if not np.isfinite(depth_m):
            return None
        if depth_m < self.cfg.min_depth_m or depth_m > self.cfg.max_depth_m:
            return None
        return float(depth_m)

    def estimate_bbox(self, left_crop, right_crop, local_bbox):
        disp = self.compute_disparity(left_crop, right_crop)

        return self.depth_from_bbox_inner_disparity(
            disp,
            local_bbox,
            inner_w_frac=0.60,
            inner_h_frac=0.50,
            y_bias=-0.08,
        )

    def depth_from_bbox_inner_disparity(
        self,
        disp,
        local_bbox,
        inner_w_frac: float = 0.60,
        inner_h_frac: float = 0.50,
        y_bias: float = -0.08,
    ):
        h, w = disp.shape
        x1, y1, x2, y2 = map(float, local_bbox)

        bw = x2 - x1
        bh = y2 - y1

        if bw <= 2 or bh <= 2:
            return None

        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)

        # Sample slightly above the bbox center.
        cy = cy + y_bias * bh

        sample_w = bw * inner_w_frac
        sample_h = bh * inner_h_frac

        sx1 = int(round(cx - sample_w * 0.5))
        sx2 = int(round(cx + sample_w * 0.5))
        sy1 = int(round(cy - sample_h * 0.5))
        sy2 = int(round(cy + sample_h * 0.5))

        sx1 = max(0, min(sx1, w - 1))
        sx2 = max(0, min(sx2, w))
        sy1 = max(0, min(sy1, h - 1))
        sy2 = max(0, min(sy2, h))

        if sx2 <= sx1 or sy2 <= sy1:
            return None

        region = disp[sy1:sy2, sx1:sx2]

        valid = region[
            np.isfinite(region)
            & (region > 1.0)
            & (region < self.cfg.max_disparity)
        ]

        if valid.size < 25:
            return None

        lo, hi = np.percentile(valid, [20, 80])
        trimmed = valid[(valid >= lo) & (valid <= hi)]

        if trimmed.size < 10:
            trimmed = valid

        d = float(np.median(trimmed))

        if d <= 0.0:
            return None

        depth_mm = (self.fx * self.baseline_mm) / d
        depth_m = depth_mm / 1000.0

        if not np.isfinite(depth_m):
            return None

        if depth_m < self.cfg.min_depth_m or depth_m > self.cfg.max_depth_m:
            return None

        return float(depth_m)

    def estimate(self, left_crop, right_crop, local_x: int, local_y: int) -> float | None:
        disp = self.compute_disparity(left_crop, right_crop)
        return self.depth_at_target_from_disparity(disp, local_x, local_y)
