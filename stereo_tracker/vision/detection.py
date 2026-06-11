from __future__ import annotations

import numpy as np


def compute_bbox_center(dets) -> tuple[float, float, float] | None:
    if dets is None or len(dets) == 0:
        return None

    best_i = int(np.argmax(dets[:, 4]))
    x1, y1, x2, y2, s = dets[best_i]

    cx = 0.5 * (float(x1) + float(x2))
    cy = 0.5 * (float(y1) + float(y2))
    return cx, cy, float(s)
