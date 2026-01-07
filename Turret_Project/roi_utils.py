# roi_utils.py
import cv2
import numpy as np


def clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def compute_dynamic_roi_from_bbox(
    bbox, frame_w, frame_h,
    prev_roi=None, alpha=0.35,
    roi_scale=2.2, roi_min=192, roi_max=640
):
    """
    bbox: [x1,y1,x2,y2,score] in full-frame coords
    prev_roi: (x0,y0,size) or None
    returns: (x0,y0,size) ints, clamped to frame
    """
    x1, y1, x2, y2, _ = bbox
    bw = max(1.0, float(x2 - x1))
    bh = max(1.0, float(y2 - y1))
    cx = float(x1 + x2) * 0.5
    cy = float(y1 + y2) * 0.5

    size = roi_scale * max(bw, bh)
    size = clamp(size, roi_min, roi_max)
    size = min(size, float(min(frame_w, frame_h)))

    # Smooth ROI center/size to reduce jitter
    if prev_roi is not None:
        px0, py0, psize = prev_roi
        pcx = px0 + 0.5 * psize
        pcy = py0 + 0.5 * psize
        cx = (1.0 - alpha) * cx + alpha * pcx
        cy = (1.0 - alpha) * cy + alpha * pcy
        size = (1.0 - alpha) * size + alpha * float(psize)

    size_i = int(round(size))
    size_i = max(1, min(size_i, min(frame_w, frame_h)))

    x0 = int(round(cx - 0.5 * size_i))
    y0 = int(round(cy - 0.5 * size_i))

    x0 = clamp(x0, 0, frame_w - size_i)
    y0 = clamp(y0, 0, frame_h - size_i)

    return x0, y0, size_i


def draw_roi_box(mono, roi):
    if roi is None:
        return mono
    x0, y0, s = roi
    cv2.rectangle(mono, (x0, y0), (x0 + s, y0 + s), 255, 2)
    return mono


def map_dets_full_to_roi_view(dets_full, kps_full, x0, y0, roi_size, view_size=640):
    """
    Convert full-frame dets/kps to ROI-view coordinates after ROI is resized to (view_size, view_size).
    """
    if dets_full is None or len(dets_full) == 0:
        return dets_full, kps_full

    scale = float(view_size) / float(roi_size)

    dets = dets_full.copy()
    dets[:, 0] = (dets_full[:, 0] - x0) * scale
    dets[:, 2] = (dets_full[:, 2] - x0) * scale
    dets[:, 1] = (dets_full[:, 1] - y0) * scale
    dets[:, 3] = (dets_full[:, 3] - y0) * scale

    kpss = None
    if kps_full is not None:
        kpss = kps_full.copy()
        kpss[:, :, 0] = (kps_full[:, :, 0] - x0) * scale
        kpss[:, :, 1] = (kps_full[:, :, 1] - y0) * scale

    return dets, kpss


def map_dets_from_roi_to_full(dets_roi, kps_roi, x0, y0, roi_size, model_size=640):
    """
    dets_roi: (N,5) in model coords (0..model_size)
    kps_roi : (N,5,2) in model coords
    returns: dets_full, kps_full mapped into full-frame coords
    """
    if dets_roi is None or len(dets_roi) == 0:
        return dets_roi, kps_roi

    s = float(roi_size) / float(model_size)

    dets_full = dets_roi.copy()
    dets_full[:, 0] = x0 + dets_roi[:, 0] * s
    dets_full[:, 2] = x0 + dets_roi[:, 2] * s
    dets_full[:, 1] = y0 + dets_roi[:, 1] * s
    dets_full[:, 3] = y0 + dets_roi[:, 3] * s

    kps_full = None
    if kps_roi is not None:
        kps_full = kps_roi.copy()
        kps_full[:, :, 0] = x0 + kps_roi[:, :, 0] * s
        kps_full[:, :, 1] = y0 + kps_roi[:, :, 1] * s

    return dets_full, kps_full
