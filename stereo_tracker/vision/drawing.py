from __future__ import annotations

import cv2


def draw_dets_mono(mono, bboxes, kpss, depth_m=None, targets=None, selected_target=None):
    out = mono.copy()
    selected_index = None if selected_target is None else selected_target.index
    depth_by_index = {}

    if targets:
        for t in targets:
            depth_by_index[t.index] = t.depth_m

    if bboxes is not None and len(bboxes) > 0:
        for i, bb in enumerate(bboxes):
            x1, y1, x2, y2, s = bb
            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

            is_selected = selected_index == i
            thickness = 3 if is_selected else 1
            cv2.rectangle(out, (x1, y1), (x2, y2), 255, thickness)

            label = f"#{i} {float(s):.2f}"
            if i in depth_by_index:
                label += f" {depth_by_index[i]:.2f}m"
            if is_selected:
                label = "LOCK " + label

            cv2.putText(
                out,
                label,
                (x1, max(0, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                255,
                2,
            )

            if kpss is not None and i < len(kpss):
                for px, py in kpss[i]:
                    cv2.circle(out, (int(px), int(py)), 2, 255, -1)

            cx = int(0.5 * (x1 + x2))
            cy = int(0.5 * (y1 + y2))
            marker_size = 24 if is_selected else 14
            cv2.drawMarker(
                out,
                (cx, cy),
                255,
                markerType=cv2.MARKER_CROSS,
                markerSize=marker_size,
                thickness=thickness,
            )

    text = f"target depth: {depth_m:.2f} m" if depth_m is not None else "target depth: --"
    cv2.putText(
        out,
        text,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        255,
        2,
    )

    if selected_target is not None:
        lock_text = f"LOCK idx={selected_target.index} conf={selected_target.confidence:.2f}"
    else:
        lock_text = "LOCK none"

    cv2.putText(
        out,
        lock_text,
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        255,
        2,
    )

    return out
