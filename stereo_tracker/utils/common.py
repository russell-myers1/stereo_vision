from __future__ import annotations

import queue
from typing import Any

import numpy as np


def clampf(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def put_latest(q: "queue.Queue[Any]", item: Any) -> None:
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            _ = q.get_nowait()
        except queue.Empty:
            pass
        q.put_nowait(item)


def to_mono8(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint16:
        img = (img >> 8).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = img.astype(np.uint8)

    if img.ndim != 2:
        img = img[..., 0]

    return np.ascontiguousarray(img, dtype=np.uint8)
