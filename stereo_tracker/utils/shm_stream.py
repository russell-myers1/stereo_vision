from __future__ import annotations

import time
from multiprocessing import shared_memory

import cv2
import numpy as np

from stereo_tracker.config import StreamConfig


class SharedMemoryJpegStream:
    def __init__(self, cfg: StreamConfig, frame_shape: tuple[int, int]):
        self.cfg = cfg
        self.frame_shape = frame_shape  # height, width
        self.shm = None
        self.created = False

    def open(self):
        try:
            self.shm = shared_memory.SharedMemory(
                name=self.cfg.shm_name,
                create=True,
                size=self.cfg.shm_size,
            )
            self.created = True
        except FileExistsError:
            self.shm = shared_memory.SharedMemory(
                name=self.cfg.shm_name,
                create=False,
            )
            self.created = False

        if self.shm.size < self.cfg.shm_size:
            self.shm.close()
            try:
                old = shared_memory.SharedMemory(name=self.cfg.shm_name, create=False)
                old.unlink()
                old.close()
            except Exception:
                pass

            self.shm = shared_memory.SharedMemory(
                name=self.cfg.shm_name,
                create=True,
                size=self.cfg.shm_size,
            )
            self.created = True

        if self.created:
            blank = np.zeros(self.frame_shape, dtype=np.uint8)
            ok, jpg = cv2.imencode(
                ".jpg",
                blank,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(self.cfg.jpeg_quality)],
            )
            if ok:
                self.write(jpg.tobytes(), seq=0)

        return self

    def write(self, jpg_bytes: bytes, seq: int) -> None:
        if self.shm is None:
            raise RuntimeError("Shared memory stream is not open")

        max_payload = self.shm.size - self.cfg.hdr_size
        n = len(jpg_bytes)
        if n > max_payload:
            n = max_payload
            jpg_bytes = jpg_bytes[:n]

        hdr = __import__("struct").pack(
            self.cfg.hdr_fmt,
            self.cfg.magic,
            seq,
            time.time_ns(),
            n,
            0,
        )

        self.shm.buf[: self.cfg.hdr_size] = hdr
        self.shm.buf[self.cfg.hdr_size : self.cfg.hdr_size + n] = jpg_bytes

    def close(self) -> None:
        if self.shm is None:
            return
        try:
            self.shm.close()
        except Exception:
            pass
        if self.created:
            try:
                self.shm.unlink()
            except Exception:
                pass
        self.shm = None
