# jpeg_mailbox.py
import time
import struct
from multiprocessing import shared_memory


class JpegMailbox:
    """
    Shared-memory mailbox containing the latest JPEG.
    Layout: header + jpeg bytes
    Header: magic(4s) seq(u32) ts_ns(u64) jpg_len(u64) reserved(u32)
    """
    HDR_FMT = "<4sIQQI"
    MAGIC = b"JPG0"

    def __init__(self, name: str, size: int):
        self.name = name
        self.size = int(size)
        self.shm = None
        self.created = False
        self.hdr_size = struct.calcsize(self.HDR_FMT)

    def create_or_attach(self):
        try:
            self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=self.size)
            self.created = True
        except FileExistsError:
            self.shm = shared_memory.SharedMemory(name=self.name, create=False)
            self.created = False

        if self.shm.size < self.size:
            self.shm.close()
            try:
                old = shared_memory.SharedMemory(name=self.name, create=False)
                old.unlink()
                old.close()
            except Exception:
                pass
            self.shm = shared_memory.SharedMemory(name=self.name, create=True, size=self.size)
            self.created = True

        return self

    def write(self, jpg_bytes: bytes, seq: int):
        if self.shm is None:
            return

        max_payload = self.shm.size - self.hdr_size
        n = len(jpg_bytes)
        if n > max_payload:
            jpg_bytes = jpg_bytes[:max_payload]
            n = max_payload

        ts_ns = time.time_ns()
        hdr = struct.pack(self.HDR_FMT, self.MAGIC, int(seq), int(ts_ns), int(n), 0)
        self.shm.buf[:self.hdr_size] = hdr
        self.shm.buf[self.hdr_size:self.hdr_size + n] = jpg_bytes

    def close(self):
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
