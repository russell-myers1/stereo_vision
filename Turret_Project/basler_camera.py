# basler_camera.py
import numpy as np
from pypylon import pylon


class BaslerCamera:
    def __init__(self, device_index: int = 0, max_num_buffer: int = 2):
        self.device_index = device_index
        self.max_num_buffer = max_num_buffer
        self.cam = None

    def open(self):
        tl = pylon.TlFactory.GetInstance()
        devices = tl.EnumerateDevices()
        if not devices:
            raise RuntimeError("No Basler devices found")

        if self.device_index >= len(devices):
            raise RuntimeError(f"device_index={self.device_index} out of range (found {len(devices)} cameras)")

        self.cam = pylon.InstantCamera(tl.CreateDevice(devices[self.device_index]))
        self.cam.Open()

        # best-effort low latency
        try:
            self.cam.MaxNumBuffer = int(self.max_num_buffer)
        except Exception:
            pass

        self.cam.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        return self

    def close(self):
        if self.cam is None:
            return
        try:
            if self.cam.IsGrabbing():
                self.cam.StopGrabbing()
        except Exception:
            pass
        try:
            self.cam.Close()
        except Exception:
            pass
        self.cam = None

    def is_grabbing(self) -> bool:
        return self.cam is not None and self.cam.IsGrabbing()

    def grab_mono8(self, timeout_ms: int = 2000):
        """
        Returns Mono8 np.ndarray (H,W) uint8 or None.
        """
        if self.cam is None:
            return None

        grab = self.cam.RetrieveResult(timeout_ms, pylon.TimeoutHandling_ThrowException)
        try:
            if not grab.GrabSucceeded():
                return None
            img = grab.Array
        finally:
            grab.Release()

        if img.dtype == np.uint16:
            img = (img >> 8).astype(np.uint8)
        elif img.dtype != np.uint8:
            img = img.astype(np.uint8)

        if img.ndim != 2:
            img = img[..., 0]

        return img
