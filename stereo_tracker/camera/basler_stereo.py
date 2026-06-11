from __future__ import annotations

from dataclasses import dataclass

import cv2
from pypylon import pylon

from stereo_tracker.config import CameraConfig
from stereo_tracker.utils.common import to_mono8


@dataclass(slots=True)
class StereoMaps:
    left_map_x: object
    left_map_y: object
    right_map_x: object
    right_map_y: object


class BaslerStereoCamera:
    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self.cams = None

    @staticmethod
    def _set_node_value(cam, name: str, value) -> None:
        try:
            node = getattr(cam, name)
            node.SetValue(value)
        except Exception:
            pass

    def _configure_camera(self, cam) -> None:
        try:
            cam.MaxNumBuffer = self.cfg.max_num_buffer
        except Exception:
            pass

        if self.cfg.force_center_roi:
            self._set_node_value(cam, "OffsetX", 0)
            self._set_node_value(cam, "OffsetY", 0)
            self._set_node_value(cam, "Width", self.cfg.roi_width)
            self._set_node_value(cam, "Height", self.cfg.roi_height)
            self._set_node_value(cam, "OffsetX", self.cfg.roi_offset_x)
            self._set_node_value(cam, "OffsetY", self.cfg.roi_offset_y)

        self._set_node_value(cam, "PixelFormat", "Mono8")
        self._set_node_value(cam, "ExposureAuto", "Off")
        self._set_node_value(cam, "GainAuto", "Off")
        self._set_node_value(cam, "ExposureTime", float(self.cfg.exposure_us))
        self._set_node_value(cam, "Gain", float(self.cfg.gain))

    def open(self):
        tl = pylon.TlFactory.GetInstance()
        devices = tl.EnumerateDevices()

        print("Detected cameras:")
        for dev in devices:
            print(f"  serial={dev.GetSerialNumber()} model={dev.GetModelName()}")

        selected = []
        for serial in (self.cfg.left_serial, self.cfg.right_serial):
            found = None
            for dev in devices:
                if dev.GetSerialNumber() == serial:
                    found = dev
                    break
            if found is None:
                raise RuntimeError(f"Camera {serial} not found")
            selected.append(found)

        cams = pylon.InstantCameraArray(2)
        for i, dev in enumerate(selected):
            cams[i].Attach(tl.CreateDevice(dev))
            cams[i].SetCameraContext(i)

        cams.Open()
        for cam in cams:
            self._configure_camera(cam)

        cams.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        self.cams = cams
        return cams

    def is_grabbing(self) -> bool:
        return bool(self.cams is not None and self.cams.IsGrabbing())

    def retrieve_result(self, timeout_ms: int = 200):
        if self.cams is None:
            raise RuntimeError("Cameras are not open")
        return self.cams.RetrieveResult(timeout_ms, pylon.TimeoutHandling_Return)

    def close(self) -> None:
        if self.cams is None:
            return
        try:
            if self.cams.IsGrabbing():
                self.cams.StopGrabbing()
            self.cams.Close()
        except Exception:
            pass


class Rectifier:
    def __init__(self, maps: StereoMaps, expected_size: tuple[int, int]):
        self.maps = maps
        self.expected_size = expected_size

    def rectify_pair(self, left_raw, right_raw):
        left_rect = cv2.remap(
            left_raw,
            self.maps.left_map_x,
            self.maps.left_map_y,
            cv2.INTER_LINEAR,
        )
        right_rect = cv2.remap(
            right_raw,
            self.maps.right_map_x,
            self.maps.right_map_y,
            cv2.INTER_LINEAR,
        )

        if (left_rect.shape[1], left_rect.shape[0]) != self.expected_size:
            raise RuntimeError(
                f"Rectified frame {left_rect.shape[1]}x{left_rect.shape[0]} "
                f"!= expected {self.expected_size}"
            )

        return left_rect, right_rect


def grab_to_mono8(grab):
    idx = int(grab.GetCameraContext())
    block_id = int(grab.GetBlockID())
    img = to_mono8(grab.Array)
    return idx, block_id, img
