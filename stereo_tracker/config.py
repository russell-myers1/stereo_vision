from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class CameraConfig:
    left_serial: str = "22082379"
    right_serial: str = "22082384"
    input_size: tuple[int, int] = (640, 640)  # width, height

    force_center_roi: bool = True
    roi_width: int = 640
    roi_height: int = 640
    roi_offset_x: int = 320
    roi_offset_y: int = 292

    exposure_us: float = 4000.0
    gain: float = 0.0
    max_num_buffer: int = 2


@dataclass(slots=True)
class CalibrationConfig:
    calib_file: str = "/home/russell/basler/stereo_vision_folder/stereo_calibration.npz"


@dataclass(slots=True)
class DetectionConfig:
    engine_path: str = "/home/russell/basler/models/scrfd_500m_640_fp16.engine"
    det_thresh: float = 0.50
    nms_thresh: float = 0.30
    max_num: int = 5
    detect_hz: float = 25.0
    warmup_iters: int = 30


@dataclass(slots=True)
class DepthConfig:
    enabled: bool = True
    depth_hz: float = 20.0
    roi_size: int = 640
    sample_box: int = 25

    max_disparity: int = 256
    min_disparity: int = 0
    window_size: int = 7
    downscale: int = 1
    quality: int = 6
    num_passes: int = 3

    min_depth_m: float = 0.1
    max_depth_m: float = 20.0


@dataclass(slots=True)
class TargetConfig:
    # Depth chooses which target is locked. Motor uses fresh detector centers
    # for that locked target.
    max_candidates: int = 2
    min_confidence: float = 0.45
    min_depth_m: float = 0.5
    max_depth_m: float = 6.0
    min_box_area_px: float = 900.0
    edge_margin_px: int = 10
    switch_margin_m: float = 0.35
    same_target_px: float = 120.0


@dataclass(slots=True)
class StreamConfig:
    enabled: bool = True
    stream_fps: float = 10.0

    shm_name: str = "basler_latest_jpeg"
    shm_size: int = 4 * 1024 * 1024
    jpeg_quality: int = 25

    hdr_fmt: str = "<4sIQQI"
    magic: bytes = b"JPG0"

    @property
    def hdr_size(self) -> int:
        return struct.calcsize(self.hdr_fmt)


@dataclass(slots=True)
class MotorConfig:
    enabled: bool = True
    port: str | None = "/dev/ttyACM0"
    baud: int = 115200

    motor_hz: float = 40.0
    only_when_det: bool = True

    # Conservative tracking defaults. Raise these only after direction is correct.
    kp_pan: float = 1600.0
    kp_tilt: float = 900.0

    max_vel_pan: float = 1800.0
    max_vel_tilt: float = 1200.0

    deadband_norm_x: float = 0.045
    deadband_norm_y: float = 0.045

    center_ema_alpha: float = 0.60
    vel_ema_alpha: float = 0.70

    max_dv_pan_per_sec: float = 10000.0
    max_dv_tilt_per_sec: float = 7000.0

    det_on_frames: int = 2
    det_off_frames: int = 16
    debug_period_s: float = 0.25

    # Motor follows fresh detector x/y matched to the depth-selected target.
    visual_match_px: float = 150.0
    target_hold_s: float = 0.35
    center_hold_s: float = 0.18

    # Minimum useful stepper velocities once outside deadband.
    min_vel_pan: float = 160.0
    min_vel_tilt: float = 140.0
    command_gamma: float = 1.25

    # Flip these if an axis moves away from the target.
    invert_pan: bool = False
    invert_tilt: bool = False


@dataclass(slots=True)
class RingConfig:
    ring_n: int = 3
    ready_det: int = 0x1
    ready_pub: int = 0x2
    inuse_det: int = 0x1
    inuse_pub: int = 0x2


@dataclass(slots=True)
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    stream: StreamConfig = field(default_factory=StreamConfig)
    motor: MotorConfig = field(default_factory=MotorConfig)
    ring: RingConfig = field(default_factory=RingConfig)

    @property
    def width(self) -> int:
        return self.camera.input_size[0]

    @property
    def height(self) -> int:
        return self.camera.input_size[1]

    def validate(self) -> None:
        w, h = self.camera.input_size
        if w <= 0 or h <= 0:
            raise ValueError(f"Invalid input_size={self.camera.input_size}")
        if self.ring.ring_n < 2:
            raise ValueError("ring_n should be at least 2")
        if self.depth.roi_size <= 0:
            raise ValueError("depth.roi_size must be positive")
        if self.target.max_candidates < 1:
            raise ValueError("target.max_candidates must be at least 1")
        if self.target.min_depth_m >= self.target.max_depth_m:
            raise ValueError("target.min_depth_m must be less than target.max_depth_m")
        if self.stream.jpeg_quality < 1 or self.stream.jpeg_quality > 100:
            raise ValueError("stream.jpeg_quality must be 1..100")
