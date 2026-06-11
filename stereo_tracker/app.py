from __future__ import annotations

import queue
import signal
import threading
import time

import cv2
import numpy as np

from stereo_tracker.camera.basler_stereo import BaslerStereoCamera, Rectifier, StereoMaps
from stereo_tracker.config import AppConfig
from stereo_tracker.pipeline.ring_buffer import StereoRingBuffer
from stereo_tracker.utils.shm_stream import SharedMemoryJpegStream
from stereo_tracker.workers.capture_worker import CaptureWorker
from stereo_tracker.workers.depth_worker import DepthWorker
from stereo_tracker.workers.detector_worker import DetectorWorker
from stereo_tracker.workers.motor_worker import MotorWorker
from stereo_tracker.workers.publisher_worker import PublisherWorker


class StereoFaceDepthApp:
    def __init__(self, cfg: AppConfig | None = None):
        self.cfg = cfg or AppConfig()
        self.cfg.validate()

        cv2.setNumThreads(1)
        cv2.ocl.setUseOpenCL(False)

        self.stop_evt = threading.Event()
        self.det_q: queue.Queue = queue.Queue(maxsize=1)
        self.depth_q: queue.Queue = queue.Queue(maxsize=1)

        self.fx: float | None = None
        self.baseline_mm: float | None = None
        self.maps: StereoMaps | None = None

        self.camera: BaslerStereoCamera | None = None
        self.ring: StereoRingBuffer | None = None
        self.stream: SharedMemoryJpegStream | None = None
        self.workers = []

    def install_signal_handlers(self) -> None:
        signal.signal(signal.SIGINT, self._handle_signal)
        signal.signal(signal.SIGTERM, self._handle_signal)

    def _handle_signal(self, *_args) -> None:
        self.stop_evt.set()

    def load_calibration(self) -> None:
        calib = np.load(self.cfg.calibration.calib_file)

        self.maps = StereoMaps(
            left_map_x=calib["left_map_x"],
            left_map_y=calib["left_map_y"],
            right_map_x=calib["right_map_x"],
            right_map_y=calib["right_map_y"],
        )

        Q = calib["Q"]
        self.fx = float(Q[2, 3])
        self.baseline_mm = abs(float(1.0 / Q[3, 2]))

        print()
        print("[main] calibration loaded")
        print(f"[main] fx={self.fx:.2f}")
        print(f"[main] baseline={self.baseline_mm:.2f} mm")
        print()

    def open_resources(self) -> None:
        if self.maps is None or self.fx is None or self.baseline_mm is None:
            raise RuntimeError("Calibration must be loaded before opening resources")

        if self.cfg.stream.enabled:
            self.stream = SharedMemoryJpegStream(
                self.cfg.stream,
                frame_shape=(self.cfg.height, self.cfg.width),
            ).open()
            print(f"[main] shm: name={self.cfg.stream.shm_name} size={self.stream.shm.size}")

        self.camera = BaslerStereoCamera(self.cfg.camera)
        self.camera.open()

        self.ring = StereoRingBuffer(
            h=self.cfg.height,
            w=self.cfg.width,
            cfg=self.cfg.ring,
        )

    def build_workers(self) -> None:
        if self.camera is None or self.ring is None or self.maps is None:
            raise RuntimeError("Resources must be opened before building workers")
        if self.fx is None or self.baseline_mm is None:
            raise RuntimeError("Calibration must be loaded before building workers")

        rectifier = Rectifier(self.maps, expected_size=self.cfg.camera.input_size)

        self.workers = [
            CaptureWorker(self.stop_evt, self.camera, rectifier, self.ring),
            DetectorWorker(
                self.stop_evt,
                self.ring,
                self.det_q,
                self.depth_q,
                self.cfg.detection,
                self.cfg.depth,
                self.cfg.ring,
                self.cfg.target,
            ),
            DepthWorker(
                self.stop_evt,
                self.ring,
                self.depth_q,
                self.cfg.depth,
                self.cfg.target,
                self.fx,
                self.baseline_mm,
            ),
        ]

        if self.cfg.stream.enabled:
            if self.stream is None:
                raise RuntimeError("Stream is enabled but shared memory stream is not open")
            self.workers.append(
                PublisherWorker(
                    self.stop_evt,
                    self.ring,
                    self.stream,
                    self.cfg.stream,
                    self.cfg.ring,
                )
            )

        self.workers.append(
            MotorWorker(
                self.stop_evt,
                self.ring,
                self.det_q,
                self.cfg.motor,
            )
        )

    def start_workers(self) -> None:
        print("[main] starting threads")
        for worker in self.workers:
            worker.start()

    def run_until_stopped(self) -> None:
        print()
        print("[main] stereo face depth started")
        print("[main] stream:", "enabled" if self.cfg.stream.enabled else "disabled")
        print("[main] open http://localhost:5000 if stream.py is running")
        print("[main] press Ctrl+C to stop")
        print()

        while not self.stop_evt.is_set():
            time.sleep(0.2)

    def close(self) -> None:
        print("[main] stopping...")
        self.stop_evt.set()

        for worker in self.workers:
            try:
                worker.join(timeout=0.5)
            except RuntimeError:
                pass

        if self.camera is not None:
            self.camera.close()

        if self.stream is not None:
            self.stream.close()

        print("[main] stopped")

    def run(self) -> None:
        self.install_signal_handlers()
        try:
            self.load_calibration()
            self.open_resources()
            self.build_workers()
            self.start_workers()
            self.run_until_stopped()
        finally:
            self.close()
