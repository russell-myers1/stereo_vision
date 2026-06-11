#!/usr/bin/env python3
from __future__ import annotations

from stereo_tracker.app import StereoFaceDepthApp
from stereo_tracker.config import AppConfig


def main() -> None:
    cfg = AppConfig()
    app = StereoFaceDepthApp(cfg)
    app.run()


if __name__ == "__main__":
    main()
