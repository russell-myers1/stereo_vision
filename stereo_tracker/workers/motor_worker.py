from __future__ import annotations

import math
import queue
import threading
import time

try:
    from stereo_tracker.motor_serial import MotorSerial
except ImportError:
    from motor_serial import MotorSerial

from stereo_tracker.config import MotorConfig
from stereo_tracker.pipeline.ring_buffer import StereoRingBuffer
from stereo_tracker.utils.common import clampf


class MotorWorker:
    def __init__(
        self,
        stop_evt: threading.Event,
        ring: StereoRingBuffer,
        det_q: "queue.Queue",
        cfg: MotorConfig,
    ):
        self.stop_evt = stop_evt
        self.ring = ring
        self.det_q = det_q
        self.cfg = cfg
        self.thread = threading.Thread(target=self.run, daemon=True, name="motor")

    def start(self) -> None:
        self.thread.start()

    def join(self, timeout: float | None = None) -> None:
        self.thread.join(timeout)

    @staticmethod
    def vel_curve(
        n: float,
        kp: float,
        vmax: float,
        gamma: float,
        min_vel: float,
    ) -> float:
        if n == 0.0:
            return 0.0

        v = kp * math.copysign(abs(n) ** gamma, n)

        # Avoid tiny stepper commands that only buzz/stutter.
        if abs(v) < min_vel:
            v = math.copysign(min_vel, v)

        return clampf(v, -vmax, vmax)

    @staticmethod
    def ema_slew_limit(
        v_cmd: float,
        v_prev: float,
        ema_alpha: float,
        max_dv_per_sec: float,
        dt: float,
    ) -> float:
        if dt <= 0.0:
            dt = 1e-6
        if dt > 0.25:
            dt = 0.25

        v_ema = (1.0 - ema_alpha) * v_cmd + ema_alpha * v_prev
        max_dv = max_dv_per_sec * dt
        dv = clampf(v_ema - v_prev, -max_dv, +max_dv)
        return v_prev + dv

    @staticmethod
    def _bbox_center(bb) -> tuple[float, float, float]:
        x1, y1, x2, y2, s = [float(v) for v in bb]
        return 0.5 * (x1 + x2), 0.5 * (y1 + y2), s

    def _match_selected_to_latest_detection(self, selected, bboxes):
        """Return fresh detector center matching the depth-selected target.

        Depth chooses identity/lock at a slower rate. The motor should use the
        newest detector bbox center that is spatially closest to that lock.
        """
        if selected is None or bboxes is None or len(bboxes) == 0:
            return None, None, None

        best = None
        best_dist = float("inf")
        best_index = None
        best_conf = None

        # Try the selected index first, but do not trust it blindly because SCRFD
        # detection order can shift between frames.
        for i, bb in enumerate(bboxes):
            cx, cy, conf = self._bbox_center(bb)
            dx = cx - selected.cx
            dy = cy - selected.cy
            dist = math.sqrt(dx * dx + dy * dy)
            if dist < best_dist:
                best_dist = dist
                best = (cx, cy, conf)
                best_index = i
                best_conf = conf

        if best is None or best_dist > self.cfg.visual_match_px:
            return None, None, None

        return best, best_index, best_dist

    def run(self) -> None:
        if not self.cfg.enabled:
            print("[motor] disabled")
            return

        ms = MotorSerial(port=self.cfg.port, baud=self.cfg.baud, reconnect=True)

        cx_f = None
        cy_f = None
        vpan_f = 0.0
        vtilt_f = 0.0

        send_period = 1.0 / float(self.cfg.motor_hz)
        next_t = time.perf_counter()
        last_send = time.perf_counter()

        W = float(self.ring.w)
        H = float(self.ring.h)
        cx0 = W * 0.5
        cy0 = H * 0.5

        on_count = 0
        off_count = 0
        present = False
        dbg_next = time.perf_counter()
        last_pkt = None

        # Hold depth lock and visual center across short misses.
        locked_target = None
        locked_target_t = 0.0
        last_center = None
        last_center_t = 0.0
        last_depth_m = None
        last_debug_match = "none"
        last_ex = 0.0
        last_ey = 0.0
        last_nx = 0.0
        last_ny = 0.0

        print("[motor] thread start")

        try:
            try:
                ms.open()
                print(f"[motor] serial open: {ms.port} @ {self.cfg.baud}")
            except Exception as e:
                print(f"[motor] serial not open yet: {e}")

            while not self.stop_evt.is_set():
                nowp = time.perf_counter()
                if nowp < next_t:
                    time.sleep(min(0.001, next_t - nowp))
                    continue
                next_t = nowp + send_period

                dt = nowp - last_send
                last_send = nowp
                if dt <= 0.0:
                    dt = send_period

                # Drain detector queue so it does not fill. Motor control uses ring snapshots.
                try:
                    while True:
                        last_pkt = self.det_q.get_nowait()
                except queue.Empty:
                    pass

                det_frame_id, bboxes, selected_frame_id, selected_now, depth_m = self.ring.snapshot_motor_state()

                # 1) Depth selection updates only the locked identity.
                if selected_now is not None:
                    locked_target = selected_now
                    locked_target_t = nowp
                    last_depth_m = selected_now.depth_m
                elif locked_target is not None and (nowp - locked_target_t) > self.cfg.target_hold_s:
                    locked_target = None
                    last_depth_m = None

                # 2) Motor x/y comes from the newest detector bbox that matches the lock.
                center = None
                matched_index = None
                matched_dist = None

                if locked_target is not None:
                    center, matched_index, matched_dist = self._match_selected_to_latest_detection(
                        locked_target,
                        bboxes,
                    )

                if center is not None:
                    last_center = center
                    last_center_t = nowp
                    last_debug_match = f"live idx={matched_index} dpx={matched_dist:.0f}"
                elif last_center is not None and (nowp - last_center_t) <= self.cfg.center_hold_s:
                    center = last_center
                    last_debug_match = "held-center"
                else:
                    center = None
                    last_debug_match = "none"

                c = center
                has_det_raw = c is not None

                if has_det_raw:
                    on_count += 1
                    off_count = 0
                else:
                    off_count += 1
                    on_count = 0

                if not present and on_count >= self.cfg.det_on_frames:
                    present = True
                if present and off_count >= self.cfg.det_off_frames:
                    present = False

                if c is None:
                    vpan_cmd = 0.0
                    vtilt_cmd = 0.0
                    if not present:
                        cx_f = None
                        cy_f = None
                else:
                    cx, cy, _score = c
                    if cx_f is None:
                        cx_f = cx
                        cy_f = cy
                    else:
                        cx_f = (1.0 - self.cfg.center_ema_alpha) * cx + self.cfg.center_ema_alpha * cx_f
                        cy_f = (1.0 - self.cfg.center_ema_alpha) * cy + self.cfg.center_ema_alpha * cy_f

                    ex = cx_f - cx0
                    ey = cy_f - cy0
                    nx = ex / cx0
                    ny = ey / cy0

                    last_ex = ex
                    last_ey = ey
                    last_nx = nx
                    last_ny = ny

                    if abs(nx) < self.cfg.deadband_norm_x:
                        nx = 0.0
                    if abs(ny) < self.cfg.deadband_norm_y:
                        ny = 0.0

                    vpan_cmd = self.vel_curve(
                        nx,
                        self.cfg.kp_pan,
                        self.cfg.max_vel_pan,
                        gamma=self.cfg.command_gamma,
                        min_vel=self.cfg.min_vel_pan,
                    )
                    vtilt_cmd = -self.vel_curve(
                        ny,
                        self.cfg.kp_tilt,
                        self.cfg.max_vel_tilt,
                        gamma=self.cfg.command_gamma,
                        min_vel=self.cfg.min_vel_tilt,
                    )

                    if self.cfg.invert_pan:
                        vpan_cmd = -vpan_cmd
                    if self.cfg.invert_tilt:
                        vtilt_cmd = -vtilt_cmd

                if self.cfg.only_when_det and not present:
                    vpan_cmd = 0.0
                    vtilt_cmd = 0.0

                vpan_f = self.ema_slew_limit(
                    v_cmd=vpan_cmd,
                    v_prev=vpan_f,
                    ema_alpha=self.cfg.vel_ema_alpha,
                    max_dv_per_sec=self.cfg.max_dv_pan_per_sec,
                    dt=dt,
                )
                vtilt_f = self.ema_slew_limit(
                    v_cmd=vtilt_cmd,
                    v_prev=vtilt_f,
                    ema_alpha=self.cfg.vel_ema_alpha,
                    max_dv_per_sec=self.cfg.max_dv_tilt_per_sec,
                    dt=dt,
                )

                try:
                    ms.send_vel(vpan_f, vtilt_f)
                except Exception as e:
                    print(f"[motor] send error: {e}")

                if nowp >= dbg_next:
                    dbg_next = nowp + self.cfg.debug_period_s

                    if locked_target is None:
                        z_text = "--"
                        target_text = "none"
                    else:
                        z_text = "--" if last_depth_m is None else f"{last_depth_m:.2f}m"
                        target_text = f"lock={locked_target.index} conf={locked_target.confidence:.2f} {last_debug_match}"

                    print(
                        f"[motor] target={target_text} "
                        f"present={present} "
                        f"err=({last_ex:.1f},{last_ey:.1f}) "
                        f"norm=({last_nx:.3f},{last_ny:.3f}) "
                        f"vel=({vpan_f:.1f},{vtilt_f:.1f}) "
                        f"z={z_text}"
                    )

        finally:
            try:
                for _ in range(3):
                    try:
                        ms.send_vel(0.0, 0.0)
                    except Exception:
                        pass
                    time.sleep(0.02)
            finally:
                ms.close()
            print("[motor] thread stop")
