# motor_serial.py
import glob
import time
import threading

try:
    import serial  # pyserial
except Exception as e:
    serial = None
    _SERIAL_IMPORT_ERR = e


def find_default_port():
    candidates = []
    candidates += sorted(glob.glob("/dev/ttyACM*"))
    candidates += sorted(glob.glob("/dev/ttyUSB*"))
    return candidates[0] if candidates else None


class MotorSerial:
    """
    Thin serial transport for your ESP32 sketch.

    Commands:
      vel:<pan>,<tilt>\n
      FIRE\n   (pulse the light trigger output in firmware)
    """
    def __init__(self, port=None, baud=115200, write_timeout=0.05, reconnect=True):
        if serial is None:
            raise RuntimeError(
                f"pyserial not available (import serial failed): {_SERIAL_IMPORT_ERR}"
            )
        self.port = port
        self.baud = int(baud)
        self.write_timeout = float(write_timeout)
        self.reconnect = bool(reconnect)
        self.ser = None

        # Prevent interleaved writes (future-proof if you add more threads later)
        self._wlock = threading.Lock()

        # FIRE cooldown (host-side)
        self._last_fire_t = 0.0

    def open(self):
        if self.ser and self.ser.is_open:
            return

        if self.port is None:
            self.port = find_default_port()

        if not self.port:
            raise RuntimeError("No serial port found (tried /dev/ttyACM* and /dev/ttyUSB*)")

        self.ser = serial.Serial(
            self.port,
            self.baud,
            timeout=0.0,
            write_timeout=self.write_timeout,
        )

        # CDC devices may reset on open
        time.sleep(0.2)

        try:
            self.ser.reset_input_buffer()
        except Exception:
            pass

    def close(self):
        if self.ser is None:
            return
        try:
            if self.ser.is_open:
                self.ser.close()
        except Exception:
            pass
        self.ser = None

    def write_line(self, line: str) -> None:
        """
        Write one ASCII line with newline termination.
        Safe to call from any thread.
        """
        if self.ser is None or not self.ser.is_open:
            if self.reconnect:
                self.open()
            else:
                return

        if not line.endswith("\n"):
            line += "\n"
        data = line.encode("ascii", errors="ignore")

        try:
            with self._wlock:
                self.ser.write(data)
        except Exception:
            try:
                self.close()
            finally:
                if not self.reconnect:
                    raise

    def send_vel(self, pan_vel, tilt_vel):
        self.write_line(f"vel:{pan_vel:.2f},{tilt_vel:.2f}")

    def send_fire(self, cooldown_s: float = 2.0) -> bool:
        """
        Sends FIRE\\n, rate-limited by cooldown_s.
        Returns True if sent, False if suppressed.
        """
        now = time.perf_counter()
        if (now - self._last_fire_t) < float(cooldown_s):
            return False
        self._last_fire_t = now
        self.write_line("FIRE")
        return True
