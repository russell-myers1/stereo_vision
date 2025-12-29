#!/usr/bin/env python3
import time
import struct
from flask import Flask, Response
from multiprocessing import shared_memory

# ----------------- CONFIG -----------------
SHM_NAME = "basler_latest_jpeg"
PORT = 5000
# ------------------------------------------

HDR_FMT = "<4sIQQI"
HDR_SIZE = struct.calcsize(HDR_FMT)
MAGIC = b"JPG0"

app = Flask(__name__)


def read_latest(shm):
    hdr = bytes(shm.buf[:HDR_SIZE])
    magic, seq, ts_ns, n, _ = struct.unpack(HDR_FMT, hdr)
    if magic != MAGIC or n <= 0 or (HDR_SIZE + n) > shm.size:
        return None, None, None
    payload = bytes(shm.buf[HDR_SIZE:HDR_SIZE + n])
    return payload, seq, ts_ns


def mjpeg_generator():
    # Attach once; if vision isn't up yet, keep retrying.
    shm = None
    while shm is None:
        try:
            shm = shared_memory.SharedMemory(name=SHM_NAME, create=False)
        except FileNotFoundError:
            time.sleep(0.2)

    print("[stream] client connected to /mjpeg")
    last_seq = None

    try:
        while True:
            jpg, seq, ts_ns = read_latest(shm)
            if jpg is None:
                time.sleep(0.01)
                continue

            if seq == last_seq:
                time.sleep(0.005)
                continue
            last_seq = seq

            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
    finally:
        try:
            shm.close()
        except Exception:
            pass


@app.route("/")
def index():
    return """
    <html>
      <head><title>Basler Stream</title></head>
      <body style="margin:0; background:#111; color:#eee; font-family:sans-serif;">
        <div style="padding:10px;">Basler MJPEG (stream process only)</div>
        <img src="/mjpeg" style="width:100%; height:auto;" />
      </body>
    </html>
    """


@app.route("/mjpeg")
def mjpeg():
    return Response(mjpeg_generator(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, threaded=True)
