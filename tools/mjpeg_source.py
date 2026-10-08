"""E2E 测试用的 MJPEG 源：把本地视频循环成 HTTP MJPEG 流（节点可直接 cv2 打开）。

用途：现场没有真实 RTSP 相机时，给节点一个「网络流」源做端到端联调。
    python tools/mjpeg_source.py --video /home/se8/work/sentry/fire3.mp4 --port 8090
节点侧：cv2.VideoCapture("http://172.16.140.200:8090/stream.mjpg")

只用 cv2 + 标准库，能在主机 tpuc venv 或 sentry-venv 里跑。
"""
from __future__ import annotations

import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BOUNDARY = "sentryframe"


class _State:
    def __init__(self):
        self.jpeg = None
        self.seq = 0
        self.lock = threading.Lock()


STATE = _State()


def _loop_video(path: str, fps: float, quality: int) -> None:
    import cv2
    interval = 1.0 / max(0.1, fps)
    cap = None
    while True:
        if cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                time.sleep(1.0)
                continue
        ok, frame = cap.read()
        if not ok:                      # 播完重头循环
            cap.release()
            cap = None
            continue
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            with STATE.lock:
                STATE.jpeg = buf.tobytes()
                STATE.seq += 1
        time.sleep(interval)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):       # 静音
        pass

    def do_GET(self):
        if self.path.rstrip("/") not in ("/stream.mjpg", "/stream"):
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
        self.end_headers()
        last = -1
        try:
            while True:
                with STATE.lock:
                    jpeg, seq = STATE.jpeg, STATE.seq
                if jpeg is None or seq == last:
                    time.sleep(0.02)
                    continue
                last = seq
                self.wfile.write(f"--{BOUNDARY}\r\n".encode())
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            return


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="本地视频 → HTTP MJPEG 流（联调测试用）")
    parser.add_argument("--video", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--quality", type=int, default=85)
    args = parser.parse_args(argv)

    threading.Thread(target=_loop_video, args=(args.video, args.fps, args.quality),
                     daemon=True).start()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[mjpeg] {args.video} → http://{args.host}:{args.port}/stream.mjpg (fps={args.fps})",
          flush=True)
    srv.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
