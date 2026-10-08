"""本地回显 VLM 服务：验证「VLM 复核帧 == 检测证据帧」的一致性。

以 OpenAI 兼容 /chat/completions 形式接收请求（百炼分支为流式 SSE），
把收到的每张图片按顺序落盘，便于与主机保存的 frame_XXX.jpg 逐帧比对。

用法：
    python tools/vlm_echo_server.py --out /home/se8/vlm_echo --port 8899
"""
import argparse
import base64
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_ECHO_CONTENT = json.dumps(
    {"confirmed": True, "confidence": 0.93, "reason": "echo test"},
    ensure_ascii=False,
)


class _State:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.lock = threading.Lock()
        self.counter = 0
        self.log_path = os.path.join(out_dir, "echo_log.jsonl")


def _save_images(state, payload):
    """按 content 顺序落盘每张 image_url，返回该请求保存的路径列表。"""
    saved = []
    for message in payload.get("messages", []):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "image_url":
                continue
            url = (item.get("image_url") or {}).get("url", "")
            if not isinstance(url, str) or not url.startswith("data:image/"):
                continue
            raw = url.split(",", 1)[1]
            with state.lock:
                state.counter += 1
                index = state.counter
            path = os.path.join(state.out_dir, "vlm_%04d.jpg" % index)
            with open(path, "wb") as fh:
                fh.write(base64.b64decode(raw))
            saved.append(path)
    with state.lock:
        with open(state.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(
                {"ts": time.time(), "saved": saved, "model": payload.get("model")}
            ) + "\n")
    return saved


def _sse_body(content):
    """百炼分支按流式 SSE 读取，这里拼出等价的 chunk 序列。"""
    chunk = {"choices": [{"index": 0, "delta": {"content": content}}]}
    done = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    return (
        "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
        + "data: " + json.dumps(done, ensure_ascii=False) + "\n\n"
        + "data: [DONE]\n\n"
    ).encode("utf-8")


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0) or 0)
            body = self.rfile.read(length) if length else b""
            try:
                payload = json.loads(body)
            except (ValueError, TypeError):
                payload = {}
            _save_images(state, payload)
            data = _sse_body(_ECHO_CONTENT)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--port", type=int, default=8899)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    state = _State(args.out)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print("vlm echo server on %s:%d -> %s" % (args.host, args.port, args.out), flush=True)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
