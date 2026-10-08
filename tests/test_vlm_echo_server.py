"""tools/vlm_echo_server.py 的行为测试：落盘顺序 + SSE 响应格式。"""
import base64
import importlib.util
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "vlm_echo_server.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("vlm_echo_server", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def echo_server(tmp_path):
    module = _load_tool()
    state = module._State(str(tmp_path))
    server = ThreadingHTTPServer(("127.0.0.1", 0), module.make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d/v1/chat/completions" % server.server_address[1], tmp_path
    finally:
        server.shutdown()
        server.server_close()


def _post(url, payload):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.read().decode("utf-8")


def _payload(images):
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}}
        for b64 in images
    ]
    content.append({"type": "text", "text": "review"})
    return {"model": "echo", "messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": content},
    ]}


def test_saves_images_in_order_and_streams_sse(echo_server):
    url, tmp_path = echo_server
    blobs = [base64.b64encode(b"\xff\xd8\x01").decode(), base64.b64encode(b"\xff\xd8\x02").decode()]

    body = _post(url, _payload(blobs))

    # SSE：以 data: 开头并以 [DONE] 结束
    assert body.startswith("data: ")
    assert "[DONE]" in body
    saved = sorted(tmp_path.glob("vlm_*.jpg"))
    assert [p.name for p in saved] == ["vlm_0001.jpg", "vlm_0002.jpg"]
    assert saved[0].read_bytes() == b"\xff\xd8\x01"
    assert saved[1].read_bytes() == b"\xff\xd8\x02"

    log_lines = (tmp_path / "echo_log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 1
    entry = json.loads(log_lines[0])
    assert entry["model"] == "echo"
    assert [Path(p).name for p in entry["saved"]] == ["vlm_0001.jpg", "vlm_0002.jpg"]


def test_ignores_non_image_content(echo_server):
    url, tmp_path = echo_server
    payload = _payload([base64.b64encode(b"\xff\xd8\x09").decode()])
    _post(url, payload)
    _post(url, {"model": "echo", "messages": [{"role": "user", "content": "plain"}]})

    assert len(sorted(tmp_path.glob("vlm_*.jpg"))) == 1
