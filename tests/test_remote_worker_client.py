from backend.remote.worker_client import WorkerClient


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _Session:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, timeout=None, headers=None):
        self.calls.append(("post", url, json, headers))
        return _Resp({"ok": True, "request_id": json.get("request_id")} if "detect" in url else {"ok": True})

    def get(self, url, timeout=None, headers=None):
        self.calls.append(("get", url, None, headers))
        return _Resp({"status": "ok"})


def test_push_task_and_detect_and_health():
    s = _Session()
    c = WorkerClient("http://n1:8700", "tok", session=s)
    assert c.push_task({"camera_id": "cam1"}) is True
    out = c.detect("cam1", ["fire"], "rid-1")
    assert out["request_id"] == "rid-1"
    assert c.health() is True
    assert all(call[3]["X-Worker-Token"] == "tok" for call in s.calls)
    assert s.calls[0][1].endswith("/task")
    assert s.calls[1][1].endswith("/detect")
    assert isinstance(s.calls[1][2]["ts"], float)  # spec §5.2 的 ts 字段


def test_detect_returns_none_on_error():
    class _Bad(_Session):
        def post(self, url, json=None, timeout=None, headers=None):
            raise RuntimeError("boom")

    c = WorkerClient("http://n1:8700", "tok", session=_Bad())
    assert c.detect("cam1", ["fire"], "rid-2") is None
