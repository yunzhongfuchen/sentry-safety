"""worker HTTP 服务单测：token、四个端点、快速 ack、结果回传、重启恢复。"""
import json
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from worker import agent as ag


class FakeModels:
    def __init__(self):
        self.closed = False

    def loaded(self):
        return ["a.bmodel"]

    def close_all(self):
        self.closed = True


class FakeDetector:
    def __init__(self, fail=False):
        self.models = FakeModels()
        self.calls = []
        self.fail = fail

    def run(self, camera_id, spec, dtypes, frame, frame_seq=0, request_id=""):
        if self.fail:
            raise RuntimeError("boom")
        self.calls.append((camera_id, list(dtypes), frame_seq, request_id))
        return {"request_id": request_id, "camera_id": camera_id,
                "types": {d: {"raw_by_model": {"k": []}} for d in dtypes},
                "frame_jpeg_b64": None, "frame_seq": frame_seq, "roi_applied": False,
                "infer_ms": 1.0}


class FakeCapture:
    def __init__(self, camera_id, source, frame=None):
        self.camera_id = camera_id
        self.source = source
        self._frame = np.zeros((8, 8, 3), np.uint8) if frame is None else frame
        self._seq = 0
        self.started = False
        self.stopped = False

    def start(self):
        self.started = True
        self._seq += 1

    def stop(self):
        self.stopped = True

    def latest(self):
        return self._frame, self._seq

    def is_connected(self):
        return True


class FakePoster:
    def __init__(self, ok=True):
        self.ok = ok
        self.posted = []

    def post(self, payload):
        self.posted.append(payload)
        return self.ok


def _spec(cam="cam1"):
    return {"camera_id": cam, "source": "rtsp://x/y",
            "types": {"fire": {"post_process": "yolo_relation",
                               "models": [{"model_key": "k", "bmodel": "a.bmodel", "conf_floor": 0.5}]}}}


def _service(tmp_path, detector=None, poster=None, captures=None, frame=None):
    created = []

    def factory(cam, src):
        cap = FakeCapture(cam, src, frame=frame)
        created.append(cap)
        return cap

    svc = ag.WorkerService(
        {"port": 0, "token": "tok", "host_url": "http://host:8000",
         "task_dir": str(tmp_path / "tasks"), "max_concurrency": 2, "max_request_age_s": 5.0},
        detector=detector or FakeDetector(), poster=poster or FakePoster(),
        capture_factory=factory)
    svc.created_captures = created
    return svc


def _wait(pred, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_default_task_dir_matches_documented_deploy_path():
    """未显式配置 task_dir 时，默认落点必须与 README / deploy_worker.py 一致。"""
    svc = ag.WorkerService({"token": "tok"}, detector=FakeDetector(), poster=FakePoster(),
                           capture_factory=lambda c, s: FakeCapture(c, s))
    assert svc.store.dir == "/var/lib/sentry-worker/tasks"


def test_token_check():
    svc = ag.WorkerService({"token": "tok"}, detector=FakeDetector(), poster=FakePoster(),
                           capture_factory=lambda c, s: FakeCapture(c, s))
    assert svc.check_token("tok") is True
    assert svc.check_token("bad") is False
    assert svc.check_token(None) is False
    assert svc.stats["rejected_token"] == 2


def test_health_reports_cameras_and_models(tmp_path):
    svc = _service(tmp_path)
    svc.handle_task(_spec())
    code, body = svc.handle_health()
    assert code == 200 and body["status"] == "ok"
    assert body["cameras"][0]["camera_id"] == "cam1" and body["cameras"][0]["connected"] is True
    assert body["loaded_models"] == ["a.bmodel"]
    assert body["tasks"] == ["cam1"]
    svc.stop()


def test_task_endpoint_valid_and_invalid(tmp_path):
    svc = _service(tmp_path)
    code, body = svc.handle_task(_spec())
    assert code == 200 and body["types"] == ["fire"]
    assert svc.created_captures[0].started is True
    assert svc.store.get("cam1")["camera_id"] == "cam1"
    code, body = svc.handle_task({"camera_id": ""})
    assert code == 400 and "camera_id" in body["detail"]
    svc.stop()


def test_detect_acks_fast_then_posts_result(tmp_path):
    det, poster = FakeDetector(), FakePoster()
    svc = _service(tmp_path, detector=det, poster=poster)
    svc.handle_task(_spec())
    code, body = svc.handle_detect({"camera_id": "cam1", "types": ["fire"],
                                    "request_id": "r1", "ts": time.time()})
    assert (code, body["status"]) == (200, "accepted")
    assert _wait(lambda: len(poster.posted) == 1)
    assert det.calls == [("cam1", ["fire"], 1, "r1")]
    assert poster.posted[0]["request_id"] == "r1"
    assert svc.stats["post_ok"] == 1 and svc.stats["detect"] == 1
    svc.stop()


def test_detect_rejects_unknown_camera_and_bad_request(tmp_path):
    svc = _service(tmp_path)
    assert svc.handle_detect({"camera_id": "nope", "types": ["fire"], "request_id": "r"})[0] == 404
    assert svc.handle_detect({"types": ["fire"], "request_id": "r"})[0] == 400
    svc.stop()


def test_detect_returns_busy_when_inflight_saturated(tmp_path):
    """在途达上限时快速返回 busy，不入队、不触发推理。"""
    det = FakeDetector()
    svc = _service(tmp_path, detector=det)
    svc.handle_task(_spec())
    svc._max_inflight = 1
    svc._inflight = 1  # 模拟已有一个在途
    code, body = svc.handle_detect({"camera_id": "cam1", "types": ["fire"],
                                    "request_id": "r-busy", "ts": time.time()})
    assert (code, body["status"]) == (200, "busy")
    assert svc.stats["rejected_busy"] == 1
    assert det.calls == []
    svc.stop()


def test_inflight_slot_is_released_after_detect(tmp_path):
    """每个请求结束后必须归还在途名额，否则会永久 busy。"""
    svc = _service(tmp_path)
    svc.handle_task(_spec())
    svc.handle_detect({"camera_id": "cam1", "types": ["fire"],
                       "request_id": "r1", "ts": time.time()})
    assert _wait(lambda: svc._inflight == 0)
    svc.stop()


def test_server_backlog_raised_above_stdlib_default(tmp_path):
    """stdlib 默认 request_queue_size=5，突发并发会被 SYN 重传/复位；需调大。"""
    svc = _service(tmp_path)
    server = svc.make_server()
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        assert server.request_queue_size >= 64
    finally:
        server.shutdown()
        server.server_close()
        svc.stop()


def test_detect_skips_stale_requests(tmp_path):
    det, poster = FakeDetector(), FakePoster()
    svc = _service(tmp_path, detector=det, poster=poster)
    svc.handle_task(_spec())
    code, body = svc.handle_detect({"camera_id": "cam1", "types": ["fire"],
                                    "request_id": "old", "ts": time.time() - 60})
    assert (code, body["status"]) == (200, "stale")
    time.sleep(0.1)
    assert det.calls == [] and poster.posted == [] and svc.stats["stale"] == 1
    svc.stop()


def test_detect_without_frame_posts_nothing(tmp_path):
    det, poster = FakeDetector(), FakePoster()
    svc = _service(tmp_path, detector=det, poster=poster, frame=None)
    svc.handle_task(_spec())
    cap = svc.created_captures[0]
    cap._frame = None
    svc.handle_detect({"camera_id": "cam1", "types": ["fire"], "request_id": "r", "ts": time.time()})
    assert _wait(lambda: svc.stats["no_frame"] == 1)
    assert poster.posted == []
    svc.stop()


def test_detect_error_is_counted_not_raised(tmp_path):
    det, poster = FakeDetector(fail=True), FakePoster()
    svc = _service(tmp_path, detector=det, poster=poster)
    svc.handle_task(_spec())
    svc.handle_detect({"camera_id": "cam1", "types": ["fire"], "request_id": "r", "ts": time.time()})
    assert _wait(lambda: svc.stats["detect_error"] == 1)
    assert poster.posted == []
    svc.stop()


def test_load_tasks_restores_captures_after_restart(tmp_path):
    first = _service(tmp_path)
    first.handle_task(_spec("camA"))
    first.stop()

    svc = _service(tmp_path)
    restored = svc.load_tasks()
    assert list(restored) == ["camA"]
    assert svc.created_captures[0].started is True
    svc.stop()


def test_http_round_trip_health_and_token(tmp_path):
    poster = FakePoster()
    svc = _service(tmp_path, poster=poster)
    svc.handle_task(_spec())
    server = svc.make_server()
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            assert r.status == 200 and json.loads(r.read())["status"] == "ok"

        req = urllib.request.Request(f"{base}/detect", method="POST",
                                     data=json.dumps({"camera_id": "cam1", "types": ["fire"],
                                                      "request_id": "h1", "ts": time.time()}).encode(),
                                     headers={"X-Worker-Token": "wrong"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == 401

        req = urllib.request.Request(f"{base}/detect", method="POST",
                                     data=json.dumps({"camera_id": "cam1", "types": ["fire"],
                                                      "request_id": "h2", "ts": time.time()}).encode(),
                                     headers={"X-Worker-Token": "tok"})
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200 and json.loads(r.read())["status"] == "accepted"
        assert _wait(lambda: len(poster.posted) == 1)
        assert poster.posted[0]["request_id"] == "h2"

        req = urllib.request.Request(f"{base}/nope", method="POST", data=b"{}",
                                     headers={"X-Worker-Token": "tok"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == 404
    finally:
        server.shutdown()
        svc.stop()


def test_result_poster_payload_headers_and_retry(monkeypatch):
    seen = []

    class Resp:
        def read(self):
            return b'{"status":"ok"}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=None):
        seen.append((req.full_url, dict(req.headers), json.loads(req.data.decode()), timeout))
        if len(seen) == 1:
            raise OSError("connection refused")
        return Resp()

    monkeypatch.setattr(ag.urllib.request, "urlopen", fake_urlopen)
    poster = ag.ResultPoster("http://host:8000/", "tok", retries=1)
    assert poster.post({"request_id": "r", "camera_id": "c"}) is True
    assert len(seen) == 2
    assert seen[0][0] == "http://host:8000/api/worker/result"
    assert seen[0][1]["X-worker-token"] == "tok"
    assert seen[0][2] == {"request_id": "r", "camera_id": "c"}

    monkeypatch.setattr(ag.urllib.request, "urlopen",
                        lambda req, timeout=None: (_ for _ in ()).throw(OSError("nope")))
    assert ag.ResultPoster("http://host", "t", retries=0).post({"request_id": "x"}) is False
    assert ag.ResultPoster("", "t").post({"request_id": "x"}) is False


def test_health_reports_latency_metrics(tmp_path):
    """health 暴露推理时延（滑动窗口 p50/p95/max + 累计均值）与相机帧龄。"""
    det, poster = FakeDetector(), FakePoster()
    svc = _service(tmp_path, detector=det, poster=poster)
    svc.handle_task(_spec())
    svc.handle_detect({"camera_id": "cam1", "types": ["fire"],
                       "request_id": "r1", "ts": time.time()})
    assert _wait(lambda: svc.stats["post_ok"] == 1)
    code, body = svc.handle_health()
    assert code == 200
    lat = body["latency_ms"]
    assert lat["count"] == 1 and lat["window"] == 1
    assert lat["last"] == 1.0 and lat["p50"] == 1.0 and lat["p95"] == 1.0 and lat["max"] == 1.0
    assert lat["avg"] == 1.0
    assert "frame_age_s" in body["cameras"][0]
    svc.stop()


def test_remove_task_stops_capture_and_forgets(tmp_path):
    """DELETE /task 语义：删除落盘 TaskSpec 并停止该相机采集。"""
    svc = _service(tmp_path)
    svc.handle_task(_spec("cam1"))
    code, body = svc.handle_remove_task({"camera_id": "cam1"})
    assert code == 200 and body == {"status": "ok", "camera_id": "cam1", "removed": True}
    assert svc.store.get("cam1") is None
    assert svc.created_captures[0].stopped is True
    assert svc.handle_health()[1]["tasks"] == []
    # 再次删除幂等
    code, body = svc.handle_remove_task({"camera_id": "cam1"})
    assert code == 200 and body["removed"] is False
    assert svc.handle_remove_task({})[0] == 400
    svc.stop()


def test_http_delete_task_round_trip(tmp_path):
    svc = _service(tmp_path)
    svc.handle_task(_spec())
    server = svc.make_server()
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        req = urllib.request.Request(f"{base}/task?camera_id=cam1", method="DELETE",
                                     headers={"X-Worker-Token": "wrong"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == 401

        req = urllib.request.Request(f"{base}/task?camera_id=cam1", method="DELETE",
                                     headers={"X-Worker-Token": "tok"})
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200 and json.loads(r.read())["removed"] is True
        assert svc.store.get("cam1") is None

        req = urllib.request.Request(f"{base}/nope", method="DELETE",
                                     headers={"X-Worker-Token": "tok"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == 404
    finally:
        server.shutdown()
        svc.stop()
def test_capture_mode_defaults_to_continuous():
    assert ag.WorkerService._capture_mode({}) == "continuous"
    assert ag.WorkerService._capture_mode({"decode": {}}) == "continuous"
    assert ag.WorkerService._capture_mode({"decode": {"mode": None}}) == "continuous"


def test_capture_mode_normalizes_ondemand():
    assert ag.WorkerService._capture_mode({"decode": {"mode": "OnDemand"}}) == "ondemand"


def test_build_capture_selects_ondemand_without_factory():
    svc = ag.WorkerService({"token": "tok", "capture_idle_close_s": 2.5},
                           detector=FakeDetector(), poster=FakePoster())
    cap = svc._build_capture("cam1", "rtsp://x/y", {"decode": {"mode": "ondemand"}})
    assert isinstance(cap, ag.OnDemandCapture)
    assert cap._idle_close_s == 2.5


def test_build_capture_defaults_to_continuous_capture():
    svc = ag.WorkerService({"token": "tok"}, detector=FakeDetector(), poster=FakePoster())
    cap = svc._build_capture("cam1", "rtsp://x/y", {})
    assert isinstance(cap, ag.CameraCapture)


def test_build_capture_factory_takes_precedence():
    sentinel = object()
    svc = ag.WorkerService({"token": "tok"}, detector=FakeDetector(), poster=FakePoster(),
                           capture_factory=lambda c, s: sentinel)
    assert svc._build_capture("cam1", "rtsp://x/y", {"decode": {"mode": "ondemand"}}) is sentinel
