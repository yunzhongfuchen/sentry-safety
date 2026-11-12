# tests/test_remote_detector.py
import base64
import time

import cv2
import numpy as np
import pytest

from backend.safety_detection import detector_core
from backend.safety_detection.detector_core import MultiDetector
from backend.remote.remote_detector import RemoteDetector

FIRE = {
    "label": "明火", "color": "#888888", "post_process": "yolo_relation",
    "models": [{"model_key": "k1", "model_path": "m.pt", "model_confidence": 0.5}],
    "rule": {"groups": [{"conditions": [{"left": {"model_key": "k1", "classes": [2]}, "op": "exists"}]}]},
    "defaults": {"interval": 10, "threshold": 0.5, "cooldown": 60, "verification_frame_count": 1,
                 "verification_frame_interval": 1.0, "consecutive_required": 1, "use_vlm": False,
                 "static_filter": False, "overlap_filter": False},
}


class _Reg:
    def get(self, dt):
        return FIRE if dt == "fire" else None

    def merge_camera_config(self, dt, cfg):
        base = dict(FIRE["defaults"])
        base.update(cfg or {})
        return base

    def get_color_bgr(self, dt):
        return (0, 255, 0)

    def all_types(self):
        return ["fire"]


class _StubStrategy:
    def run(self, d):
        pass

    def stop(self):
        pass


class _StubCamMgr:
    def __init__(self):
        self.frames = {}

    def clear_all_detection_frames(self, cid):
        pass

    def add_detection_frame(self, cid, dt, ts, jpg, maxlen=None):
        self.frames.setdefault((cid, dt), []).append((ts, jpg))

    def get_detection_frames(self, cid, dt):
        return self.frames.get((cid, dt), [])

    def clear_detection_frames(self, cid, dt):
        self.frames.pop((cid, dt), None)

    def get_frame_seq(self, cid):
        return 0


class _StubDetector:
    def judge(self, detection_types, raw_by_path, frame, roi_map=None):
        return {"fire": {"detected": True, "boxes": [[1, 2, 30, 40]], "scores": [0.9],
                         "max_confidence": 0.9, "subjects": []}}


class _StubManager:
    def is_remote(self, cid):
        return True


def _jpeg_b64():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _install_reset_spy(monkeypatch, md):
    calls = []
    real = md._reset_detection_progress

    def spy(camera_id, dtype, schedule):
        calls.append((camera_id, dtype))
        return real(camera_id, dtype, schedule)

    monkeypatch.setattr(md, "_reset_detection_progress", spy)
    return calls


@pytest.fixture
def wired(monkeypatch):
    monkeypatch.setattr(detector_core, "registry", _Reg())
    cam = _StubCamMgr()
    triggers = []
    md = MultiDetector(cam, safety_detector=None, vlm_queue=None, strategy=_StubStrategy(),
                       trigger_callback=lambda c, d, f, r: triggers.append((c, d)))
    md.register_camera("cam1", {"fire": {"enabled": True}})
    det = RemoteDetector(md, _StubManager(), _StubDetector())
    rid = det.register_pending("cam1", ["fire"])
    return md, det, cam, triggers, rid


def test_inflight_guard(wired):
    md, det, cam, triggers, rid = wired
    assert det.is_busy("cam1", "fire")
    assert det.register_pending("cam1", ["fire"]) is None


def test_on_worker_result_triggers_alarm(wired):
    md, det, cam, triggers, rid = wired
    payload = {"request_id": rid, "camera_id": "cam1", "frame_size": [32, 32],
               "frame_jpeg_b64": _jpeg_b64(), "roi_applied": True,
               "types": {"fire": {"raw_by_model": {"k1": [{"xyxy": [1, 2, 30, 40], "class_id": 2, "confidence": 0.9}]}}}}
    det.on_worker_result(payload)
    assert triggers == [("cam1", "fire")]
    assert not det.is_busy("cam1", "fire")


def test_on_error_clears_inflight(wired):
    md, det, cam, triggers, rid = wired
    det.on_error(rid)
    assert not det.is_busy("cam1", "fire")
    assert triggers == []


def test_inflight_timeout_recovers(wired, monkeypatch):
    md, _det0, cam, triggers, _old = wired
    det = RemoteDetector(md, _StubManager(), _StubDetector(), request_timeout_ms=100, lease_grace_s=0.05)
    calls = _install_reset_spy(monkeypatch, md)
    rid = det.register_pending("cam1", ["fire"])
    assert det.is_busy("cam1", "fire")
    time.sleep(0.2)  # lease = HTTP 0.1s + grace 0.05s
    assert det.is_busy("cam1", "fire") is False
    assert ("cam1", "fire") in calls
    rid2 = det.register_pending("cam1", ["fire"])
    assert rid2 is not None
    assert rid2 != rid


def _result_payload(rid, b64):
    return {"request_id": rid, "camera_id": "cam1", "frame_size": [32, 32],
            "frame_jpeg_b64": b64, "roi_applied": True,
            "types": {"fire": {"raw_by_model": {"k1": [
                {"xyxy": [1, 2, 30, 40], "class_id": 2, "confidence": 0.9}]}}}}


def test_result_inside_lease_grace_accepted(wired):
    md, _d0, cam, triggers, _old = wired
    # HTTP 超时 0.1s，租约 0.4s：0.15s 到达（已过 HTTP 截止）仍须接受
    det = RemoteDetector(md, _StubManager(), _StubDetector(), request_timeout_ms=100, lease_grace_s=0.3)
    rid = det.register_pending("cam1", ["fire"])
    time.sleep(0.15)
    det.on_worker_result(_result_payload(rid, _jpeg_b64()))
    assert triggers == [("cam1", "fire")]
    assert not det.is_busy("cam1", "fire")


def test_result_after_lease_pruned_resets_progress(wired, monkeypatch):
    md, _d0, cam, triggers, _old = wired
    det = RemoteDetector(md, _StubManager(), _StubDetector(), request_timeout_ms=100, lease_grace_s=0.1)
    calls = _install_reset_spy(monkeypatch, md)
    rid = det.register_pending("cam1", ["fire"])
    time.sleep(0.25)  # 超过租约 0.2s
    assert det.is_busy("cam1", "fire") is False  # 触发裁剪
    assert ("cam1", "fire") in calls
    det.on_worker_result(_result_payload(rid, _jpeg_b64()))  # 迟到结果被丢弃
    assert triggers == []


def _img_b64(fill):
    img = np.full((32, 32, 3), fill, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _decode(b64):
    return cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)


def test_remote_multiframe_round_accumulates_worker_frames(monkeypatch):
    monkeypatch.setattr(detector_core, "registry", _Reg())
    cam = _StubCamMgr()
    captured = []
    md = MultiDetector(cam, safety_detector=None, vlm_queue=None, strategy=_StubStrategy(),
                       trigger_callback=lambda c, d, f, r: captured.append((f, r)))
    md.register_camera("cam1", {"fire": {"enabled": True, "verification_frame_count": 2}})
    det = RemoteDetector(md, _StubManager(), _StubDetector())
    b1, b2 = _img_b64(10), _img_b64(200)

    r1 = det.register_pending("cam1", ["fire"])
    det.on_worker_result(_result_payload(r1, b1))
    assert captured == []
    assert len(cam.get_detection_frames("cam1", "fire")) == 1

    r2 = det.register_pending("cam1", ["fire"])
    det.on_worker_result(_result_payload(r2, b2))
    assert len(captured) == 1
    frame, result = captured[0]
    # 证据序列累积 worker 实际回传的两帧，触发帧为本轮最后一帧
    assert len(result["detection_frames"]) == 2
    assert np.array_equal(frame, _decode(b2))
    assert not np.array_equal(frame, _decode(b1))


def test_on_error_resets_progress(wired, monkeypatch):
    md, det, cam, triggers, rid = wired
    calls = _install_reset_spy(monkeypatch, md)
    det.on_error(rid)
    assert calls == [("cam1", "fire")]
    assert not det.is_busy("cam1", "fire")
    assert triggers == []


class _StubVLMQueue:
    def __init__(self):
        self.tasks = []

    def submit(self, task):
        self.tasks.append(task)


def test_vlm_multiframe_sequence_matches_evidence_frames(monkeypatch):
    """多帧检测：VLM 收到的是整段证据序列（多帧），且与落盘证据帧逐字节同源。

    对应 spec §1.4「帧回传」与 §13 澄清：worker 每次 detect 只回传
    「实际推理的那一帧」，主机按检测轮把多帧累积成检测序列；VLM 取该序列最后
    MAX_VLM_REVIEW_FRAMES 帧，与证据帧是同一批 bytes（非单帧、非缓存中的其它帧）。
    """
    monkeypatch.setattr(detector_core, "registry", _Reg())
    cam = _StubCamMgr()
    vlm = _StubVLMQueue()
    captured = []
    md = MultiDetector(cam, safety_detector=None, vlm_queue=vlm, strategy=_StubStrategy(),
                       trigger_callback=lambda c, d, f, r: captured.append((f, r)))
    md.register_camera("cam1", {"fire": {"enabled": True, "verification_frame_count": 1,
                                         "consecutive_required": 3, "use_vlm": True}})
    det = RemoteDetector(md, _StubManager(), _StubDetector())

    def _big(fill):
        img = np.full((256, 256, 3), fill, dtype=np.uint8)
        ok, buf = cv2.imencode(".jpg", img)
        assert ok
        return base64.b64encode(buf.tobytes()).decode("utf-8")

    fills = (10, 80, 200)
    worker_frames = [_big(f) for f in fills]

    for b in worker_frames:
        rid = det.register_pending("cam1", ["fire"])
        det.on_worker_result(_result_payload(rid, b))

    assert len(captured) == 1
    evidence = captured[0][1]["detection_frames"]
    assert len(evidence) == 3, "证据序列应累积三次检测轮的实际推理帧"

    def _dec(jpg_bytes):
        return cv2.imdecode(np.frombuffer(jpg_bytes, np.uint8), cv2.IMREAD_COLOR)

    evidence_frames = [_dec(jpg) for _, jpg in evidence]

    # VLM 拿到的是同一段序列（多帧），而不是单帧
    assert len(vlm.tasks) == 1
    vlm_frames = vlm.tasks[0]["frames"]
    assert len(vlm_frames) == 3

    # VLM 帧与证据帧必须是同一批 bytes -> 逐像素完全一致
    for vf, ef in zip(vlm_frames, evidence_frames):
        assert np.array_equal(vf, ef)

    # 证据/VLM 帧确由 worker 实际回传帧派生（整帧均值最接近对应帧，顺序一致）；
    # 允许主机叠加时间戳与有损重编码带来的差异，故按最近值匹配而非精确阈值
    for ef, fill in zip(evidence_frames, fills):
        mean_v = float(ef.mean())
        nearest = min(fills, key=lambda f: abs(mean_v - f))
        assert nearest == fill


class _StubClient:
    def __init__(self, status="accepted"):
        self.status = status
        self.calls = []

    def detect(self, camera_id, types, request_id):
        self.calls.append((camera_id, tuple(types), request_id))
        return {"status": self.status, "request_id": request_id}


class _DisplayManager(_StubManager):
    """带 client_for/types_for 的 manager 桩（主画面远端检测需要）。"""

    def __init__(self, remote=True, client=None, types=("fire",)):
        self._remote = remote
        self._client = client
        self._types = set(types)

    def is_remote(self, cid):
        return self._remote

    def client_for(self, cid):
        return self._client

    def types_for(self, cid):
        return set(self._types)


def test_display_detect_routes_worker_result_to_callback(wired):
    """主画面远端检测：结果只送 callback，不触发告警、不占用告警 in-flight 账本。"""
    md, _d0, _cam, triggers, _old = wired
    det = RemoteDetector(md, _DisplayManager(client=_StubClient()), _StubDetector())
    got = []
    rid = det.submit_display_detect(
        "cam1", ["fire"], lambda cid, res, size: got.append((cid, res, size))
    )
    assert rid is not None
    det.on_worker_result(_result_payload(rid, _jpeg_b64()))
    assert len(got) == 1
    cid, res, size = got[0]
    assert cid == "cam1"
    assert res["fire"]["boxes"] == [[1, 2, 30, 40]]
    assert size == (32, 32)
    assert triggers == []  # 主画面检测绝不告警


def test_display_detect_does_not_block_alarm_ledger(wired):
    """显示请求与告警采样账本隔离：在途显示请求不妨碍该类型告警派发。"""
    md, _d0, _cam, _t, _old = wired
    det = RemoteDetector(md, _DisplayManager(client=_StubClient()), _StubDetector())
    rid = det.submit_display_detect("cam1", ["fire"], lambda *a: None)
    assert rid is not None
    assert det.is_busy("cam1", "fire") is False
    assert det.register_pending("cam1", ["fire"]) is not None


def test_display_detect_returns_none_when_not_dispatchable(wired):
    md, *_ = wired
    not_remote = RemoteDetector(md, _DisplayManager(remote=False, client=_StubClient()), _StubDetector())
    assert not_remote.submit_display_detect("cam1", ["fire"], lambda *a: None) is None
    no_client = RemoteDetector(md, _DisplayManager(client=None), _StubDetector())
    assert no_client.submit_display_detect("cam1", ["fire"], lambda *a: None) is None
    empty = RemoteDetector(md, _DisplayManager(client=_StubClient()), _StubDetector())
    assert empty.submit_display_detect("cam1", [], lambda *a: None) is None


def test_remote_types_for_delegates_to_manager(wired):
    md, *_ = wired
    det = RemoteDetector(md, _DisplayManager(types=("fire", "smoke")), _StubDetector())
    assert det.remote_types_for("cam1") == {"fire", "smoke"}


def test_display_detect_busy_ack_releases_pending(wired):
    """worker 未受理（busy）时立即释放显示账本并通知调用方释放占位，迟到结果不回调。"""
    md, *_ = wired
    det = RemoteDetector(md, _DisplayManager(client=_StubClient(status="busy")), _StubDetector())
    got = []
    rid = det.submit_display_detect("cam1", ["fire"], lambda *a: got.append(a))
    assert rid is not None
    deadline = time.time() + 2.0
    while det._display_pending and time.time() < deadline:
        time.sleep(0.01)
    assert det._display_pending == {}
    # busy 时立即回调一次 (cid, None, None) 释放在途占位，避免主画面空等整个租约
    assert got == [("cam1", None, None)]
    det.on_worker_result(_result_payload(rid, _jpeg_b64()))
    assert got == [("cam1", None, None)]  # 迟到结果不再回调



# ---------------------------------------------------------------------------
# pose（yolo_pose）：worker 回传 pose_subjects -> 主机包装成标准 result 并告警
# ---------------------------------------------------------------------------

SLEEP = {
    "label": "睡岗", "color": "#eab308", "post_process": "yolo_pose",
    "models": [{"model_key": "yolov8s-pose", "model_path": "yolov8s-pose.pt",
                "model_confidence": 0.1}],
    "rule": None,
    "defaults": {"interval": 10, "threshold": 0.5, "cooldown": 60, "verification_frame_count": 1,
                 "verification_frame_interval": 1.0, "consecutive_required": 1, "use_vlm": False,
                 "static_filter": False, "overlap_filter": False},
}


class _PoseReg(_Reg):
    def get(self, dt):
        if dt == "sleep":
            return SLEEP
        return FIRE if dt == "fire" else None

    def merge_camera_config(self, dt, cfg):
        base = dict(SLEEP["defaults"] if dt == "sleep" else FIRE["defaults"])
        base.update(cfg or {})
        return base

    def all_types(self):
        return ["fire", "sleep"]


def _pose_payload(rid, sleeping=True, conf=0.7):
    return {"request_id": rid, "camera_id": "cam1", "frame_size": [32, 32],
            "frame_jpeg_b64": _jpeg_b64(), "roi_applied": False,
            "types": {"sleep": {"pose_subjects": [
                {"box": [1, 2, 30, 40], "score": 0.8, "sleeping": sleeping,
                 "sleep_confidence": conf, "posture": "仰卧",
                 "keypoints": [[5, 5, 0.9]] * 17}]}}}


def test_pose_worker_result_alarms(monkeypatch):
    monkeypatch.setattr(detector_core, "registry", _PoseReg())
    cam = _StubCamMgr()
    captured = []
    md = MultiDetector(cam, safety_detector=None, vlm_queue=None, strategy=_StubStrategy(),
                       trigger_callback=lambda c, d, f, r: captured.append((c, d, r)))
    md.register_camera("cam1", {"sleep": {"enabled": True}})
    det = RemoteDetector(md, _StubManager(), _StubDetector())
    rid = det.register_pending("cam1", ["sleep"])
    det.on_worker_result(_pose_payload(rid, sleeping=True, conf=0.7))

    assert len(captured) == 1
    cid, dtype, res = captured[0]
    assert (cid, dtype) == ("cam1", "sleep")
    assert res["detected"] is True and res["count"] == 1
    assert res["subjects"][0]["sleeping"] is True
    assert res["max_confidence"] == 0.7


def test_pose_worker_result_not_sleeping_no_alarm(monkeypatch):
    monkeypatch.setattr(detector_core, "registry", _PoseReg())
    cam = _StubCamMgr()
    captured = []
    md = MultiDetector(cam, safety_detector=None, vlm_queue=None, strategy=_StubStrategy(),
                       trigger_callback=lambda c, d, f, r: captured.append((c, d, r)))
    md.register_camera("cam1", {"sleep": {"enabled": True}})
    det = RemoteDetector(md, _StubManager(), _StubDetector())
    rid = det.register_pending("cam1", ["sleep"])
    det.on_worker_result(_pose_payload(rid, sleeping=False, conf=0.0))
    assert captured == []