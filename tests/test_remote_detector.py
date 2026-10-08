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
    det = RemoteDetector(md, _StubManager(), _StubDetector(), request_timeout_ms=100)
    calls = _install_reset_spy(monkeypatch, md)
    rid = det.register_pending("cam1", ["fire"])
    assert det.is_busy("cam1", "fire")
    time.sleep(0.15)
    assert det.is_busy("cam1", "fire") is False
    assert ("cam1", "fire") in calls
    rid2 = det.register_pending("cam1", ["fire"])
    assert rid2 is not None
    assert rid2 != rid


def test_on_error_resets_progress(wired, monkeypatch):
    md, det, cam, triggers, rid = wired
    calls = _install_reset_spy(monkeypatch, md)
    det.on_error(rid)
    assert calls == [("cam1", "fire")]
    assert not det.is_busy("cam1", "fire")
    assert triggers == []
