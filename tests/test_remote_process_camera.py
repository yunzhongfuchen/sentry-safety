import backend.safety_detection.detector_core as dc
from backend.safety_detection.detector_core import MultiDetector

FIRE = {
    "label": "明火", "color": "#888888", "post_process": "yolo_relation",
    "models": [{"model_key": "k1", "model_path": "m.pt"}],
    "rule": None,
    "defaults": {"interval": 0, "threshold": 0.5, "cooldown": 0, "verification_frame_count": 1,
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


class _CamMgr:
    def __init__(self):
        self.detected_calls = 0

    def get_latest_frame(self, cid):
        self.detected_calls += 1
        return None

    def clear_all_detection_frames(self, cid):
        pass

    def get_frame_seq(self, cid):
        return 0


class _Safety:
    def detect(self, *a, **k):
        raise AssertionError("local detect must not run for remote cameras")


class _FakeRemote:
    def __init__(self):
        self.submitted = []

    def is_remote(self, cid):
        return True

    def is_busy(self, cid, dt):
        return False

    def submit_detect(self, cid, dtypes):
        self.submitted.append((cid, list(dtypes)))


def test_remote_camera_delegates(monkeypatch):
    monkeypatch.setattr(dc, "registry", _Reg())
    cam = _CamMgr()
    md = MultiDetector(cam, safety_detector=_Safety(), vlm_queue=None, strategy=_StubStrategy())
    md.register_camera("cam1", {"fire": {"enabled": True}})
    fake = _FakeRemote()
    md.set_remote_detector(fake)
    md._process_camera("cam1", core_id=0)
    assert fake.submitted == [("cam1", ["fire"])]
    assert cam.detected_calls == 0
