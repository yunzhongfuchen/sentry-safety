import numpy as np
import backend.inference_engine as ie
from backend.inference_engine import SafetyDetector, compute_conf_floor


FIRE_TYPE = {
    "post_process": "yolo_relation",
    "models": [{"model_key": "k1", "model_path": "m.pt", "model_confidence": 0.5}],
    "rule": {"groups": [{"conditions": [{"left": {"model_key": "k1", "classes": [2]}, "op": "exists"}]}]},
}


def _patch(monkeypatch):
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE_TYPE if dt == "fire" else None)


def test_compute_conf_floor(monkeypatch):
    _patch(monkeypatch)
    assert compute_conf_floor(["fire"], "m.pt") == 0.5


def test_infer_and_judge_compose(monkeypatch):
    _patch(monkeypatch)
    det = SafetyDetector(device="cpu")
    monkeypatch.setattr(det, "_run_model",
                        lambda mpath, frame, conf, is_pose, core_id=0:
                        [{"xyxy": [1, 2, 30, 40], "class_id": 2, "confidence": 0.9}])
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    raw = det.infer_raw(frame, ["fire"], core_id=0)
    assert "m.pt" in raw
    res = det.judge(["fire"], raw, frame, None)
    assert res["fire"]["detected"] is True
    assert res["fire"]["boxes"]


def test_detect_matches_compose(monkeypatch):
    _patch(monkeypatch)
    det = SafetyDetector(device="cpu")
    monkeypatch.setattr(det, "_run_model",
                        lambda mpath, frame, conf, is_pose, core_id=0:
                        [{"xyxy": [1, 2, 30, 40], "class_id": 2, "confidence": 0.9}])
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    out = det.detect(frame, ["fire"], core_id=0)
    assert out["fire"]["detected"] is True
