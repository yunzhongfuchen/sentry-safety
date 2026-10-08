import backend.remote.result as r
from backend.remote.result import rebuild_raw_by_path, pose_result_from_subjects

FIRE = {"models": [{"model_key": "k1", "model_path": "m.pt"}]}


def test_rebuild_raw_by_path(monkeypatch):
    monkeypatch.setattr(r.registry, "get", lambda dt: FIRE if dt == "fire" else None)
    worker_types = {"fire": {"raw_by_model": {"k1": [{"xyxy": [0, 0, 5, 5], "class_id": 2, "confidence": 0.9}]}}}
    raw = rebuild_raw_by_path(worker_types, "fire")
    assert "m.pt" in raw and raw["m.pt"][0]["class_id"] == 2


def test_pose_result_from_subjects():
    subjects = [{"box": [1, 2, 30, 40], "score": 0.8, "sleep_confidence": 0.7,
                 "posture": "lying", "keypoints": [], "sleeping": True}]
    res = pose_result_from_subjects({"models": [{"model_confidence": 0.1}]}, subjects)
    assert res["detected"] is True and res["count"] == 1
    assert res["max_confidence"] == 0.7
