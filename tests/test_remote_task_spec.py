# tests/test_remote_task_spec.py
import backend.remote.task_spec as ts
import backend.inference_engine as ie

CAM = {
    "camera_id": "cam1", "source": "rtsp://x", "source_type": "auto",
    "fps": 15, "width": None, "height": None,
    "detection_types": {
        "fire": {"enabled": True, "roi": [[0, 0, 1, 1]], "roi_invert": False},
        "smoke": {"enabled": False},
    },
}

FIRE = {
    "post_process": "yolo_relation",
    "models": [{"model_key": "k1", "model_path": "m.pt", "model_confidence": 0.5}],
    "rule": {"groups": [{"conditions": [{"left": {"model_key": "k1", "classes": [2, 3]}, "op": "exists"}]}]},
}


def test_build_spec_only_enabled(monkeypatch):
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE if dt == "fire" else None)
    monkeypatch.setattr(ts, "resolve_bmodel", lambda key, chip="bm1684x": {"file": "m_bm1684x_int8.bmodel", "quant": "int8", "input_size": [640, 640]})
    spec = ts.build_task_spec(CAM)
    assert spec["camera_id"] == "cam1"
    assert set(spec["types"].keys()) == {"fire"}
    m = spec["types"]["fire"]["models"][0]
    assert m["bmodel"] == "m_bm1684x_int8.bmodel"
    assert m["conf_floor"] == 0.5
    assert m["classes"] == [2, 3]
    assert spec["types"]["fire"]["roi"] == [[0, 0, 1, 1]]


def test_build_spec_unconverted_model_skipped(monkeypatch):
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE if dt == "fire" else None)
    monkeypatch.setattr(ts, "resolve_bmodel", lambda key, chip="bm1684x": None)
    assert ts.build_task_spec(CAM) is None


def test_build_spec_disabled_camera_returns_none(monkeypatch):
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE if dt == "fire" else None)
    monkeypatch.setattr(ts, "resolve_bmodel",
                        lambda key, chip="bm1684x": {"file": "m.bmodel", "quant": "int8", "input_size": [640, 640]})
    assert ts.build_task_spec(dict(CAM, enabled=False)) is None
