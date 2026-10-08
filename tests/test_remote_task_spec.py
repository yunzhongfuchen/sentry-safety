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


FIRE_TWO = {
    "post_process": "yolo_relation",
    "models": [
        {"model_key": "k1", "model_path": "m.pt", "model_confidence": 0.5},
        {"model_key": "k2", "model_path": "n.pt", "model_confidence": 0.4},
    ],
    "rule": {"groups": [{"conditions": [
        {"left": {"model_key": "k1", "classes": [2]}, "op": "exists",
         "right": {"model_key": "k2", "classes": [7]}}]}]},
}


def test_build_spec_partially_converted_type_dropped(monkeypatch):
    """类型级原子性：任一模型未转换则整型不派发（避免只跑一半模型漏检）"""
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE_TWO if dt == "fire" else None)
    monkeypatch.setattr(ts, "resolve_bmodel",
                        lambda key, chip="bm1684x": {"file": "m.bmodel", "quant": "int8", "input_size": [640, 640]} if key == "k1" else None)
    assert ts.build_task_spec(CAM) is None


def test_build_spec_all_models_converted(monkeypatch):
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE_TWO if dt == "fire" else None)
    monkeypatch.setattr(ts, "resolve_bmodel",
                        lambda key, chip="bm1684x": {"file": f"{key}.bmodel", "quant": "int8", "input_size": [640, 640]})
    spec = ts.build_task_spec(CAM)
    assert [m["model_key"] for m in spec["types"]["fire"]["models"]] == ["k1", "k2"]


def test_build_spec_carries_pixel_scale(monkeypatch):
    """tpu-mlir bmodel 不含归一化算子：/255 归一化的模型必须把 pixel_scale 带给 worker。"""
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE if dt == "fire" else None)
    monkeypatch.setattr(ts, "resolve_bmodel",
                        lambda key, chip="bm1684x": {"file": "m.bmodel", "quant": "fp16",
                                                     "input_size": [640, 640],
                                                     "pixel_scale": 1.0 / 255.0})
    spec = ts.build_task_spec(CAM)
    assert spec["types"]["fire"]["models"][0]["pixel_scale"] == 1.0 / 255.0


def test_build_spec_pixel_scale_defaults_to_one(monkeypatch):
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE if dt == "fire" else None)
    monkeypatch.setattr(ts, "resolve_bmodel",
                        lambda key, chip="bm1684x": {"file": "m.bmodel"})
    spec = ts.build_task_spec(CAM)
    assert spec["types"]["fire"]["models"][0]["pixel_scale"] == 1.0
