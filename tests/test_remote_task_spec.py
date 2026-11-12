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


SMOKE_DEF = {
    "post_process": "yolo_relation",
    "models": [{"model_key": "k2", "model_path": "n.pt", "model_confidence": 0.4}],
    "rule": {},
}


def test_build_spec_disabled_convertible_type_goes_to_preview(monkeypatch):
    """未启用但已转换的类型进 preview_types（监控页预览），不进 types（不告警）。"""
    defs = {"fire": FIRE, "smoke": SMOKE_DEF}
    monkeypatch.setattr(ie.registry, "get", lambda dt: defs.get(dt))
    monkeypatch.setattr(ts, "resolve_bmodel",
                        lambda key, chip="bm1684x": {"file": f"{key}.bmodel", "quant": "int8",
                                                     "input_size": [640, 640]})
    spec = ts.build_task_spec(CAM)
    assert set(spec["types"]) == {"fire"}
    assert set(spec["preview_types"]) == {"smoke"}
    assert spec["preview_types"]["smoke"]["models"][0]["bmodel"] == "k2.bmodel"
    # ROI 等相机级配置同样带过去
    assert spec["preview_types"]["smoke"]["roi"] is None


def test_build_spec_can_omit_preview(monkeypatch):
    defs = {"fire": FIRE, "smoke": SMOKE_DEF}
    monkeypatch.setattr(ie.registry, "get", lambda dt: defs.get(dt))
    monkeypatch.setattr(ts, "resolve_bmodel",
                        lambda key, chip="bm1684x": {"file": f"{key}.bmodel", "quant": "int8",
                                                     "input_size": [640, 640]})
    spec = ts.build_task_spec(CAM, include_preview=False)
    assert set(spec["types"]) == {"fire"}
    assert "preview_types" not in spec


def test_build_spec_unconvertible_preview_type_dropped(monkeypatch):
    """预览类型未转换只是不预览，不影响已启用类型下发。"""
    defs = {"fire": FIRE, "smoke": SMOKE_DEF}
    monkeypatch.setattr(ie.registry, "get", lambda dt: defs.get(dt))
    monkeypatch.setattr(ts, "resolve_bmodel",
                        lambda key, chip="bm1684x": {"file": "k1.bmodel", "quant": "int8",
                                                     "input_size": [640, 640]} if key == "k1" else None)
    spec = ts.build_task_spec(CAM)
    assert set(spec["types"]) == {"fire"}
    assert "preview_types" not in spec


def test_build_spec_requires_an_enabled_type(monkeypatch):
    """只有预览类型（无任何 enabled）不下发：远端相机至少要有一个 enabled 类型。"""
    defs = {"fire": FIRE, "smoke": SMOKE_DEF}
    monkeypatch.setattr(ie.registry, "get", lambda dt: defs.get(dt))
    monkeypatch.setattr(ts, "resolve_bmodel",
                        lambda key, chip="bm1684x": {"file": f"{key}.bmodel", "quant": "int8",
                                                     "input_size": [640, 640]})
    cam = dict(CAM, detection_types={
        "fire": {"enabled": False},
        "smoke": {"enabled": False},
    })
    assert ts.build_task_spec(cam) is None