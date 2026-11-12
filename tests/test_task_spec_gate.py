"""TaskSpec 的 gate（人体证据门控）下发：有 bmodel 才下发，缺模型时优雅降级。"""
from backend.remote import task_spec


def _type_def(with_gate=True):
    td = {
        "label": "睡岗",
        "post_process": "yolo_pose",
        "models": [{"model_key": "yolov8s-pose", "model_path": "yolov8s-pose.pt",
                    "model_confidence": 0.1}],
        "rule": None,
    }
    if with_gate:
        td["gate_model"] = {"model_key": "yolo11s_joint", "classes": [0, 1],
                            "conf_floor": 0.3}
    return td


def _patch(monkeypatch, mapping):
    def fake(key, chip):
        return mapping.get(key)
    monkeypatch.setattr(task_spec, "resolve_bmodel", fake)
    monkeypatch.setattr(task_spec, "compute_conf_floor", lambda dts, path: 0.1)


POSECFG = {"model_key": "yolov8s-pose", "model_path": "yolov8s-pose.pt",
           "model_confidence": 0.1}


def test_gate_entry_emitted(monkeypatch):
    _patch(monkeypatch, {
        "yolov8s-pose": {"file": "yolov8s-pose_f16.bmodel", "pixel_scale": 0.00392156862745098},
        "yolo11s_joint": {"file": "best_clean_f16.bmodel", "pixel_scale": 0.00392156862745098},
    })
    entry = task_spec._build_type_entry("sleep", {}, _type_def(), "bm1684x", True)
    assert entry["gate"] == {
        "model_key": "yolo11s_joint",
        "bmodel": "best_clean_f16.bmodel",
        "classes": [0, 1],
        "conf_floor": 0.3,
        "pixel_scale": 0.00392156862745098,
    }


def test_gate_absent_when_not_configured(monkeypatch):
    _patch(monkeypatch, {
        "yolov8s-pose": {"file": "yolov8s-pose_f16.bmodel", "pixel_scale": 0.00392156862745098},
    })
    entry = task_spec._build_type_entry("sleep", {}, _type_def(False), "bm1684x", True)
    assert "gate" not in entry


def test_gate_absent_when_model_missing(monkeypatch):
    _patch(monkeypatch, {
        "yolov8s-pose": {"file": "yolov8s-pose_f16.bmodel", "pixel_scale": 0.00392156862745098},
    })
    entry = task_spec._build_type_entry("sleep", {}, _type_def(), "bm1684x", True)
    assert entry is not None and "gate" not in entry
