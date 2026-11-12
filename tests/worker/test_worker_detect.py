"""检测流水线单测（假 runner，验证契约与去重），不需要 TPU。"""
import base64

import numpy as np
import pytest

from worker.detect import BModelCache, WorkerDetector


class FakeRunner:
    def __init__(self, path, nc=2, anchors=6):
        self.path = path
        self.net_name = "net0"
        self.input_shapes = [[1, 3, 64, 64]]
        self.input_dtypes = [0]
        self.input_scales = [1.0]
        self.input_zero_points = [0]
        self.calls = 0
        self.closed = False
        self._out = np.zeros((1, 4 + nc, anchors), dtype=np.float32)
        self._out[0, 0, 0] = 32.0   # cx
        self._out[0, 1, 0] = 32.0   # cy
        self._out[0, 2, 0] = 16.0   # w
        self._out[0, 3, 0] = 16.0   # h
        self._out[0, 4, 0] = 0.9    # class0 分数
        self._out[0, 5, 0] = 0.1    # class1 分数

    def infer(self, inputs):
        self.calls += 1
        assert inputs[0].shape == (1, 3, 64, 64)
        assert inputs[0].dtype == np.float32
        return [self._out.copy()]

    def close(self):
        self.closed = True


def _spec(dtypes=("fire", "smoke"), bmodel="fire_smoke.bmodel"):
    return {
        "camera_id": "cam1",
        "source": "rtsp://x",
        "types": {
            d: {"post_process": "yolo_relation",
                "models": [{"model_key": "yolo11s_v4_std", "bmodel": bmodel,
                            "conf_floor": 0.5, "classes": [0]}]}
            for d in dtypes
        },
    }


def test_run_builds_host_compatible_payload_and_dedupes_shared_bmodel():
    cache = BModelCache(factory=FakeRunner)
    det = WorkerDetector(model_cache=cache)
    frame = np.zeros((64, 64, 3), np.uint8)
    payload = det.run("cam1", _spec(), ["fire", "smoke"], frame, frame_seq=7, request_id="rid-1")

    assert payload["request_id"] == "rid-1"
    assert payload["camera_id"] == "cam1"
    assert payload["frame_seq"] == 7
    assert payload["roi_applied"] is False
    assert isinstance(payload["infer_ms"], float)
    assert set(payload["types"]) == {"fire", "smoke"}
    for dtype in ("fire", "smoke"):
        raw = payload["types"][dtype]["raw_by_model"]
        assert set(raw) == {"yolo11s_v4_std"}
        assert raw["yolo11s_v4_std"][0]["class_id"] == 0
        assert raw["yolo11s_v4_std"][0]["confidence"] == pytest.approx(0.9, abs=1e-6)
    # 同一 bmodel 在同一帧只推理一次
    assert cache.get("fire_smoke.bmodel").calls == 1
    # 回传帧可解码
    assert base64.b64decode(payload["frame_jpeg_b64"])[:2] == b"\xff\xd8"


def test_run_skips_types_not_pushed_by_host():
    det = WorkerDetector(model_cache=BModelCache(factory=FakeRunner))
    frame = np.zeros((64, 64, 3), np.uint8)
    payload = det.run("cam1", _spec(dtypes=("fire",)), ["fire", "sleep"], frame, request_id="r")
    assert set(payload["types"]) == {"fire"}      # sleep 未下发 → 跳过而不是失败


def test_run_executes_preview_types_for_monitor_overlay():
    """preview_types 里的类型（未启用但已转换）在监控页请求时照常推理，不入告警 types。"""
    spec = _spec(dtypes=("fire",))
    spec["preview_types"] = {
        "sleep": {"post_process": "yolo_relation",
                  "models": [{"model_key": "yolo11s_joint", "bmodel": "fire_smoke.bmodel",
                              "conf_floor": 0.5, "classes": [0]}]},
    }
    cache = BModelCache(factory=FakeRunner)
    det = WorkerDetector(model_cache=cache)
    frame = np.zeros((64, 64, 3), np.uint8)
    payload = det.run("cam1", spec, ["fire", "sleep"], frame, request_id="r")
    assert set(payload["types"]) == {"fire", "sleep"}
    assert set(payload["types"]["sleep"]["raw_by_model"]) == {"yolo11s_joint"}
    # 同一帧共享 bmodel 仍只推理一次
    assert cache.get("fire_smoke.bmodel").calls == 1


def test_run_rejects_empty_frame_and_can_skip_jpeg():
    det = WorkerDetector(model_cache=BModelCache(factory=FakeRunner), encode_jpeg=False)
    with pytest.raises(ValueError):
        det.run("cam1", _spec(), ["fire"], None)
    payload = det.run("cam1", _spec(), ["fire"], np.zeros((16, 16, 3), np.uint8))
    assert payload["frame_jpeg_b64"] is None


def test_cache_reuses_runner_and_close_all():
    cache = BModelCache(factory=FakeRunner)
    r1 = cache.get("a.bmodel")
    assert cache.get("a.bmodel") is r1
    assert cache.loaded() == ["a.bmodel"]
    cache.close_all()
    assert r1.closed is True and cache.loaded() == []
