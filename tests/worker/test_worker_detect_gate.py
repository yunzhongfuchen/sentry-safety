"""门控模型（检测模型的人脸类）取框单测：只回传指定类别的框，缺配置时返回 None。"""
import numpy as np

from worker.detect import WorkerDetector


class FakeRunner:
    input_shapes = [[1, 3, 64, 64]]
    input_dtypes = [0]
    input_scales = [1.0]
    input_zero_points = [0]

    def __init__(self):
        out = np.zeros((1, 4 + 3, 4), dtype=np.float32)
        # anchor0：人脸（class1）高分
        out[0, 0:4, 0] = [32.0, 32.0, 16.0, 16.0]
        out[0, 4, 0] = 0.2
        out[0, 5, 0] = 0.9
        out[0, 6, 0] = 0.1
        # anchor1：火（class2）高分，应被过滤
        out[0, 0:4, 1] = [8.0, 8.0, 8.0, 8.0]
        out[0, 4, 1] = 0.1
        out[0, 5, 1] = 0.1
        out[0, 6, 1] = 0.85
        self._out = out

    def infer(self, inputs):
        return [self._out.copy()]


def _detector(runners):
    det = WorkerDetector.__new__(WorkerDetector)
    det.models = dict(runners)
    return det


def test_gate_needs_no_config_returns_none():
    det = _detector({})
    assert det._gate_person_boxes(None, np.zeros((64, 64, 3), dtype=np.uint8)) is None


def test_gate_without_loaded_model_returns_none():
    det = _detector({})
    gate = {"bmodel": "best_clean_f16.bmodel", "classes": [0, 1], "conf_floor": 0.3}
    assert det._gate_person_boxes(gate, np.zeros((64, 64, 3), dtype=np.uint8)) is None


def test_gate_filters_to_requested_classes():
    det = _detector({"best_clean_f16.bmodel": FakeRunner()})
    gate = {"bmodel": "best_clean_f16.bmodel", "classes": [0, 1], "conf_floor": 0.3,
            "pixel_scale": 1.0 / 255.0}
    boxes = det._gate_person_boxes(gate, np.full((64, 64, 3), 128, dtype=np.uint8))
    assert len(boxes) == 1
    assert boxes[0][2] > boxes[0][0]
