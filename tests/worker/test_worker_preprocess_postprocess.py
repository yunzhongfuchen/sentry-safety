"""worker 预处理/后处理与主机现状的 parity 单测（离线，Windows 可跑）。

目的：remote 路径产出的 raw boxes / 输入张量必须与本地路径**逐值一致**，
否则 relation 判定与精度门都会漂。
"""
import numpy as np
import pytest

from backend.inference_engine import SafetyDetector, _iou, _nms_boxes
from worker import postprocess as pp
from worker import preprocess as pre


# ---------------------------------------------------------------- 后处理 parity

def _fake_yolo_output(nc=80, anchors=200, seed=0):
    rng = np.random.default_rng(seed)
    pred = np.zeros((4 + nc, anchors), dtype=np.float32)
    pred[:4] = rng.uniform(0, 640, size=(4, anchors))
    pred[4:] = rng.uniform(0, 1, size=(nc, anchors))
    return [pred[None, ...]]


@pytest.mark.parametrize("seed", [0, 1, 2, 7])
@pytest.mark.parametrize("orig_shape,conf", [((1080, 1920), 0.5), ((720, 1280), 0.25), ((480, 640), 0.9)])
def test_decode_yolo_matches_host_postprocess_rknn(seed, orig_shape, conf):
    outputs = _fake_yolo_output(seed=seed)
    host = SafetyDetector._postprocess_rknn(outputs, orig_shape, conf_threshold=conf)
    mine = pp.decode_yolo(outputs, orig_shape, conf_floor=conf)
    assert mine == host


def test_decode_yolo_accepts_2d_output_and_rejects_junk():
    """2 维输出是相对主机的**有意**放宽（bmodel 可能不带 batch 维），独立断言其行为。"""
    outputs = _fake_yolo_output(seed=3)
    two_d = [outputs[0][0]]
    got = pp.decode_yolo(two_d, (720, 1280), conf_floor=0.4)
    assert got == pp.decode_yolo([outputs[0]], (720, 1280), conf_floor=0.4)
    assert len(got) > 0
    assert pp.decode_yolo([], (720, 1280)) == []
    assert pp.decode_yolo([None], (720, 1280)) == []
    assert pp.decode_yolo([np.zeros((2, 2, 2, 2), np.float32)], (720, 1280)) == []


@pytest.mark.parametrize("seed", [0, 5, 11])
def test_nms_and_iou_match_host(seed):
    rng = np.random.default_rng(seed)
    boxes = []
    for _ in range(30):
        x1, y1 = rng.integers(0, 300, size=2)
        x2, y2 = x1 + rng.integers(5, 200), y1 + rng.integers(5, 200)
        boxes.append({"xyxy": [int(x1), int(y1), int(x2), int(y2)],
                      "class_id": int(rng.integers(0, 3)),
                      "confidence": float(rng.uniform(0, 1))})
    assert pp.nms_boxes(list(boxes)) == _nms_boxes(list(boxes))
    for a, b in zip(boxes[:10], boxes[10:20]):
        assert pp.iou(a["xyxy"], b["xyxy"]) == pytest.approx(_iou(a["xyxy"], b["xyxy"]), abs=1e-12)
    assert pp.nms_boxes([]) == []
    assert pp.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_group_raw_by_model_normalizes():
    assert pp.group_raw_by_model({"k1": None, "k2": [{"xyxy": [1, 2, 3, 4]}]}) == \
        {"k1": [], "k2": [{"xyxy": [1, 2, 3, 4]}]}
    assert pp.group_raw_by_model(None) == {}


# ---------------------------------------------------------------- 预处理

def _frame(h=180, w=320, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def test_preprocess_float32_matches_host_resize_and_rgb():
    frame = _frame()
    host = SafetyDetector._preprocess(frame, (640, 640))        # uint8 NHWC
    mine = pre.preprocess(frame, [1, 3, 640, 640], pre.BM_FLOAT32)
    assert mine.dtype == np.float32
    assert mine.shape == (1, 3, 640, 640)
    expected = np.transpose(host[0].astype(np.float32), (2, 0, 1))[None, ...]
    assert np.array_equal(mine, expected)


def test_preprocess_uint8_scale_one_is_raw_pixels():
    frame = _frame()
    out = pre.preprocess(frame, [1, 3, 64, 64], pre.BM_UINT8, scale=1.0)
    assert out.dtype == np.uint8 and out.shape == (1, 3, 64, 64)
    host = SafetyDetector._preprocess(frame, (64, 64))
    assert np.array_equal(out, np.transpose(host[0], (2, 0, 1))[None, ...])


def test_preprocess_pixel_scale_255_matches_normalized_input():
    """pixel_scale=1/255 + float32 应等于 ultralytics/tpu-mlir 期望的 0..1 输入。"""
    frame = _frame()
    out = pre.preprocess(frame, [1, 3, 64, 64], pre.BM_FLOAT32,
                         pixel_scale=1.0 / 255.0)
    host = SafetyDetector._preprocess(frame, (64, 64))
    expected = np.transpose(host[0].astype(np.float32), (2, 0, 1))[None, ...] / 255.0
    assert out.dtype == np.float32
    # 乘 1/255 与除 255 在 float32 下最多差 1 ulp
    assert np.allclose(out, expected, atol=1e-6, rtol=0)
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_preprocess_default_pixel_scale_keeps_legacy_behaviour():
    frame = _frame()
    assert np.array_equal(
        pre.preprocess(frame, [1, 3, 32, 32], pre.BM_FLOAT32),
        pre.preprocess(frame, [1, 3, 32, 32], pre.BM_FLOAT32, pixel_scale=1.0),
    )


def test_preprocess_uint8_quant_with_pixel_scale():
    """uint8 量化：pixel_scale 与 bmodel scale 相同 ⇒ 回到 0..255 原始像素域。"""
    frame = _frame()
    out = pre.preprocess(frame, [1, 3, 32, 32], pre.BM_UINT8,
                         scale=1.0 / 255.0, pixel_scale=1.0 / 255.0)
    host = SafetyDetector._preprocess(frame, (32, 32))
    assert out.dtype == np.uint8
    assert np.array_equal(out, np.transpose(host[0], (2, 0, 1))[None, ...])


def test_preprocess_quant_paths_and_layouts():
    frame = _frame()
    u8 = pre.preprocess(frame, [1, 3, 32, 32], pre.BM_UINT8, scale=1.0 / 255.0)
    assert u8.dtype == np.uint8 and u8.max() <= 255
    i8 = pre.preprocess(frame, [64, 64, 3], pre.BM_INT8, scale=1.0 / 255.0)
    assert i8.dtype == np.int8 and i8.shape == (64, 64, 3) and i8.min() >= -128
    with pytest.raises(ValueError):
        pre.preprocess(frame, [1, 4, 32, 32], pre.BM_FLOAT32)
    with pytest.raises(ValueError):
        pre.preprocess(frame, [1, 3, 32], pre.BM_FLOAT32)
    with pytest.raises(ValueError):
        pre.preprocess(frame, [1, 3, 32, 32], 99)
    with pytest.raises(ValueError):
        pre.preprocess(np.zeros((0, 0, 3), np.uint8), [1, 3, 8, 8], pre.BM_FLOAT32)
