"""worker 预处理/后处理单测（离线，Windows 可跑）。

原实现以主机 RKNN 路径（`_preprocess` / `_postprocess_rknn` / `_iou` / `_nms_boxes`）
为 parity 参考；该路径已随 RK3588 移除，这里改为对 worker 自身行为做独立断言。
"""
import numpy as np
import pytest

from worker import postprocess as pp
from worker import preprocess as pre


# ---------------------------------------------------------------- 后处理

def _fake_yolo_output(nc=80, anchors=200, seed=0):
    rng = np.random.default_rng(seed)
    pred = np.zeros((4 + nc, anchors), dtype=np.float32)
    pred[:4] = rng.uniform(0, 640, size=(4, anchors))
    pred[4:] = rng.uniform(0, 1, size=(nc, anchors))
    return [pred[None, ...]]


@pytest.mark.parametrize("seed", [0, 1, 2, 7])
@pytest.mark.parametrize("orig_shape", [(1080, 1920), (720, 1280), (480, 640)])
def test_decode_yolo_box_shape_and_schema(seed, orig_shape):
    got = pp.decode_yolo(_fake_yolo_output(seed=seed), orig_shape, conf_floor=0.5)
    assert isinstance(got, list)
    for b in got:
        assert set(b) == {"xyxy", "class_id", "confidence"}
        assert len(b["xyxy"]) == 4
        assert 0 <= b["class_id"] < 80


@pytest.mark.parametrize("seed", [0, 4, 9])
def test_decode_yolo_conf_floor_is_monotonic(seed):
    outputs = _fake_yolo_output(seed=seed)
    low = pp.decode_yolo(outputs, (720, 1280), conf_floor=0.1)
    high = pp.decode_yolo(outputs, (720, 1280), conf_floor=0.8)
    assert len(high) <= len(low)
    assert all(b["confidence"] >= 0.8 for b in high)


def test_decode_yolo_accepts_2d_output_and_rejects_junk():
    """2 维输出是相对主机的有意放宽（bmodel 可能不带 batch 维），独立断言其行为。"""
    outputs = _fake_yolo_output(seed=3)
    two_d = [outputs[0][0]]
    got = pp.decode_yolo(two_d, (720, 1280), conf_floor=0.4)
    assert got == pp.decode_yolo([outputs[0]], (720, 1280), conf_floor=0.4)
    assert len(got) > 0
    assert pp.decode_yolo([], (720, 1280)) == []
    assert pp.decode_yolo([None], (720, 1280)) == []
    assert pp.decode_yolo([np.zeros((2, 2, 2, 2), np.float32)], (720, 1280)) == []


def test_nms_boxes_dedupes_by_confidence():
    boxes = [
        {"xyxy": [0, 0, 100, 100], "class_id": 0, "confidence": 0.9},
        {"xyxy": [5, 5, 100, 100], "class_id": 0, "confidence": 0.8},      # 高度重叠 -> 被抑制
        {"xyxy": [500, 500, 600, 600], "class_id": 0, "confidence": 0.7},  # 远离 -> 保留
    ]
    kept = pp.nms_boxes([dict(b) for b in boxes])
    assert [b["confidence"] for b in kept] == [0.9, 0.7]
    assert pp.nms_boxes([]) == []


def test_iou_identical_and_disjoint():
    assert pp.iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1.0)
    assert pp.iou([0, 0, 10, 10], [100, 100, 110, 110]) == 0.0
    assert pp.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_group_raw_by_model_normalizes():
    assert pp.group_raw_by_model({"k1": None, "k2": [{"xyxy": [1, 2, 3, 4]}]}) == \
        {"k1": [], "k2": [{"xyxy": [1, 2, 3, 4]}]}
    assert pp.group_raw_by_model(None) == {}


# ---------------------------------------------------------------- 预处理

def _frame(h=180, w=320, seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)


def _ref_nhwc(frame, size):
    """主机等价参考：resize 到 size + BGR->RGB 的 uint8 NHWC。"""
    import cv2
    img = cv2.resize(frame, size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.expand_dims(img, axis=0)


def test_preprocess_float32_matches_resize_and_rgb():
    frame = _frame()
    host = _ref_nhwc(frame, (640, 640))
    mine = pre.preprocess(frame, [1, 3, 640, 640], pre.BM_FLOAT32)
    assert mine.dtype == np.float32
    assert mine.shape == (1, 3, 640, 640)
    expected = np.transpose(host[0].astype(np.float32), (2, 0, 1))[None, ...]
    assert np.array_equal(mine, expected)


def test_preprocess_uint8_scale_one_is_raw_pixels():
    frame = _frame()
    out = pre.preprocess(frame, [1, 3, 64, 64], pre.BM_UINT8, scale=1.0)
    assert out.dtype == np.uint8 and out.shape == (1, 3, 64, 64)
    host = _ref_nhwc(frame, (64, 64))
    assert np.array_equal(out, np.transpose(host[0], (2, 0, 1))[None, ...])


def test_preprocess_pixel_scale_255_matches_normalized_input():
    """pixel_scale=1/255 + float32 应得到 0..1 输入（与 ultralytics/tpu-mlir 期望一致）。"""
    frame = _frame()
    out = pre.preprocess(frame, [1, 3, 64, 64], pre.BM_FLOAT32, pixel_scale=1.0 / 255.0)
    host = _ref_nhwc(frame, (64, 64))
    expected = np.transpose(host[0].astype(np.float32), (2, 0, 1))[None, ...] / 255.0
    assert out.dtype == np.float32
    assert np.allclose(out, expected, atol=1e-6, rtol=0)
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_preprocess_default_pixel_scale_keeps_legacy_behaviour():
    frame = _frame()
    assert np.array_equal(
        pre.preprocess(frame, [1, 3, 32, 32], pre.BM_FLOAT32),
        pre.preprocess(frame, [1, 3, 32, 32], pre.BM_FLOAT32, pixel_scale=1.0),
    )


def test_preprocess_uint8_quant_with_pixel_scale():
    """uint8 量化：pixel_scale 与 bmodel scale 相同 ==> 回到 0..255 原始像素域。"""
    frame = _frame()
    out = pre.preprocess(frame, [1, 3, 32, 32], pre.BM_UINT8,
                         scale=1.0 / 255.0, pixel_scale=1.0 / 255.0)
    host = _ref_nhwc(frame, (32, 32))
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
