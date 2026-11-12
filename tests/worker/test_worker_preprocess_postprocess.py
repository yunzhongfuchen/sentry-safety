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


def test_iou_uses_both_boxes_bottom_edge():
    """y2 修正回归：取两框下沿的较小者，而非只看 box_b（旧写法会高估 IoU）。"""
    # a 完整包含 b 的下沿 -> 交集高度应为 b 的高度
    assert pp.iou([0, 0, 10, 10], [0, 5, 10, 20]) == pytest.approx(5 * 10 / (100 + 150 - 50))
    # b 的下沿远低于 a -> 旧写法 min(b[3], b[3]) 会算成 10*? 高估；正确值应被 a 的下沿截断
    inter_h = 10 - 5  # max(a_y1=5, b_y1=5)=5, min(a_y2=10, b_y2=999)=10
    assert pp.iou([5, 5, 15, 10], [5, 5, 15, 999]) == pytest.approx(
        inter_h * 10 / (10 * 5 + 10 * 994 - inter_h * 10)
    )
    # 旧 buggy 写法在下面这组上会得到非零（错误）IoU，修正后应为 0（纵向不相交）
    assert pp.iou([0, 0, 10, 10], [0, 50, 10, 60]) == 0.0


def _ref_decode(outputs, orig_shape, conf_floor=0.5, input_size=640, nms_threshold=0.45):
    """旧实现的忠实转写（含修正后的 iou），作为向量化版本的等价性参考。"""
    outputs = list(outputs)
    if not outputs or outputs[0] is None:
        return []
    preds = np.asarray(outputs[0])
    if preds.ndim == 3:
        preds = preds[0]
    elif preds.ndim != 2:
        return []
    preds = np.transpose(preds, (1, 0))
    boxes = []
    for pred in preds:
        conf = float(pred[4:].max())
        if conf < conf_floor:
            continue
        class_id = int(pred[4:].argmax())
        cx, cy, w, h = pred[:4]
        x1 = int((cx - w / 2) / input_size * orig_shape[1])
        y1 = int((cy - h / 2) / input_size * orig_shape[0])
        x2 = int((cx + w / 2) / input_size * orig_shape[1])
        y2 = int((cy + h / 2) / input_size * orig_shape[0])
        boxes.append({"xyxy": [x1, y1, x2, y2], "class_id": class_id, "confidence": conf})
    if len(boxes) > 1:
        boxes = _ref_nms(boxes, nms_threshold)
    return boxes


def _ref_nms(boxes, threshold=0.45):
    boxes = sorted(boxes, key=lambda x: x["confidence"], reverse=True)
    keep = []
    while boxes:
        best = boxes.pop(0)
        keep.append(best)
        boxes = [b for b in boxes if pp.iou(best["xyxy"], b["xyxy"]) < threshold]
    return keep


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 5, 8, 13])
@pytest.mark.parametrize("orig_shape", [(1080, 1920), (720, 1280)])
@pytest.mark.parametrize("conf_floor", [0.05, 0.3, 0.6])
def test_decode_yolo_vectorized_matches_reference(seed, orig_shape, conf_floor):
    """向量化 decode_yolo 与逐行参考实现逐值等价（含 NMS 抑制顺序）。"""
    outputs = _fake_yolo_output(seed=seed, nc=80, anchors=400)
    got = pp.decode_yolo(outputs, orig_shape, conf_floor=conf_floor)
    ref = _ref_decode(outputs, orig_shape, conf_floor=conf_floor)
    assert len(got) == len(ref)
    for g, r in zip(got, ref):
        assert g["xyxy"] == r["xyxy"]
        assert g["class_id"] == r["class_id"]
        assert g["confidence"] == r["confidence"]


def _sparse_yolo_output(nc=84, anchors=8400, n_boxes=60, seed=42):
    """接近真实模型在 conf_floor=0.5 下的稀疏分布（绝大多数 anchor 低于阈值）。"""
    rng = np.random.default_rng(seed)
    pred = np.zeros((4 + nc, anchors), dtype=np.float32)
    pred[:4] = rng.uniform(0, 640, size=(4, anchors))
    pred[4:] = 0.02
    idx = rng.choice(anchors, size=n_boxes, replace=False)
    pred[4, idx] = 0.9
    return [pred[None, ...]]


def test_decode_yolo_handles_real_anchor_count_quickly():
    """8400 anchor（yolo11s 实际输出规模）不应回退到 O(anchors) Python 循环。"""
    import time

    outputs = _sparse_yolo_output()
    t0 = time.perf_counter()
    boxes = pp.decode_yolo(outputs, (1080, 1920), conf_floor=0.5)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert len(boxes) >= 1
    # 旧实现约 86 ms（逐 anchor Python 循环）；向量化后应 < 10 ms，给足余量防回归
    assert elapsed_ms < 25.0, f"decode_yolo 过慢: {elapsed_ms:.1f} ms"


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


# ---------------------------------------------- 优化后的 preprocess 逐值 parity
#
# 2026-10-09 性能优化：NHWC→NCHW 的转置拷贝改到 uint8 上做，float 路径改为就地运算
# （720p→640 单帧 21ms → 9ms；见 docs/superpowers/notes/2026-10-09-node-inference-ceiling.md）。
# 这里用「旧实现忠实转写」做**逐值**断言，防止优化悄悄改变数值。

def _ref_preprocess(frame, input_shape, input_dtype, scale=1.0, zero_point=0.0,
                    pixel_scale=1.0):
    """优化前实现的忠实转写（逐值参考）。"""
    import cv2
    dims = [int(d) for d in input_shape]
    if len(dims) == 4:
        _n, c, h, w = dims
        layout = "nchw"
    else:
        h, w, c = dims
        layout = "nhwc"
    img = cv2.resize(frame, (w, h))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    data = img.astype(np.float32)
    scale = float(scale) if scale else 1.0
    zp = float(zero_point or 0.0)
    pixel_scale = float(pixel_scale) if pixel_scale else 1.0
    scaled = data * pixel_scale

    if int(input_dtype) == pre.BM_FLOAT32:
        out = (scaled - zp) * scale
    elif int(input_dtype) == pre.BM_UINT8:
        if abs(scale - 1.0) < pre._EPS and abs(pixel_scale - 1.0) < pre._EPS:
            out = data
        else:
            out = np.round(scaled / scale) + zp
        out = np.clip(out, 0, 255).astype(np.uint8)
    elif int(input_dtype) == pre.BM_INT8:
        out = np.clip(np.round(scaled / scale) + zp, -128, 127).astype(np.int8)
    else:
        raise ValueError(input_dtype)

    if layout == "nchw":
        out = np.transpose(out, (2, 0, 1))
        out = np.expand_dims(out, axis=0)
    return np.ascontiguousarray(out)


_PARITY_CASES = [
    (pre.BM_FLOAT32, [1, 3, 64, 64], 1.0, 0.0, 1.0),
    (pre.BM_FLOAT32, [1, 3, 64, 64], 1.0, 0.0, 1.0 / 255.0),
    (pre.BM_FLOAT32, [1, 3, 64, 64], 1.0, 0.0, 0.5),
    (pre.BM_FLOAT32, [1, 3, 64, 64], 0.5, 0.0, 1.0 / 255.0),
    (pre.BM_FLOAT32, [1, 3, 64, 64], 1.0, 3.0, 1.0 / 255.0),
    (pre.BM_FLOAT32, [1, 3, 64, 64], 0.25, -2.0, 1.0),
    (pre.BM_FLOAT32, [64, 64, 3], 1.0, 0.0, 1.0 / 255.0),
    (pre.BM_UINT8, [1, 3, 64, 64], 1.0, 0.0, 1.0),
    (pre.BM_UINT8, [1, 3, 64, 64], 1.0 / 255.0, 0.0, 1.0 / 255.0),
    (pre.BM_UINT8, [1, 3, 64, 64], 0.5, 0.0, 1.0 / 255.0),
    (pre.BM_UINT8, [1, 3, 64, 64], 0.5, 3.0, 1.0 / 255.0),
    (pre.BM_UINT8, [64, 64, 3], 1.0 / 255.0, 0.0, 1.0 / 255.0),
    (pre.BM_INT8, [1, 3, 64, 64], 1.0 / 255.0, 0.0, 1.0 / 255.0),
    (pre.BM_INT8, [64, 64, 3], 0.5, -4.0, 1.0 / 255.0),
]


@pytest.mark.parametrize("dtype,shape,scale,zp,ps", _PARITY_CASES)
def test_preprocess_optimized_is_bit_exact_vs_reference(dtype, shape, scale, zp, ps):
    frame = _frame()
    got = pre.preprocess(frame, shape, dtype, scale=scale, zero_point=zp, pixel_scale=ps)
    ref = _ref_preprocess(frame, shape, dtype, scale=scale, zero_point=zp, pixel_scale=ps)
    assert got.dtype == ref.dtype
    assert got.shape == ref.shape
    assert np.array_equal(got, ref), "preprocess 优化改变了数值"


def test_preprocess_returns_c_contiguous_for_bm_memcpy():
    """bm_memcpy_s2d 直接吃 buffer 指针，输出必须是 C 连续（转置后不能是 view）。"""
    frame = _frame()
    for shape in ([1, 3, 64, 64], [64, 64, 3]):
        for dtype in (pre.BM_FLOAT32, pre.BM_UINT8, pre.BM_INT8):
            out = pre.preprocess(frame, shape, dtype, scale=1.0 / 255.0)
            assert out.flags["C_CONTIGUOUS"], f"{shape} {dtype} 不是 C 连续"
