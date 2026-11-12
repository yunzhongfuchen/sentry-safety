"""worker 侧预处理：与主机现状语义严格对齐（Plan 2 D5）。

主机侧对应实现：`backend/inference_engine.SafetyDetector._preprocess`
    cv2.resize(frame, (640, 640)) → COLOR_BGR2RGB → uint8 NHWC
本模块保持一致（**不做 letterbox**），仅把 layout/dtype 泛化到 bmodel 的实际输入。

输入域约定（Plan 3 实测，bmodel_dis 验证）：tpu-mlir 导出的 bmodel **不含归一化算子**，
模型输入就是归一化后的 f32 张量（tpu-mlir 校验器也是先 `(x - mean) * scale` 再喂）。
因此 `pixel_scale` 把 0..255 像素映到模型输入域：YOLO `/255` 类取 1/255
（`config/bmodels.json` 的 `pixel_scale` 字段，默认 1.0 = 原样）。

量化约定（在归一化之后按 bmodel 元信息做）：
- float32 输入：`(pixel * pixel_scale - zero_point) * scale`（scale 默认 1.0）。
- uint8 输入：scale/pixel_scale 都是 1.0 时直接喂 0..255 原始像素；
  否则 `round(pixel * pixel_scale / scale) + zp`，裁剪到 [0, 255]。
- int8 输入：`round(pixel * pixel_scale / scale) + zp`，裁剪到 [-128, 127]。
"""
from __future__ import annotations

import numpy as np

try:  # 节点上用 sophon-opencv；Windows 上用本地 opencv
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

BM_FLOAT32 = 0
BM_INT8 = 2
BM_UINT8 = 3

_EPS = 1e-9


def _layout(input_shape):
    """返回 ((w, h), layout)；input_shape 支持 NCHW(4) / NHWC(3)。"""
    dims = [int(d) for d in input_shape]
    if len(dims) == 4:
        _n, c, h, w = dims
        if c != 3:
            raise ValueError(f"仅支持 3 通道输入，收到 NCHW={dims}")
        return (w, h), "nchw"
    if len(dims) == 3:
        h, w, c = dims
        if c != 3:
            raise ValueError(f"仅支持 3 通道输入，收到 NHWC={dims}")
        return (w, h), "nhwc"
    raise ValueError(f"不支持的输入形状: {dims}")


def preprocess(frame_bgr: np.ndarray, input_shape, input_dtype: int,
               scale: float = 1.0, zero_point: float = 0.0,
               pixel_scale: float = 1.0) -> np.ndarray:
    """把一帧 BGR 图变成 bmodel 的输入张量（形状/layout/dtype 均按 bmodel 元信息）。

    pixel_scale: 把 0..255 像素映到模型输入域（YOLO /255 归一化模型取 1/255）。
    """
    if cv2 is None:  # pragma: no cover
        raise RuntimeError("缺少 cv2（节点请设置 PYTHONPATH 指向 sophon-opencv）")
    if frame_bgr is None or frame_bgr.size == 0:
        raise ValueError("空帧")
    (w, h), layout = _layout(input_shape)
    img = cv2.resize(frame_bgr, (w, h))            # 与主机一致：直接 resize（无 letterbox）
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # NHWC→NCHW 的转置拷贝先在 uint8 上做：要搬运的字节只有 float32 的 1/4，
    # 实测这一步从 ~10ms 降到 ~2.5ms（720p→640 单帧预处理 21ms → 9ms，见
    # docs/superpowers/notes/2026-10-09-node-inference-ceiling.md）。
    if layout == "nchw":
        img = np.ascontiguousarray(np.transpose(img, (2, 0, 1)))

    scale = float(scale) if scale else 1.0
    zp = float(zero_point or 0.0)
    pixel_scale = float(pixel_scale) if pixel_scale else 1.0
    f32 = np.float32

    if int(input_dtype) == BM_FLOAT32:
        # (pixel * pixel_scale - zp) * scale；全程 float32 就地运算，与旧式逐值相同，
        # 但少 2~3 次整块分配与二次搬运。
        out = np.multiply(img, f32(pixel_scale), dtype=np.float32)
        if zp != 0.0:
            out -= f32(zp)
        if scale != 1.0:
            out *= f32(scale)
    elif int(input_dtype) == BM_UINT8:
        if abs(scale - 1.0) < _EPS and abs(pixel_scale - 1.0) < _EPS:
            out = img
        else:
            out = np.round(np.multiply(img, f32(pixel_scale), dtype=np.float32) / f32(scale)) + f32(zp)
            out = np.clip(out, 0, 255)
        out = out.astype(np.uint8)
    elif int(input_dtype) == BM_INT8:
        out = np.round(np.multiply(img, f32(pixel_scale), dtype=np.float32) / f32(scale)) + f32(zp)
        out = np.clip(out, -128, 127).astype(np.int8)
    else:
        raise ValueError(f"未支持的 bmodel 输入 dtype: {input_dtype}")

    if layout == "nchw":
        out = np.expand_dims(out, axis=0)
    return np.ascontiguousarray(out)
