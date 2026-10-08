"""worker 侧 YOLO 后处理（bmodel 输出解码）。

输出框格式与主机本地路径一致：{"xyxy": [int, int, int, int], "class_id": int, "confidence": float}

接收 3 维 (1, 4+nc, anchors) 与 2 维 (4+nc, anchors) 输出（tpu-mlir 导出的 bmodel
可能不带 batch 维）。

性能：解码与 NMS 全部用 numpy 向量化。旧实现对 8400 个 anchor 逐行 Python 循环，
单次约 86 ms（占单请求 ~117 ms 的大头，且受 GIL 限制，多线程无法加速）；向量化后
降到数 ms。详见 docs/superpowers/notes/2026-10-08-perf-tuning.md。

正确性：`iou()` 的 `y2` 历史写法 `min(box_b[3], box_b[3])`（恒等于 `box_b[3]`，会
高估 IoU、过度抑制）已修正为 `min(box_a[3], box_b[3])`。原先要求逐值 parity 的对象
（主机 `backend.inference_engine._iou`）已随 RK3588 一起移除，不再需要保留该写法。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


def iou(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    """两个 xyxy 框的 IoU。"""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _iou_vec(best: int, others: np.ndarray, coords: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """单个框与多个框的 IoU（向量化，语义同 iou()）。"""
    b = coords[best]
    x1 = np.maximum(b[0], coords[others, 0])
    y1 = np.maximum(b[1], coords[others, 1])
    x2 = np.minimum(b[2], coords[others, 2])
    y2 = np.minimum(b[3], coords[others, 3])
    inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    union = areas[best] + areas[others] - inter
    out = np.zeros_like(inter)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    return out


def nms_boxes(boxes: List[dict], threshold: float = 0.45) -> List[dict]:
    """跨类别、按置信度贪心的贪心 NMS（numpy 向量化，抑制顺序与旧实现一致）。"""
    if not boxes:
        return boxes
    coords = np.asarray([b["xyxy"] for b in boxes], dtype=np.float64)
    scores = np.asarray([b["confidence"] for b in boxes], dtype=np.float64)
    areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1])
    remaining = np.argsort(-scores, kind="stable")
    keep: List[int] = []
    while remaining.size:
        best = int(remaining[0])
        keep.append(best)
        rest = remaining[1:]
        if rest.size == 0:
            break
        remaining = rest[_iou_vec(best, rest, coords, areas) < threshold]
    return [boxes[i] for i in keep]


def decode_yolo(outputs: Iterable[np.ndarray], orig_shape, conf_floor: float = 0.5,
                input_size: int = 640, nms_threshold: float = 0.45) -> List[dict]:
    """解码 YOLO 输出（bmodel 输出 -> xyxy 框）。

    outputs[0] 形如 (1, 4+nc, anchors) 或 (4+nc, anchors)；坐标为输入尺寸下的像素。
    orig_shape = (h, w) 原始帧。
    """
    outputs = list(outputs)
    if not outputs or outputs[0] is None:
        return []
    preds = np.asarray(outputs[0])
    if preds.ndim == 3:
        preds = preds[0]
    elif preds.ndim != 2:
        return []
    preds = np.transpose(preds, (1, 0))  # (anchors, 4+nc)
    if preds.shape[0] == 0 or preds.shape[1] < 5:
        return []

    scores = preds[:, 4:]
    conf = scores.max(axis=1)
    mask = conf >= conf_floor
    if not mask.any():
        return []
    sel = np.nonzero(mask)[0]

    xy = preds[sel, :4]
    cx, cy, bw, bh = xy[:, 0], xy[:, 1], xy[:, 2], xy[:, 3]
    # 与旧实现同序的 float32 运算，保证 int() 截断结果逐值一致
    xyxy = np.stack([
        (cx - bw / 2) / input_size * orig_shape[1],
        (cy - bh / 2) / input_size * orig_shape[0],
        (cx + bw / 2) / input_size * orig_shape[1],
        (cy + bh / 2) / input_size * orig_shape[0],
    ], axis=1).astype(np.int64)

    class_ids = scores[sel].argmax(axis=1)
    boxes = [
        {"xyxy": [int(v) for v in box], "class_id": int(cid), "confidence": float(cf)}
        for box, cid, cf in zip(xyxy, class_ids, conf[sel])
    ]
    if len(boxes) > 1:
        boxes = nms_boxes(boxes, nms_threshold)
    return boxes


def group_raw_by_model(per_model_boxes: Dict[str, List[dict]]) -> Dict[str, List[dict]]:
    """整理为回传用的 raw_by_model（主机 result.rebuild_raw_by_path 按 model_key 取用）。"""
    return {str(k): list(v or []) for k, v in (per_model_boxes or {}).items()}
