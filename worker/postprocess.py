"""worker 侧 YOLO 后处理：与主机现状逐一对齐（Plan 2 D5）。

主机侧对应实现：`backend/inference_engine.SafetyDetector._postprocess_rknn`、
`_nms_boxes`、`_iou`。为保证 remote 与本地结果一致，这里是**逐行等价**的复刻
（含主机 `_iou` 中 `y2 = min(box_b[3], box_b[3])` 的写法——见 ledger 的 F4，
该 bug 待与主机一起修；在那之前必须保持 parity）。

输出框格式与主机完全一致：{"xyxy": [int, int, int, int], "class_id": int, "confidence": float}

与主机的唯一**有意**差异：本实现同时接受 3 维 (1, 4+nc, anchors) 与 2 维 (4+nc, anchors) 输出
（tpu-mlir 导出的 bmodel 可能不带 batch 维）；主机 `_postprocess_rknn` 只接受 3 维。
3 维路径与主机逐值一致（由 parity 单测保证）。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


def iou(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    """等价于主机 `backend.inference_engine._iou`（含其 y2 写法，见模块 docstring）。"""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_b[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def nms_boxes(boxes: List[dict], threshold: float = 0.45) -> List[dict]:
    """等价于主机 `_nms_boxes`（跨类别，按置信度贪心）。"""
    if not boxes:
        return boxes
    boxes = sorted(boxes, key=lambda x: x["confidence"], reverse=True)
    keep = []
    while boxes:
        best = boxes.pop(0)
        keep.append(best)
        boxes = [b for b in boxes if iou(best["xyxy"], b["xyxy"]) < threshold]
    return keep


def decode_yolo(outputs: Iterable[np.ndarray], orig_shape, conf_floor: float = 0.5,
                input_size: int = 640, nms_threshold: float = 0.45) -> List[dict]:
    """解码 YOLO 输出（与主机 `_postprocess_rknn` 等价）。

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
        boxes = nms_boxes(boxes, nms_threshold)
    return boxes


def group_raw_by_model(per_model_boxes: Dict[str, List[dict]]) -> Dict[str, List[dict]]:
    """整理为回传用的 raw_by_model（主机 result.rebuild_raw_by_path 按 model_key 取用）。"""
    return {str(k): list(v or []) for k, v in (per_model_boxes or {}).items()}
