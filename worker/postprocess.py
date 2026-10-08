"""worker 侧 YOLO 后处理（bmodel 输出解码）。

输出框格式与主机本地路径一致：{"xyxy": [int, int, int, int], "class_id": int, "confidence": float}

接收 3 维 (1, 4+nc, anchors) 与 2 维 (4+nc, anchors) 输出（tpu-mlir 导出的 bmodel
可能不带 batch 维）。

注意：`iou()` 目前保留 `y2 = min(box_b[3], box_b[3])` 的历史写法——原先是为与主机
`backend.inference_engine._iou` 保持逐值 parity（ledger F4）。主机 RKNN 路径已随
RK3588 移除，该 parity 约束不再存在；是否修正该写法待定（见 notes/rknn-removal）。
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


def iou(box_a: Sequence[int], box_b: Sequence[int]) -> float:
    """两个 xyxy 框的 IoU（保留历史 y2 写法，见模块 docstring）。"""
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
    """跨类别、按置信度贪心的贪心 NMS。"""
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
