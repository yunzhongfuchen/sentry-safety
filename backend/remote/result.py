"""worker 回传结果的解析与主机侧重建"""
from backend.detection_registry import registry


def rebuild_raw_by_path(worker_types: dict, dtype: str) -> dict:
    td = registry.get(dtype) or {}
    key_to_path = {m.get("model_key"): m.get("model_path") for m in td.get("models", [])}
    raw = {}
    for key, boxes in ((worker_types.get(dtype) or {}).get("raw_by_model") or {}).items():
        p = key_to_path.get(key)
        if p:
            raw[p] = boxes
    return raw


def pose_result_from_subjects(type_def: dict, subjects: list) -> dict:
    """把 worker 侧姿态解码结果包装成与 _process_yolo_pose 一致的 result"""
    result = {"detected": False, "boxes": [], "scores": [], "subjects": [], "count": 0}
    for s in subjects or []:
        result["boxes"].append(s["box"])
        result["scores"].append(s.get("sleep_confidence", 0))
        result["subjects"].append({
            "box": s["box"], "score": s.get("score", 0),
            "sleep_confidence": s.get("sleep_confidence", 0),
            "posture": s.get("posture", ""), "keypoints": s.get("keypoints"),
            "sleeping": s.get("sleeping", False),
        })
        if s.get("sleeping"):
            result["detected"] = True
            result["count"] += 1
    result["max_confidence"] = max(result["scores"]) if result["scores"] else 0.0
    return result
