"""把算法/相机配置派生为下发给 worker 的 TaskSpec（worker 侧零硬编码）"""
import logging
from typing import Optional

from backend.detection_registry import registry
from backend.inference_engine import compute_conf_floor
from backend.remote.bmodel_registry import resolve_bmodel

logger = logging.getLogger(__name__)


def _classes_for_model(type_def: dict, model_key: str) -> list:
    out = set()
    for g in (type_def.get("rule") or {}).get("groups", []):
        for c in g.get("conditions", []):
            for side in ("left", "right"):
                s = c.get(side)
                if s and s.get("model_key") == model_key and s.get("classes"):
                    out.update(int(x) for x in s["classes"])
    return sorted(out)


def _build_type_entry(dtype: str, cfg: dict, type_def: dict, chip: str,
                      enabled: bool) -> Optional[dict]:
    """把单个算法派生成 TaskSpec 的一段；任一模型未转换返回 None（类型级原子性）。

    enabled=False 的类型只用于「监控页预览」，未转换不算问题，日志降到 debug。
    """
    models = []
    for m in type_def.get("models", []):
        key = m.get("model_key")
        bm = resolve_bmodel(key, chip)
        if not bm:
            log = logger.warning if enabled else logger.debug
            log(f"TaskSpec: model {key} for {dtype} not converted; type stays off remote")
            return None
        entry = {
            "model_key": key,
            "bmodel": bm["file"],
            "conf_floor": float(m["conf_floor"]) if m.get("conf_floor") is not None
            else compute_conf_floor([dtype], m.get("model_path")),
            "classes": _classes_for_model(type_def, key),
            # 像素→模型输入域的缩放（tpu-mlir bmodel 内部不含归一化算子，见 worker/preprocess.py）
            "pixel_scale": float(bm.get("pixel_scale", 1.0)),
        }
        if m.get("person_min_score") is not None:
            entry["person_min_score"] = float(m["person_min_score"])
        models.append(entry)
    if not models:
        return None
    entry = {
        "post_process": type_def.get("post_process", "yolo_box"),
        "models": models,
        "roi": cfg.get("roi"),
        "roi_invert": cfg.get("roi_invert", False),
    }
    gate = _build_gate_entry(type_def, chip)
    if gate:
        entry["gate"] = gate
    return entry


def _build_gate_entry(type_def: dict, chip: str) -> Optional[dict]:
    """可选的门控模型（如睡岗用检测模型的「人脸」类做人体证据）。

    门控缺失不影响主类型；worker 侧拿不到 gate 就退回纯置信度门控。
    """
    g = type_def.get("gate_model") or {}
    key = g.get("model_key")
    if not key:
        return None
    bm = resolve_bmodel(key, chip)
    if not bm:
        logger.debug(f"TaskSpec: gate model {key} not converted; gate disabled")
        return None
    return {
        "model_key": key,
        "bmodel": bm["file"],
        "classes": [int(c) for c in (g.get("classes") or [])],
        "conf_floor": float(g.get("conf_floor", 0.3)),
        "pixel_scale": float(bm.get("pixel_scale", 1.0)),
    }


def build_task_spec(camera_cfg: dict, chip: str = "bm1684x",
                    include_preview: bool = True,
                    capture_mode: str = "continuous",
                    capture_idle_close_s: float = 3.0) -> Optional[dict]:
    # 相机级关闭：不生成任何 TaskSpec，防止被任何调用方误下发
    if not camera_cfg.get("enabled", True):
        return None
    detection_types = camera_cfg.get("detection_types") or {}
    types = {}
    preview = {}
    for dtype, cfg in detection_types.items():
        td = registry.get(dtype)
        if td is None:
            continue
        enabled = bool(cfg.get("enabled", False))
        entry = _build_type_entry(dtype, cfg, td, chip, enabled)
        if entry is None:
            continue
        (types if enabled else preview)[dtype] = entry
    if not types:
        return None
    spec = {
        "camera_id": camera_cfg["camera_id"],
        "source": camera_cfg.get("source"),
        "source_type": camera_cfg.get("source_type", "auto"),
        "decode": {
            "fps": camera_cfg.get("fps"),
            "width": camera_cfg.get("width"),
            "height": camera_cfg.get("height"),
            # worker 采集模式：continuous 常连；ondemand 只在检测窗口内连（主码流省带宽）
            "mode": capture_mode,
            "idle_close_s": capture_idle_close_s,
        },
        "types": types,
    }
    # preview_types：可转换但未启用的类型，仅供监控页画框预览（主机告警路径不会请求它们）
    if include_preview and preview:
        spec["preview_types"] = preview
    return spec