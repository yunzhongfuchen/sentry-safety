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


def build_task_spec(camera_cfg: dict, chip: str = "bm1684x") -> Optional[dict]:
    # 相机级关闭：不生成任何 TaskSpec，防止被任何调用方误下发
    if not camera_cfg.get("enabled", True):
        return None
    detection_types = camera_cfg.get("detection_types") or {}
    types = {}
    for dtype, cfg in detection_types.items():
        if not cfg.get("enabled", False):
            continue
        td = registry.get(dtype)
        if td is None:
            continue
        models = []
        convertible = True
        for m in td.get("models", []):
            key = m.get("model_key")
            bm = resolve_bmodel(key, chip)
            if not bm:
                logger.warning(
                    f"TaskSpec: model {key} for {dtype} not converted; type stays off remote"
                )
                convertible = False
                break
            models.append({
                "model_key": key,
                "bmodel": bm["file"],
                "conf_floor": compute_conf_floor([dtype], m.get("model_path")),
                "classes": _classes_for_model(td, key),
                # 像素→模型输入域的缩放（tpu-mlir bmodel 内部不含归一化算子，见 worker/preprocess.py）
                "pixel_scale": float(bm.get("pixel_scale", 1.0)),
            })
        # 类型级原子性：该类型任一模型未转换则不派发，避免只跑一半模型造成漏检
        if not convertible or not models:
            continue
        types[dtype] = {
            "post_process": td.get("post_process", "yolo_box"),
            "models": models,
            "roi": cfg.get("roi"),
            "roi_invert": cfg.get("roi_invert", False),
        }
    if not types:
        return None
    return {
        "camera_id": camera_cfg["camera_id"],
        "source": camera_cfg.get("source"),
        "source_type": camera_cfg.get("source_type", "auto"),
        "decode": {
            "fps": camera_cfg.get("fps"),
            "width": camera_cfg.get("width"),
            "height": camera_cfg.get("height"),
        },
        "types": types,
    }
