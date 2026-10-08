"""bmodel 部署映射：model_key -> 芯片 -> {file, quant, input_size, pixel_scale}

与 models.json（模型语义，UI 维护）分离，避免被模型管理 UI 重写覆盖。

pixel_scale：把 0..255 像素映到 bmodel 输入域的系数。tpu-mlir 导出的 bmodel
不含归一化算子（输入即归一化后的 f32），所以 /255 归一化的 YOLO 模型要写
0.00392156862745098；默认 1.0 表示 bmodel 直接吃原始像素。给 worker 的 TaskSpec
会带上该字段（见 task_spec.py）。
"""
import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).parent.parent.parent / "config"
BMODELS_FILE = CONFIG_DIR / "bmodels.json"

_cache: Optional[dict] = None
_cache_path: Optional[Path] = None


def _load() -> dict:
    global _cache, _cache_path
    # Re-read when the target path changes (e.g. tests / config swaps) so the
    # cache never serves data from a different file.
    if _cache is not None and _cache_path == BMODELS_FILE:
        return _cache
    if not BMODELS_FILE.exists():
        _cache = {}
        _cache_path = BMODELS_FILE
        return _cache
    try:
        with open(BMODELS_FILE, "r", encoding="utf-8") as f:
            _cache = json.load(f)
    except Exception as e:
        logger.warning(f"bmodels.json load failed: {e}")
        _cache = {}
    _cache_path = BMODELS_FILE
    return _cache


def reload() -> None:
    global _cache, _cache_path
    _cache = None
    _cache_path = None


def resolve_bmodel(model_key: str, chip: str = "bm1684x") -> Optional[dict]:
    entry = (_load().get(model_key) or {}).get(chip)
    if not entry or not entry.get("file"):
        return None
    # 返回副本，避免调用方修改默认字段时污染 _load() 复用的缓存 dict
    out = dict(entry)
    out.setdefault("quant", "int8")
    out.setdefault("input_size", [640, 640])
    out.setdefault("pixel_scale", 1.0)
    return out
