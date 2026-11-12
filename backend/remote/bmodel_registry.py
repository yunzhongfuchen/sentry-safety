"""bmodel 部署映射：model_key -> 芯片 -> {file, quant, input_size, pixel_scale}

与 models.json（模型语义）分离成两个文件，是为了让「逻辑模型」和「芯片部署」各自
独立演进：.pt 的权重路径不会写到这里，这里的部署映射也不会写回 models.json。
模型管理页现在**显式**管理本文件（走 /models/{key}/bmodel/{chip} 专用端点），
而不是复用 /models 的写入路径，所以分离依然成立。

pixel_scale：把 0..255 像素映到 bmodel 输入域的系数。tpu-mlir 导出的 bmodel
不含归一化算子（输入即归一化后的 f32），所以 /255 归一化的 YOLO 模型要写
0.00392156862745098；默认 1.0 表示 bmodel 直接吃原始像素。给 worker 的 TaskSpec
会带上该字段（见 task_spec.py）。
"""
import copy
import json
import logging
import re
from pathlib import Path
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).parent.parent.parent / "config"
BMODELS_FILE = CONFIG_DIR / "bmodels.json"

# 目前只有 BM1684X 一种推理后端；写成常量方便以后加芯片
CHIP_BM1684X = "bm1684x"
KNOWN_CHIPS: Tuple[str, ...] = (CHIP_BM1684X,)
KNOWN_QUANTS: Tuple[str, ...] = ("f16", "int8", "bf16", "fp32")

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


# ---------- 读写（模型管理页的「BM1684X 部署」） ----------

def has_deployments() -> bool:
    """是否已有任何部署映射。Windows 本地模式无此文件 → False，页面与旧版一致。"""
    return bool(_load())


def _normalize_read(entry: dict) -> dict:
    """补齐缺省字段，与 resolve_bmodel 的默认值保持一致。

    手写的 bmodels.json 可能只给了 file，UI/模板就不必再到处判空。
    """
    out = dict(entry)
    out.setdefault("file", "")
    out.setdefault("quant", "int8")
    out.setdefault("input_size", [640, 640])
    out.setdefault("pixel_scale", 1.0)
    return out


def deployments_for(model_key: str) -> dict:
    """某逻辑模型的全部芯片部署（深拷贝 + 补默认值，供 UI 读取）"""
    chips = _load().get(model_key) or {}
    return copy.deepcopy({chip: _normalize_read(e) for chip, e in chips.items()})


def all_deployments() -> dict:
    return copy.deepcopy({key: {chip: _normalize_read(e) for chip, e in chips.items()}
                          for key, chips in _load().items()})


def validate_deployment(entry: dict) -> Optional[str]:
    """校验一条部署，合法返回 None，否则返回错误信息"""
    if not isinstance(entry, dict):
        return "部署必须是一个对象"
    fname = str(entry.get("file") or "").strip()
    if not fname:
        return "缺少 bmodel 文件名"
    if not fname.endswith(".bmodel"):
        return "bmodel 文件名必须以 .bmodel 结尾"
    if "/" in fname or "\\" in fname:
        return "bmodel 文件名不能带路径（worker 在自己的 models/ 目录里按文件名解析）"
    quant = str(entry.get("quant") or "").strip()
    if quant not in KNOWN_QUANTS:
        return f"quant 必须是 {'/'.join(KNOWN_QUANTS)} 之一"
    size = entry.get("input_size")
    if not (isinstance(size, (list, tuple)) and len(size) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size)):
        return "input_size 必须是两个正整数，如 [640, 640]"
    ps = entry.get("pixel_scale", 1.0)
    if isinstance(ps, bool) or not isinstance(ps, (int, float)) or not (ps > 0):
        return "pixel_scale 必须是正数"
    return None


def set_deployment(model_key: str, chip: str, entry: dict) -> dict:
    """新增/覆盖一条部署，落盘并失效缓存。返回规范化后的条目。"""
    if not model_key:
        raise ValueError("model_key 不能为空")
    if chip not in KNOWN_CHIPS:
        raise ValueError(f"不支持的芯片: {chip}（目前支持 {'/'.join(KNOWN_CHIPS)}）")
    err = validate_deployment(entry)
    if err:
        raise ValueError(err)
    normalized = {
        "file": str(entry["file"]).strip(),
        "quant": str(entry["quant"]).strip(),
        "input_size": [int(v) for v in entry["input_size"]],
        "pixel_scale": float(entry.get("pixel_scale", 1.0)),
    }
    data = copy.deepcopy(_load())
    data.setdefault(model_key, {})[chip] = normalized
    _write(data)
    return normalized


def delete_deployment(model_key: str, chip: str) -> bool:
    """删除一条部署；模型下已无任何芯片条目时连 model_key 一起清掉"""
    data = copy.deepcopy(_load())
    chips = data.get(model_key)
    if not chips or chip not in chips:
        return False
    chips.pop(chip)
    if not chips:
        data.pop(model_key)
    _write(data)
    return True


def drop_model(model_key: str) -> bool:
    """模型被删除时清掉它的全部部署，避免留下悬空映射"""
    data = copy.deepcopy(_load())
    if data.pop(model_key, None) is None:
        return False
    _write(data)
    return True


# json.dump(indent=2) 会把 input_size 这类两元数组拆成 4 行；压回单行，
# 与 bmodels.example.json 的写法一致，也让 UI 反复保存时文件保持稳定。
_SHORT_NUMBER_ARRAY = re.compile(r"\[\s+(\d+),\s+(\d+)\s+\]")


def dump_json(data: dict) -> str:
    text = json.dumps(data, ensure_ascii=False, indent=2)
    return _SHORT_NUMBER_ARRAY.sub(r"[\1, \2]", text) + "\n"


def _write(data: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(BMODELS_FILE, "w", encoding="utf-8") as f:
        f.write(dump_json(data))
    reload()
