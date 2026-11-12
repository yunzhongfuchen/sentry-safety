"""TaskSpec 校验与落盘（worker 只认主机下发的配置，零硬编码）。"""
from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_POST_PROCESSES = ("yolo_box", "yolo_relation", "yolo_pose")


class TaskSpecError(ValueError):
    """TaskSpec 非法"""


def _require(cond, msg):
    if not cond:
        raise TaskSpecError(msg)


def validate(spec) -> dict:
    """校验并返回规范化的 spec。非法则抛 TaskSpecError。"""
    _require(isinstance(spec, dict), "spec 必须是对象")
    cam = spec.get("camera_id")
    _require(isinstance(cam, str) and cam.strip(), "camera_id 必须是非空字符串")
    types = spec.get("types")
    _validate_type_section(types, "types")
    preview = spec.get("preview_types")
    if preview is not None:
        _validate_type_section(preview, "preview_types")
    decode = spec.get("decode")
    if decode is not None:
        _require(isinstance(decode, dict), "decode 必须是对象")
    return spec


def _validate_type_section(section, label: str) -> None:
    """校验 types / preview_types 段（结构一致，仅标签不同）。"""
    _require(isinstance(section, dict) and section, f"{label} 必须是非空对象")
    for dtype, tdef in section.items():
        _require(isinstance(dtype, str) and dtype.strip(), f"类型名非法: {dtype!r}")
        _require(isinstance(tdef, dict), f"{dtype}: 类型定义必须是对象")
        models = tdef.get("models")
        _require(isinstance(models, list) and models, f"{dtype}: models 必须是非空数组")
        for m in models:
            _require(isinstance(m, dict), f"{dtype}: model 项必须是对象")
            _require(isinstance(m.get("model_key"), str) and m["model_key"], f"{dtype}: model_key 非法")
            _require(isinstance(m.get("bmodel"), str) and m["bmodel"], f"{dtype}: bmodel 非法")
            conf = m.get("conf_floor", 0.5)
            _require(isinstance(conf, (int, float)) and 0 <= conf <= 1, f"{dtype}: conf_floor 越界")
            classes = m.get("classes", [])
            _require(isinstance(classes, list), f"{dtype}: classes 必须是数组")
            ps = m.get("pixel_scale", 1.0)
            _require(isinstance(ps, (int, float)) and ps > 0, f"{dtype}: pixel_scale 非法")
        pp = tdef.get("post_process", "yolo_box")
        _require(pp in _POST_PROCESSES, f"{dtype}: post_process 非法: {pp!r}")


def enabled_types(spec: dict) -> List[str]:
    return list((spec.get("types") or {}).keys())


def dispatchable_types(spec: dict) -> List[str]:
    """worker 能推理的全部类型 = types ∪ preview_types（preview 仅供监控页画框）。"""
    return list((spec.get("preview_types") or {})) + list((spec.get("types") or {}))


class TaskStore:
    """每相机一个 json，落盘到 dir；重启后自动恢复。"""

    def __init__(self, directory: str):
        self.dir = str(directory)
        self._lock = threading.Lock()
        self._cache: Dict[str, dict] = {}

    def _path(self, camera_id: str) -> str:
        # 只留字母数字与 -_（不含 "."，避免出现 ".." 之类的路径片段）
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in camera_id)
        return os.path.join(self.dir, f"{safe}.json")

    def upsert(self, spec: dict) -> dict:
        spec = validate(spec)
        cam = spec["camera_id"]
        with self._lock:
            os.makedirs(self.dir, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp-", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(spec, f, ensure_ascii=False, indent=2)
                os.replace(tmp, self._path(cam))
            except Exception:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
            self._cache[cam] = spec
        logger.info("TaskSpec 已保存: %s types=%s", cam, enabled_types(spec))
        return spec

    def load_all(self) -> Dict[str, dict]:
        with self._lock:
            out: Dict[str, dict] = {}
            if not os.path.isdir(self.dir):
                self._cache = {}
                return out
            for name in sorted(os.listdir(self.dir)):
                if not name.endswith(".json") or name.startswith(".tmp-"):
                    continue
                path = os.path.join(self.dir, name)
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        spec = validate(json.load(f))
                except Exception as e:
                    logger.warning("TaskSpec 加载失败，跳过 %s: %s", path, e)
                    continue
                out[spec["camera_id"]] = spec
            self._cache = out
            return dict(out)

    def get(self, camera_id: str) -> Optional[dict]:
        return self._cache.get(camera_id)

    def remove(self, camera_id: str) -> bool:
        with self._lock:
            existed = self._cache.pop(camera_id, None) is not None
            path = self._path(camera_id)
            if os.path.exists(path):
                os.unlink(path)
                existed = True
        return existed

    def all(self) -> Dict[str, dict]:
        return dict(self._cache)
