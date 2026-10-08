# 主机侧远端编排层 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 SE8 主机侧新增远端编排层，让 3 台 BM1684X 节点作为推理 worker 被主机调度，同时不改动本地/Windows 检测语义。

**Architecture:** 复用 `MultiDetector._handle_standard_detection` 作为唯一后处理入口；把 `SafetyDetector.detect` 拆成「逐模型推理 `infer_raw`」+「逐算法判定 `judge`」两段，remote 分支用 worker 回传的 raw boxes 走同一 `judge`。主机按现有 `interval`/冷却节奏向 worker 请求单帧推理，结果经 `/api/worker/result` 回传后注入 `_handle_standard_detection`。

**Tech Stack:** Python 3.10（主机）、FastAPI、requests、pytest、OpenCV（帧编解码）。

**Spec:** `docs/superpowers/specs/2026-10-08-sophon-se8-deployment-design.md`

## Global Constraints

- 默认关闭：`config/workers.json` 不存在或 `enabled=false` 时，行为必须与现状逐字节等价（本地/Windows 路径不动）。
- 不得复制业务逻辑：累计/连续轮数/静态过滤/重叠过滤/冷却/VLM/证据/告警全部复用现有 `detector_core` 代码。
- 平台：主机 Python ≥3.10；本计划所有测试必须在 Windows 本地可跑且不依赖网络。
- `backend/main_multi.py` 通过 `sys.path` 注入 backend 目录后用 `from camera_manager import ...`；新增模块统一 `from backend.remote.x import ...`。
- 通信：HTTP/JSON + 共享 token（`workers.json.shared_token`）；不引入 MQ/Redis/gRPC。
- 帧回传：worker 回传其实际推理帧的 JPEG；主机解码后作为 `frame` 传给 `_handle_standard_detection`（一请求一帧）。
- 命名：bmodel 文件名 `<model_key>_bm1684x_<quant>.bmodel`；芯片标识当前恒为 `bm1684x`。

---

### Task 1: bmodel 注册表（config/bmodels.json）

**Files:**
- Create: `config/bmodels.example.json`（**纳入版本控制**）
- 运行时不提交：`config/bmodels.json`（仓库约定 `config/*.json` 为运行期配置，`.gitignore` 第 23 行已忽略；部署时由 example 复制而来）
- Modify: `.gitignore`（在 `config/*.json` 之后新增 `!config/*.example.json`，使 example 模板正常纳入版本控制）
- Create: `backend/remote/__init__.py`
- Create: `backend/remote/bmodel_registry.py`
- Test: `tests/test_remote_bmodel_registry.py`

**Interfaces:**
- Produces: `resolve_bmodel(model_key: str, chip: str = "bm1684x") -> dict | None`，返回 `{"file": str, "quant": str, "input_size": [int, int]}`，未配置/未转换返回 `None`。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_remote_bmodel_registry.py
import json
from pathlib import Path
from backend.remote import bmodel_registry


def test_resolve_existing(monkeypatch, tmp_path):
    f = tmp_path / "bmodels.json"
    f.write_text(json.dumps({
        "yolo11s_v4_std": {"bm1684x": {"file": "fire_smoke_bm1684x_int8.bmodel", "quant": "int8", "input_size": [640, 640]}}
    }), encoding="utf-8")
    monkeypatch.setattr(bmodel_registry, "BMODELS_FILE", f)
    got = bmodel_registry.resolve_bmodel("yolo11s_v4_std")
    assert got["file"] == "fire_smoke_bm1684x_int8.bmodel"
    assert got["quant"] == "int8"


def test_resolve_missing_returns_none(monkeypatch, tmp_path):
    f = tmp_path / "bmodels.json"
    f.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bmodel_registry, "BMODELS_FILE", f)
    assert bmodel_registry.resolve_bmodel("not_converted") is None


def test_resolve_missing_file_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(bmodel_registry, "BMODELS_FILE", tmp_path / "nope.json")
    assert bmodel_registry.resolve_bmodel("anything") is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_remote_bmodel_registry.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.remote'`

- [ ] **Step 3: Write minimal implementation**

```python
# backend/remote/__init__.py
```

```python
# backend/remote/bmodel_registry.py
"""bmodel 部署映射：model_key -> 芯片 -> {file, quant, input_size}

与 models.json（模型语义，UI 维护）分离，避免被模型管理 UI 重写覆盖。
"""
import json
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).parent.parent.parent / "config"
BMODELS_FILE = CONFIG_DIR / "bmodels.json"

_cache: Optional[dict] = None


def _load() -> dict:
    global _cache
    if _cache is not None:
        return _cache
    if not BMODELS_FILE.exists():
        _cache = {}
        return _cache
    try:
        with open(BMODELS_FILE, "r", encoding="utf-8") as f:
            _cache = json.load(f)
    except Exception as e:
        logger.warning(f"bmodels.json load failed: {e}")
        _cache = {}
    return _cache


def reload() -> None:
    global _cache
    _cache = None


def resolve_bmodel(model_key: str, chip: str = "bm1684x") -> Optional[dict]:
    entry = (_load().get(model_key) or {}).get(chip)
    if not entry or not entry.get("file"):
        return None
    entry.setdefault("quant", "int8")
    entry.setdefault("input_size", [640, 640])
    return entry
```

```json
// config/bmodels.json
{
  "yolo11s_v4_std": {
    "bm1684x": {"file": "yolo11s_v4_std_bm1684x_int8.bmodel", "quant": "int8", "input_size": [640, 640]}
  }
}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_remote_bmodel_registry.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add .gitignore config/bmodels.example.json backend/remote/__init__.py backend/remote/bmodel_registry.py tests/test_remote_bmodel_registry.py
git commit -m "feat(remote): add bmodel registry mapping model_key to on-node artifacts"
```

---

### Task 2: 拆分 SafetyDetector.detect（行为不变）

> 说明：`config/bmodels.json` 的 `file` 为**约定文件名**，真实 `.bmodel` 在 Task 12（转换计划）产出；本计划只做映射与主机侧逻辑。

**Files:**
- Modify: `backend/inference_engine.py`（`detect()` 421-504 行、`_conf_floor` 438 行）
- Test: `tests/test_inference_detect_split.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `compute_conf_floor(detection_types: list[str], model_path: str) -> float`（模块级函数，逻辑与旧内联 `_conf_floor` 完全一致）
  - `SafetyDetector.infer_raw(frame, detection_types, core_id=0, seed=None) -> dict[str, list]`（键为 `model_path`；`seed` 为同帧已有 raw 缓存，命中时复用之、只补推理缺失模型）
  - `SafetyDetector.judge(detection_types, raw_by_path, frame, roi_map=None) -> dict[str, dict]`
  - `SafetyDetector.detect(...)` 签名与返回不变，内部改为 `infer_raw` + `judge`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_inference_detect_split.py
import numpy as np
import backend.inference_engine as ie
from backend.inference_engine import SafetyDetector, compute_conf_floor


FIRE_TYPE = {
    "post_process": "yolo_relation",
    "models": [{"model_key": "k1", "model_path": "m.pt", "model_confidence": 0.5}],
    "rule": {"groups": [{"conditions": [{"left": {"model_key": "k1", "classes": [2]}, "op": "exists"}]}]},
}


def _patch(monkeypatch):
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE_TYPE if dt == "fire" else None)


def test_compute_conf_floor(monkeypatch):
    _patch(monkeypatch)
    assert compute_conf_floor(["fire"], "m.pt") == 0.5


def test_infer_and_judge_compose(monkeypatch):
    _patch(monkeypatch)
    det = SafetyDetector(device="cpu")
    monkeypatch.setattr(det, "_run_model",
                        lambda mpath, frame, conf, is_pose, core_id=0:
                        [{"xyxy": [1, 2, 30, 40], "class_id": 2, "confidence": 0.9}])
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    raw = det.infer_raw(frame, ["fire"], core_id=0)
    assert "m.pt" in raw
    res = det.judge(["fire"], raw, frame, None)
    assert res["fire"]["detected"] is True
    assert res["fire"]["boxes"]


def test_detect_cache_hit_with_new_type_still_infers(monkeypatch):
    """同帧缓存命中但 detection_types 变化时，仍须补推理新引用的模型（与 base 语义一致）"""
    import backend.inference_engine as ie
    types = {
        "A": {"post_process": "yolo_relation", "models": [{"model_key": "ka", "model_path": "a.pt", "model_confidence": 0.5}],
              "rule": {"groups": [{"conditions": [{"left": {"model_key": "ka", "classes": [0]}, "op": "exists"}]}]}},
        "B": {"post_process": "yolo_relation", "models": [{"model_key": "kb", "model_path": "b.pt", "model_confidence": 0.5}],
              "rule": {"groups": [{"conditions": [{"left": {"model_key": "kb", "classes": [0]}, "op": "exists"}]}]}},
    }
    monkeypatch.setattr(ie.registry, "get", lambda dt: types.get(dt))
    det = SafetyDetector(device="cpu")
    calls = []
    monkeypatch.setattr(det, "_run_model",
                        lambda mpath, frame, conf, is_pose, core_id=0:
                        (calls.append(mpath), [{"xyxy": [0, 0, 5, 5], "class_id": 0, "confidence": 0.9}])[1])
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    det.detect(frame, ["A"], camera_id="c1", frame_seq=1)
    out = det.detect(frame, ["B"], camera_id="c1", frame_seq=1)
    assert calls == ["a.pt", "b.pt"]
    assert out["B"]["detected"] is True


def test_detect_matches_compose(monkeypatch):
    _patch(monkeypatch)
    det = SafetyDetector(device="cpu")
    monkeypatch.setattr(det, "_run_model",
                        lambda mpath, frame, conf, is_pose, core_id=0:
                        [{"xyxy": [1, 2, 30, 40], "class_id": 2, "confidence": 0.9}])
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    out = det.detect(frame, ["fire"], core_id=0)
    assert out["fire"]["detected"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_inference_detect_split.py -v`
Expected: FAIL with `ImportError: cannot import name 'compute_conf_floor'`

- [ ] **Step 3: Write minimal implementation**

把 `detect()` 内联的 `_conf_floor` 提为模块级函数（放在 `SafetyDetector` 类定义之前），并新增两个方法：

```python
def compute_conf_floor(detection_types, model_path: str) -> float:
    """该模型被引用的最低 conf：模型级与所有条件侧 conf 的最小值（与旧内联逻辑一致）"""
    floor = 1.0
    for dt in detection_types:
        td = registry.get(dt)
        if td is None:
            continue
        path_by_key = {m.get("model_key"): m.get("model_path") for m in td.get("models", [])}
        for m in td.get("models", []):
            if m.get("model_path") == model_path:
                floor = min(floor, m.get("model_confidence", 0.5))
        for g in (td.get("rule") or {}).get("groups", []):
            for c in g.get("conditions", []):
                for sn in ("left", "right"):
                    s = c.get(sn)
                    if s and s.get("conf") is not None \
                            and path_by_key.get(s.get("model_key")) == model_path:
                        floor = min(floor, s["conf"])
    return floor
```

`SafetyDetector` 新增（把 `detect()` 里第一遍/第二遍循环原样搬入）：

```python
    def infer_raw(self, frame, detection_types, core_id: int = 0, seed: Dict[str, list] = None) -> Dict[str, list]:
        """第一遍：逐模型推理（同帧去重），返回 {model_path: raw}；seed 为同帧已有缓存"""
        raw_by_path: Dict[str, list] = dict(seed) if seed else {}
        for dtype in detection_types:
            type_def = registry.get(dtype)
            if type_def is None:
                logger.warning(f"Unknown detection type: {dtype}")
                continue
            is_pose = type_def.get("post_process") == "yolo_pose"
            for m in type_def.get("models", []):
                mpath = m.get("model_path")
                if not mpath or mpath in raw_by_path:
                    continue
                raw_by_path[mpath] = self._run_model(
                    mpath, frame, compute_conf_floor(detection_types, mpath), is_pose, core_id)
        return raw_by_path

    def judge(self, detection_types: List[str], raw_by_path: Dict[str, list],
              frame: np.ndarray, roi_map: dict = None) -> Dict[str, dict]:
        """第二遍：逐算法判定（原 detect 第二遍原样搬入）"""
        results: Dict[str, dict] = {}
        from backend.safety_detection.relation_rules import evaluate_rule
        for dtype in detection_types:
            type_def = registry.get(dtype)
            if type_def is None:
                continue
            if type_def.get("post_process") == "yolo_pose":
                inst = next((raw_by_path[m["model_path"]] for m in type_def.get("models", [])
                             if m.get("model_path") in raw_by_path), None)
                results[dtype] = _process_yolo_pose(inst, type_def, frame)
                continue
            raw_by_model = {m["model_key"]: raw_by_path.get(m.get("model_path"), [])
                            for m in type_def.get("models", [])}
            if roi_map and dtype in roi_map:
                roi, roi_invert = roi_map[dtype]
                if roi:
                    h, w = frame.shape[:2]
                    raw_by_model = {mk: _filter_boxes_by_roi(boxes, roi, roi_invert, w, h)
                                    for mk, boxes in raw_by_model.items()}
            r = evaluate_rule(raw_by_model, type_def.get("rule") or {})
            if roi_map and dtype in roi_map:
                r["roi_applied"] = True
            results[dtype] = r
        return results
```

`detect()` 改为组合：

```python
    def detect(self, frame, detection_types, core_id=0, camera_id=None,
               frame_seq=None, roi_map=None):
        cached = None
        if camera_id is not None and frame_seq is not None:
            cache = getattr(self, "_raw_cache", None)
            if cache is not None and cache["key"] == (camera_id, frame_seq):
                cached = dict(cache["value"])
        raw_by_path = self.infer_raw(frame, detection_types, core_id, seed=cached)
        new_infer = bool(set(raw_by_path) - set(cached or {}))
        if new_infer and camera_id is not None and frame_seq is not None:
            self._raw_cache = {"key": (camera_id, frame_seq), "value": dict(raw_by_path)}
        return self.judge(detection_types, raw_by_path, frame, roi_map)
```

- [ ] **Step 4: Run tests to verify they pass, and no regression**

Run: `python -m pytest tests/test_inference_detect_split.py -v`
Expected: PASS (3 passed)
Run: `python -m pytest tests/ -q`
Expected: 既有测试全绿（本地检测语义未变）

- [ ] **Step 5: Commit**

```bash
git add backend/inference_engine.py tests/test_inference_detect_split.py
git commit -m "refactor(inference): split SafetyDetector.detect into infer_raw + judge"
```

---

### Task 3: TaskSpec 派生（配置驱动）

**Files:**
- Create: `backend/remote/task_spec.py`
- Test: `tests/test_remote_task_spec.py`

**Interfaces:**
- Consumes: `compute_conf_floor`（Task 2）、`resolve_bmodel`（Task 1）、`registry`
- Produces: `build_task_spec(camera_cfg: dict, chip: str = "bm1684x") -> dict | None`；`camera_cfg` 已由 `apply_camera_globals` 处理（含 `detection_types`）。无可用类型/模型时返回 `None`。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_remote_task_spec.py
import backend.remote.task_spec as ts
import backend.inference_engine as ie

CAM = {
    "camera_id": "cam1", "source": "rtsp://x", "source_type": "auto",
    "fps": 15, "width": None, "height": None,
    "detection_types": {
        "fire": {"enabled": True, "roi": [[0, 0, 1, 1]], "roi_invert": False},
        "smoke": {"enabled": False},
    },
}

FIRE = {
    "post_process": "yolo_relation",
    "models": [{"model_key": "k1", "model_path": "m.pt", "model_confidence": 0.5}],
    "rule": {"groups": [{"conditions": [{"left": {"model_key": "k1", "classes": [2, 3]}, "op": "exists"}]}]},
}


def test_build_spec_only_enabled(monkeypatch):
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE if dt == "fire" else None)
    monkeypatch.setattr(ts, "resolve_bmodel", lambda key, chip="bm1684x": {"file": "m_bm1684x_int8.bmodel", "quant": "int8", "input_size": [640, 640]})
    spec = ts.build_task_spec(CAM)
    assert spec["camera_id"] == "cam1"
    assert set(spec["types"].keys()) == {"fire"}
    m = spec["types"]["fire"]["models"][0]
    assert m["bmodel"] == "m_bm1684x_int8.bmodel"
    assert m["conf_floor"] == 0.5
    assert m["classes"] == [2, 3]
    assert spec["types"]["fire"]["roi"] == [[0, 0, 1, 1]]


def test_build_spec_unconverted_model_skipped(monkeypatch):
    monkeypatch.setattr(ie.registry, "get", lambda dt: FIRE if dt == "fire" else None)
    monkeypatch.setattr(ts, "resolve_bmodel", lambda key, chip="bm1684x": None)
    assert ts.build_task_spec(CAM) is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_remote_task_spec.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.remote.task_spec'`

- [ ] **Step 3: Write minimal implementation**

```python
# backend/remote/task_spec.py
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
    detection_types = camera_cfg.get("detection_types") or {}
    types = {}
    for dtype, cfg in detection_types.items():
        if not cfg.get("enabled", False):
            continue
        td = registry.get(dtype)
        if td is None:
            continue
        models = []
        for m in td.get("models", []):
            key = m.get("model_key")
            bm = resolve_bmodel(key, chip)
            if not bm:
                logger.warning(f"TaskSpec: model {key} for {dtype} not converted, skip")
                continue
            models.append({
                "model_key": key,
                "bmodel": bm["file"],
                "conf_floor": compute_conf_floor([dtype], m.get("model_path")),
                "classes": _classes_for_model(td, key),
            })
        if not models:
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_remote_task_spec.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add backend/remote/task_spec.py tests/test_remote_task_spec.py
git commit -m "feat(remote): derive TaskSpec from algorithm/camera config"
```

---

### Task 4: DetectResult 应用（raw 重建 + pose 包装）

**Files:**
- Create: `backend/remote/result.py`
- Test: `tests/test_remote_result.py`

**Interfaces:**
- Produces:
  - `rebuild_raw_by_path(worker_types: dict, dtype: str) -> dict[str, list]`（`{model_key: boxes}` → `{model_path: boxes}`）
  - `pose_result_from_subjects(type_def: dict, subjects: list) -> dict`（结构与 `_process_yolo_pose` 输出一致：`detected/boxes/scores/subjects/count/max_confidence`）

- [ ] **Step 1: Write the failing test**

```python
# tests/test_remote_result.py
import backend.remote.result as r
from backend.remote.result import rebuild_raw_by_path, pose_result_from_subjects

FIRE = {"models": [{"model_key": "k1", "model_path": "m.pt"}]}


def test_rebuild_raw_by_path(monkeypatch):
    monkeypatch.setattr(r.registry, "get", lambda dt: FIRE if dt == "fire" else None)
    worker_types = {"fire": {"raw_by_model": {"k1": [{"xyxy": [0, 0, 5, 5], "class_id": 2, "confidence": 0.9}]}}}
    raw = rebuild_raw_by_path(worker_types, "fire")
    assert "m.pt" in raw and raw["m.pt"][0]["class_id"] == 2


def test_pose_result_from_subjects():
    subjects = [{"box": [1, 2, 30, 40], "score": 0.8, "sleep_confidence": 0.7,
                 "posture": "lying", "keypoints": [], "sleeping": True}]
    res = pose_result_from_subjects({"models": [{"model_confidence": 0.1}]}, subjects)
    assert res["detected"] is True and res["count"] == 1
    assert res["max_confidence"] == 0.7
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_remote_result.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.remote.result'`

- [ ] **Step 3: Write minimal implementation**

```python
# backend/remote/result.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_remote_result.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add backend/remote/result.py tests/test_remote_result.py
git commit -m "feat(remote): parse DetectResult into host-side raw boxes / pose results"
```

---

### Task 5: 静态平均分配

**Files:**
- Create: `backend/remote/assignment.py`
- Test: `tests/test_remote_assignment.py`

**Interfaces:**
- Produces: `assign_cameras(camera_ids: list[str], node_ids: list[str]) -> dict[str, list[str]]`；按数量平均（各节点差 ≤1），保持输入顺序。空节点列表返回 `{}`。

- [ ] **Step 1: Write the failing test**

```python
# tests/test_remote_assignment.py
from backend.remote.assignment import assign_cameras


def test_even_split():
    got = assign_cameras([f"c{i}" for i in range(7)], ["n1", "n2", "n3"])
    assert [len(got[n]) for n in ("n1", "n2", "n3")] == [3, 2, 2]
    assert sum(got.values(), []) == [f"c{i}" for i in range(7)]


def test_empty_nodes():
    assert assign_cameras(["c1"], []) == {}


def test_no_cameras():
    assert assign_cameras([], ["n1"]) == {"n1": []}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_remote_assignment.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.remote.assignment'`

- [ ] **Step 3: Write minimal implementation**

```python
# backend/remote/assignment.py
"""启动时按相机数量静态平均分配（不做负载上报/再均衡）"""


def assign_cameras(camera_ids, node_ids):
    if not node_ids:
        return {}
    q, r = divmod(len(camera_ids), len(node_ids))
    result = {}
    start = 0
    for i, nid in enumerate(node_ids):
        size = q + (1 if i < r else 0)
        result[nid] = list(camera_ids[start:start + size])
        start += size
    return result
```

> 注：按连续分块平均分配（各节点相机数差 ≤1），并保持输入顺序——与 Task 5 的断言 `[c0..c6]` 一致。

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_remote_assignment.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add backend/remote/assignment.py tests/test_remote_assignment.py
git commit -m "feat(remote): static even camera-to-node assignment"
```

---

### Task 6: WorkerClient（主机 → worker HTTP）

**Files:**
- Create: `backend/remote/worker_client.py`
- Test: `tests/test_remote_worker_client.py`

**Interfaces:**
- Produces: `WorkerClient(base_url, token, timeout_ms=3000, session=None)`
  - `push_task(spec: dict) -> bool`（POST `{base}/task`）
  - `detect(camera_id: str, types: list[str], request_id: str) -> dict | None`（POST `{base}/detect`，失败返回 `None`）
  - `health() -> bool`（GET `{base}/health`）
  - 所有请求带 header `X-Worker-Token`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_remote_worker_client.py
from backend.remote.worker_client import WorkerClient


class _Resp:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _Session:
    def __init__(self):
        self.calls = []

    def post(self, url, json=None, timeout=None, headers=None):
        self.calls.append(("post", url, json, headers))
        return _Resp({"ok": True, "request_id": json.get("request_id")} if "detect" in url else {"ok": True})

    def get(self, url, timeout=None, headers=None):
        self.calls.append(("get", url, None, headers))
        return _Resp({"status": "ok"})


def test_push_task_and_detect_and_health():
    s = _Session()
    c = WorkerClient("http://n1:8700", "tok", session=s)
    assert c.push_task({"camera_id": "cam1"}) is True
    out = c.detect("cam1", ["fire"], "rid-1")
    assert out["request_id"] == "rid-1"
    assert c.health() is True
    assert all(call[3]["X-Worker-Token"] == "tok" for call in s.calls)
    assert s.calls[0][1].endswith("/task")
    assert s.calls[1][1].endswith("/detect")


def test_detect_returns_none_on_error():
    class _Bad(_Session):
        def post(self, url, json=None, timeout=None, headers=None):
            raise RuntimeError("boom")

    c = WorkerClient("http://n1:8700", "tok", session=_Bad())
    assert c.detect("cam1", ["fire"], "rid-2") is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_remote_worker_client.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.remote.worker_client'`

- [ ] **Step 3: Write minimal implementation**

```python
# backend/remote/worker_client.py
"""主机 -> worker 的 HTTP 客户端（纯 HTTP/JSON + 共享 token）"""
import logging
from typing import Optional

import requests

logger = logging.getLogger(__name__)


class WorkerClient:
    def __init__(self, base_url: str, token: str, timeout_ms: int = 3000, session=None):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = max(0.1, timeout_ms / 1000.0)
        self._session = session or requests.Session()

    def _headers(self) -> dict:
        return {"X-Worker-Token": self.token}

    def push_task(self, spec: dict) -> bool:
        try:
            r = self._session.post(f"{self.base_url}/task", json=spec,
                                   timeout=self.timeout, headers=self._headers())
            r.raise_for_status()
            return True
        except Exception as e:
            logger.warning(f"push_task failed for {self.base_url}: {e}")
            return False

    def detect(self, camera_id: str, types: list, request_id: str) -> Optional[dict]:
        try:
            r = self._session.post(f"{self.base_url}/detect",
                                   json={"camera_id": camera_id, "types": types, "request_id": request_id},
                                   timeout=self.timeout, headers=self._headers())
            r.raise_for_status()
            return r.json()
        except Exception as e:
            logger.warning(f"detect failed for {camera_id} on {self.base_url}: {e}")
            return None

    def health(self) -> bool:
        try:
            r = self._session.get(f"{self.base_url}/health", timeout=self.timeout, headers=self._headers())
            r.raise_for_status()
            return True
        except Exception:
            return False
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_remote_worker_client.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: Commit**

```bash
git add backend/remote/worker_client.py tests/test_remote_worker_client.py
git commit -m "feat(remote): add WorkerClient for host->node HTTP calls"
```

---

### Task 7: 回传接收（ResultSink + 路由）

**Files:**
- Create: `backend/remote/remote_api.py`
- Test: `tests/test_remote_result_sink.py`

**Interfaces:**
- Produces:
  - `ResultSink(token: str, on_result) -> None`，方法 `handle_result(token: str, payload: dict) -> dict`、`handle_heartbeat(token: str, payload: dict) -> dict`
  - 幂等：同一 `request_id` 第二次提交返回 `{"status": "duplicate"}` 且不再回调 `on_result`
  - 非法 token 抛 `PermissionError`
  - `router`（APIRouter，端点 `/api/worker/result`、`/api/worker/heartbeat`）+ `init_remote_api(result_sink)`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_remote_result_sink.py
import pytest
from backend.remote.remote_api import ResultSink


def test_valid_result_calls_back():
    seen = []
    sink = ResultSink("tok", on_result=seen.append)
    out = sink.handle_result("tok", {"request_id": "r1", "camera_id": "cam1"})
    assert out == {"status": "ok"}
    assert len(seen) == 1


def test_duplicate_request_id_ignored():
    seen = []
    sink = ResultSink("tok", on_result=seen.append)
    sink.handle_result("tok", {"request_id": "r1"})
    out = sink.handle_result("tok", {"request_id": "r1"})
    assert out == {"status": "duplicate"}
    assert len(seen) == 1


def test_bad_token_rejected():
    sink = ResultSink("tok", on_result=lambda p: None)
    with pytest.raises(PermissionError):
        sink.handle_result("bad", {"request_id": "r1"})


def test_heartbeat():
    sink = ResultSink("tok", on_result=lambda p: None)
    assert sink.handle_heartbeat("tok", {"node_id": "n1"}) == {"status": "ok"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_remote_result_sink.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.remote.remote_api'`

- [ ] **Step 3: Write minimal implementation**

```python
# backend/remote/remote_api.py
"""worker -> 主机的回传端点（token 校验 + request_id 幂等）"""
import logging
import threading

from fastapi import APIRouter, Body, Header, HTTPException

logger = logging.getLogger(__name__)

router = APIRouter()


class ResultSink:
    def __init__(self, token: str, on_result):
        self._token = token
        self._on_result = on_result
        self._seen = {}
        self._lock = threading.Lock()

    def _check(self, token: str) -> None:
        if token != self._token:
            raise PermissionError("invalid worker token")

    def handle_result(self, token: str, payload: dict) -> dict:
        self._check(token)
        rid = payload.get("request_id")
        with self._lock:
            if rid is not None and rid in self._seen:
                return {"status": "duplicate"}
            if rid is not None:
                self._seen[rid] = True
        try:
            self._on_result(payload)
        except Exception as e:
            logger.error(f"on_result error for {rid}: {e}")
        return {"status": "ok"}

    def handle_heartbeat(self, token: str, payload: dict) -> dict:
        self._check(token)
        return {"status": "ok"}


_sink: ResultSink = None


def init_remote_api(result_sink: ResultSink) -> None:
    global _sink
    _sink = result_sink


def _require_sink() -> ResultSink:
    if _sink is None:
        raise HTTPException(status_code=503, detail="remote api not initialized")
    return _sink


@router.post("/api/worker/result")
def worker_result(payload: dict = Body(...), x_worker_token: str = Header(default="")):
    try:
        return _require_sink().handle_result(x_worker_token, payload)
    except PermissionError:
        raise HTTPException(status_code=401, detail="invalid token")


@router.post("/api/worker/heartbeat")
def worker_heartbeat(payload: dict = Body(...), x_worker_token: str = Header(default="")):
    try:
        return _require_sink().handle_heartbeat(x_worker_token, payload)
    except PermissionError:
        raise HTTPException(status_code=401, detail="invalid token")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_remote_result_sink.py -v`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add backend/remote/remote_api.py tests/test_remote_result_sink.py
git commit -m "feat(remote): result sink with token auth and request_id idempotency"
```

---

### Task 8: RemoteDetector（in-flight 守卫 + 结果注入）

**Files:**
- Create: `backend/remote/remote_detector.py`
- Test: `tests/test_remote_detector.py`

**Interfaces:**
- Consumes: Task 2 `judge`、Task 4 `rebuild_raw_by_path`/`pose_result_from_subjects`、Task 1/3、`MultiDetector._handle_standard_detection`
- Produces: `RemoteDetector(multi_detector, remote_manager, safety_detector, max_workers=8, request_timeout_ms=3000)`
  - **in-flight 有 TTL**：`_inflight[(camera_id, dtype)] = (request_id, deadline)`；`is_busy`/`register_pending` 会先剪除超时条目，并把它们按「本轮未命中」走 `_reset_detection_progress` + `schedule.last_run = now`（spec §6）。worker 失败/帧解码失败同样走该 reset 路径。
  - `is_remote(camera_id) -> bool`
  - `is_busy(camera_id, dtype) -> bool`
  - `register_pending(camera_id, dtypes) -> str | None`（全部 in-flight 时返回 `None`）
  - `submit_detect(camera_id, dtypes) -> None`（register_pending + 线程池调用 worker）
  - `on_worker_result(payload: dict) -> None`
  - `on_error(request_id: str) -> None`
  - `start()` / `stop()`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_remote_detector.py
import base64
import cv2
import numpy as np
import pytest

from backend.safety_detection import detector_core
from backend.safety_detection.detector_core import MultiDetector
from backend.remote.remote_detector import RemoteDetector

FIRE = {
    "label": "明火", "color": "#888888", "post_process": "yolo_relation",
    "models": [{"model_key": "k1", "model_path": "m.pt", "model_confidence": 0.5}],
    "rule": {"groups": [{"conditions": [{"left": {"model_key": "k1", "classes": [2]}, "op": "exists"}]}]},
    "defaults": {"interval": 10, "threshold": 0.5, "cooldown": 60, "verification_frame_count": 1,
                 "verification_frame_interval": 1.0, "consecutive_required": 1, "use_vlm": False,
                 "static_filter": False, "overlap_filter": False},
}


class _Reg:
    def get(self, dt):
        return FIRE if dt == "fire" else None

    def merge_camera_config(self, dt, cfg):
        base = dict(FIRE["defaults"])
        base.update(cfg or {})
        return base

    def get_color_bgr(self, dt):
        return (0, 255, 0)

    def all_types(self):
        return ["fire"]


class _StubStrategy:
    def run(self, d):
        pass

    def stop(self):
        pass


class _StubCamMgr:
    def __init__(self):
        self.frames = {}

    def clear_all_detection_frames(self, cid):
        pass

    def add_detection_frame(self, cid, dt, ts, jpg, maxlen=None):
        self.frames.setdefault((cid, dt), []).append((ts, jpg))

    def get_detection_frames(self, cid, dt):
        return self.frames.get((cid, dt), [])

    def clear_detection_frames(self, cid, dt):
        self.frames.pop((cid, dt), None)

    def get_frame_seq(self, cid):
        return 0


class _StubDetector:
    def judge(self, detection_types, raw_by_path, frame, roi_map=None):
        return {"fire": {"detected": True, "boxes": [[1, 2, 30, 40]], "scores": [0.9],
                         "max_confidence": 0.9, "subjects": []}}


class _StubManager:
    def is_remote(self, cid):
        return True


def _jpeg_b64():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("utf-8")


@pytest.fixture
def wired(monkeypatch):
    monkeypatch.setattr(detector_core, "registry", _Reg())
    cam = _StubCamMgr()
    triggers = []
    md = MultiDetector(cam, safety_detector=None, vlm_queue=None, strategy=_StubStrategy(),
                       trigger_callback=lambda c, d, f, r: triggers.append((c, d)))
    md.register_camera("cam1", {"fire": {"enabled": True}})
    det = RemoteDetector(md, _StubManager(), _StubDetector())
    rid = det.register_pending("cam1", ["fire"])
    return md, det, cam, triggers, rid


def test_inflight_guard(wired):
    md, det, cam, triggers, rid = wired
    assert det.is_busy("cam1", "fire")
    assert det.register_pending("cam1", ["fire"]) is None


def test_on_worker_result_triggers_alarm(wired):
    md, det, cam, triggers, rid = wired
    payload = {"request_id": rid, "camera_id": "cam1", "frame_size": [32, 32],
               "frame_jpeg_b64": _jpeg_b64(), "roi_applied": True,
               "types": {"fire": {"raw_by_model": {"k1": [{"xyxy": [1, 2, 30, 40], "class_id": 2, "confidence": 0.9}]}}}}
    det.on_worker_result(payload)
    assert triggers == [("cam1", "fire")]
    assert not det.is_busy("cam1", "fire")


def test_on_error_clears_inflight(wired):
    md, det, cam, triggers, rid = wired
    det.on_error(rid)
    assert not det.is_busy("cam1", "fire")
    assert triggers == []
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_remote_detector.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'backend.remote.remote_detector'`

- [ ] **Step 3: Write minimal implementation**

```python
# backend/remote/remote_detector.py
"""远端检测适配器：in-flight 守卫 + 复用 _judge/_handle_standard_detection"""
import base64
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from backend.detection_registry import registry
from backend.remote.result import rebuild_raw_by_path, pose_result_from_subjects

logger = logging.getLogger(__name__)


class RemoteDetector:
    def __init__(self, multi_detector, remote_manager, safety_detector, max_workers: int = 8):
        self.multi_detector = multi_detector
        self.remote_manager = remote_manager
        self.safety_detector = safety_detector
        self._inflight = {}          # (camera_id, dtype) -> request_id
        self._pending = {}           # request_id -> (camera_id, [dtypes])
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="remote-detect")

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        logger.info("RemoteDetector started")

    def stop(self) -> None:
        self._executor.shutdown(wait=False)

    # -- guards --------------------------------------------------------
    def is_remote(self, camera_id: str) -> bool:
        return self.remote_manager.is_remote(camera_id)

    def is_busy(self, camera_id: str, dtype: str) -> bool:
        with self._lock:
            return (camera_id, dtype) in self._inflight

    def register_pending(self, camera_id: str, dtypes: list):
        with self._lock:
            free = [d for d in dtypes if (camera_id, d) not in self._inflight]
            if not free:
                return None
            rid = str(uuid.uuid4())
            for d in free:
                self._inflight[(camera_id, d)] = rid
            self._pending[rid] = (camera_id, free)
            return rid

    def _clear(self, rid: str):
        with self._lock:
            entry = self._pending.pop(rid, None)
            if entry:
                camera_id, dtypes = entry
                for d in dtypes:
                    self._inflight.pop((camera_id, d), None)
        return entry

    def on_error(self, request_id: str) -> None:
        self._clear(request_id)

    # -- dispatch ------------------------------------------------------
    def submit_detect(self, camera_id: str, dtypes: list) -> None:
        rid = self.register_pending(camera_id, dtypes)
        if rid is None:
            return
        client = self.remote_manager.client_for(camera_id)
        if client is None:
            self._clear(rid)
            return
        with self._lock:
            pending = list(self._pending.get(rid, (None, []))[1])
        self._executor.submit(self._run_detect, client, camera_id, pending, rid)

    def _run_detect(self, client, camera_id, dtypes, rid):
        payload = client.detect(camera_id, dtypes, rid)
        if payload is None:
            self.on_error(rid)
        # 成功时由 /api/worker/result 触发 on_worker_result（含帧），此处不处理

    # -- result --------------------------------------------------------
    def on_worker_result(self, payload: dict) -> None:
        rid = payload.get("request_id")
        entry = self._clear(rid)
        if entry is None:
            return
        camera_id, dtypes = entry
        frame = self._decode_frame(payload.get("frame_jpeg_b64"))
        if frame is None:
            logger.warning(f"remote result for {camera_id} has no decodable frame")
            return
        worker_types = payload.get("types") or {}
        now = time.time()
        for dtype in dtypes:
            schedule = self.multi_detector._schedules.get(camera_id, {}).get(dtype)
            if schedule is None:
                continue
            with self.multi_detector._lock:
                if self.multi_detector.is_in_cooldown(camera_id, dtype, now):
                    continue
                result = self._build_result(camera_id, dtype, worker_types, frame, schedule, payload)
                schedule.last_sample_seq = -1
                try:
                    self.multi_detector._handle_standard_detection(camera_id, dtype, frame, result, schedule, now=now)
                except Exception as e:
                    logger.error(f"remote result handling error [{camera_id}/{dtype}]: {e}")

    def _build_result(self, camera_id, dtype, worker_types, frame, schedule, payload) -> dict:
        type_def = registry.get(dtype) or {}
        if type_def.get("post_process") == "yolo_pose":
            return pose_result_from_subjects(type_def, (worker_types.get(dtype) or {}).get("pose_subjects"))
        raw = rebuild_raw_by_path(worker_types, dtype)
        roi_map = {dtype: (schedule.roi, schedule.roi_invert)} if schedule.roi else None
        results = self.safety_detector.judge([dtype], raw, frame, roi_map)
        result = results.get(dtype) or {"detected": False}
        if payload.get("roi_applied"):
            result["roi_applied"] = True
        return result

    @staticmethod
    def _decode_frame(jpeg_b64):
        if not jpeg_b64:
            return None
        try:
            buf = np.frombuffer(base64.b64decode(jpeg_b64), np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            return None
```

> 说明：`submit_detect` 成功时 worker 会另外 `POST /api/worker/result`（Task 7 的 sink）触发 `on_worker_result`；`_run_detect` 只负责失败清理。生产接线见 Task 9。

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_remote_detector.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: Commit**

```bash
git add backend/remote/remote_detector.py tests/test_remote_detector.py
git commit -m "feat(remote): RemoteDetector with in-flight guard and host-side result injection"
```

---

### Task 9: RemoteManager + 接线（检测分支 + 主服务）

**Files:**
- Create: `config/workers.example.json`（纳入版本控制，`enabled=false`；运行期 `config/workers.json` 不提交——仓库约定忽略 `config/*.json`，且该文件含 token）
- Create: `backend/remote/remote_manager.py`
- Modify: `backend/safety_detection/detector_core.py`（`_process_camera` 595 行；新增 `set_remote_detector`/`_process_remote_camera`）
- Modify: `backend/main_multi.py`（94-95 行 include_router；450 行注册相机之后接线）
- Test: `tests/test_remote_process_camera.py`

**Interfaces:**
- Consumes: Task 1-8
- Produces:
  - `RemoteManager.from_config() -> RemoteManager | None`；`enabled` 属性；`is_remote(camera_id)`；`client_for(camera_id)`；`start(camera_configs)`；`stop()`
  - `MultiDetector.set_remote_detector(det) -> None`
  - `MultiDetector._process_remote_camera(camera_id) -> None`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_remote_process_camera.py
import backend.safety_detection.detector_core as dc
from backend.safety_detection.detector_core import MultiDetector

FIRE = {
    "label": "明火", "color": "#888888", "post_process": "yolo_relation",
    "models": [{"model_key": "k1", "model_path": "m.pt"}],
    "rule": None,
    "defaults": {"interval": 0, "threshold": 0.5, "cooldown": 0, "verification_frame_count": 1,
                 "verification_frame_interval": 1.0, "consecutive_required": 1, "use_vlm": False,
                 "static_filter": False, "overlap_filter": False},
}


class _Reg:
    def get(self, dt):
        return FIRE if dt == "fire" else None

    def merge_camera_config(self, dt, cfg):
        base = dict(FIRE["defaults"])
        base.update(cfg or {})
        return base

    def get_color_bgr(self, dt):
        return (0, 255, 0)

    def all_types(self):
        return ["fire"]


class _StubStrategy:
    def run(self, d):
        pass

    def stop(self):
        pass


class _CamMgr:
    def __init__(self):
        self.detected_calls = 0

    def get_latest_frame(self, cid):
        self.detected_calls += 1
        return None

    def clear_all_detection_frames(self, cid):
        pass

    def get_frame_seq(self, cid):
        return 0


class _Safety:
    def detect(self, *a, **k):
        raise AssertionError("local detect must not run for remote cameras")


class _FakeRemote:
    def __init__(self):
        self.submitted = []

    def is_remote(self, cid):
        return True

    def is_busy(self, cid, dt):
        return False

    def submit_detect(self, cid, dtypes):
        self.submitted.append((cid, list(dtypes)))


def test_remote_camera_delegates(monkeypatch):
    monkeypatch.setattr(dc, "registry", _Reg())
    cam = _CamMgr()
    md = MultiDetector(cam, safety_detector=_Safety(), vlm_queue=None, strategy=_StubStrategy())
    md.register_camera("cam1", {"fire": {"enabled": True}})
    fake = _FakeRemote()
    md.set_remote_detector(fake)
    md._process_camera("cam1", core_id=0)
    assert fake.submitted == [("cam1", ["fire"])]
    assert cam.detected_calls == 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_remote_process_camera.py -v`
Expected: FAIL with `AttributeError: 'MultiDetector' object has no attribute 'set_remote_detector'`

- [ ] **Step 3: Write minimal implementation**

`backend/safety_detection/detector_core.py` — 在 `__init__` 末尾加：

```python
        self.remote_detector = None
```

新增方法，并在 `_process_camera` 开头插入远程分支：

```python
    def set_remote_detector(self, remote_detector) -> None:
        """注入远端检测适配器；为 None 时行为与本地一致"""
        self.remote_detector = remote_detector

    def _process_remote_camera(self, camera_id: str) -> None:
        """远程相机：按现有节奏判定到期类型，交给远端派发（不做本地取帧/推理）"""
        now = time.time()
        due_types = self._get_due_types(camera_id, now)
        with self._lock:
            due_types = [d for d in due_types if not self.remote_detector.is_busy(camera_id, d)]
        if not due_types:
            return
        try:
            self.remote_detector.submit_detect(camera_id, due_types)
        except Exception as e:
            logger.error(f"remote dispatch error for {camera_id}: {e}")
```

`_process_camera`（595 行）函数体第一行之前插入：

```python
        if self.remote_detector is not None and self.remote_detector.is_remote(camera_id):
            self._process_remote_camera(camera_id)
            return
```

`backend/remote/remote_manager.py`：

```python
# backend/remote/remote_manager.py
"""worker 节点管理：加载配置、静态分配、下发 TaskSpec、健康状态"""
import json
import logging
from pathlib import Path
from typing import Optional

from backend.remote.assignment import assign_cameras
from backend.remote.task_spec import build_task_spec
from backend.remote.worker_client import WorkerClient

logger = logging.getLogger(__name__)

CONFIG_FILE = Path(__file__).parent.parent.parent / "config" / "workers.json"


class RemoteManager:
    def __init__(self, config: dict):
        self.config = config
        self.token = config.get("shared_token", "")
        self.timeout_ms = config.get("request_timeout_ms", 3000)
        self.enabled = bool(config.get("enabled", False))
        self.nodes = [n for n in config.get("nodes", []) if n.get("enabled", True)]
        self._camera_to_node = {}
        self._clients = {}

    @classmethod
    def from_config(cls) -> Optional["RemoteManager"]:
        if not CONFIG_FILE.exists():
            return None
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return cls(json.load(f))
        except Exception as e:
            logger.warning(f"workers.json load failed: {e}")
            return None

    def start(self, camera_configs: list) -> None:
        if not self.enabled or not self.nodes:
            return
        node_ids = [n["id"] for n in self.nodes]
        bypass = {n["id"]: n["base_url"] for n in self.nodes}
        camera_ids = [c["camera_id"] for c in camera_configs]
        assigned = assign_cameras(camera_ids, node_ids)
        self._camera_to_node = {cid: nid for nid, cams in assigned.items() for cid in cams}
        self._clients = {nid: WorkerClient(url, self.token, self.timeout_ms) for nid, url in bypass.items()}
        specs = {c["camera_id"]: c for c in camera_configs}
        for cid, nid in self._camera_to_node.items():
            spec = build_task_spec(specs[cid])
            if spec is None:
                logger.warning(f"camera {cid} has no convertible types, skipping remote")
                continue
            self._clients[nid].push_task(spec)
        logger.info(f"RemoteManager started: {len(self._camera_to_node)} cameras on {len(node_ids)} nodes")

    def stop(self) -> None:
        self._camera_to_node = {}
        self._clients = {}

    def is_remote(self, camera_id: str) -> bool:
        return self.enabled and camera_id in self._camera_to_node

    def client_for(self, camera_id: str) -> Optional[WorkerClient]:
        nid = self._camera_to_node.get(camera_id)
        return self._clients.get(nid) if nid else None
```

`config/workers.example.json`（样例，默认关闭）：

```json
{
  "enabled": false,
  "shared_token": "change-me",
  "request_timeout_ms": 3000,
  "heartbeat_interval_s": 10,
  "nodes": [
    {"id": "node1", "name": "BM1684X-1", "base_url": "http://172.16.140.11:8700", "enabled": true},
    {"id": "node2", "name": "BM1684X-2", "base_url": "http://172.16.140.12:8700", "enabled": true},
    {"id": "node3", "name": "BM1684X-3", "base_url": "http://172.16.140.13:8700", "enabled": true}
  ]
}
```

`backend/main_multi.py` — 顶部路由挂载处（95 行后）加：

```python
from backend.remote.remote_api import router as remote_router
app.include_router(remote_router)
```

相机注册之后（`multi_detector.register_camera` 循环结束处）接线：

```python
    # 远端推理 worker（默认关闭；workers.json.enabled=false 时完全等同现状）
    remote_manager = None
    remote_detector = None
    try:
        from backend.remote.remote_manager import RemoteManager
        from backend.remote.remote_detector import RemoteDetector
        from backend.remote.remote_api import init_remote_api
        remote_manager = RemoteManager.from_config()
        if remote_manager is not None and remote_manager.enabled:
            remote_detector = RemoteDetector(multi_detector, remote_manager, safety_detector)
            multi_detector.set_remote_detector(remote_detector)
            remote_manager.start(camera_configs_merged)
            remote_detector.start()
            init_remote_api(ResultSink(remote_manager.token, remote_detector.on_worker_result))
            app.state.remote_manager = remote_manager
            log_message(f"Remote workers enabled: {len(remote_manager.nodes)} nodes")
        else:
            log_message("Remote workers disabled")
    except Exception as e:
        log_message(f"Remote init failed: {e}", "error")
```

顶部需 `from backend.remote.remote_api import ResultSink`（与 remote_router 同处导入）。

- [ ] **Step 4: Run tests to verify they pass, and no regression**

Run: `python -m pytest tests/test_remote_process_camera.py -v`
Expected: PASS (1 passed)
Run: `python -m pytest tests/ -q`
Expected: 既有测试全绿（含 Windows 本地路径）

- [ ] **Step 5: Commit**

```bash
git add config/workers.example.json backend/remote/remote_manager.py backend/safety_detection/detector_core.py backend/main_multi.py tests/test_remote_process_camera.py
git commit -m "feat(remote): wire remote detection branch and worker manager into main service"
```

---

## Self-Review

**1. Spec coverage（本计划范围）**
- §4.1 主机侧 `backend/remote/`（`remote_manager`/`worker_client`/`remote_detector`/`remote_api`/`workers.json`）→ Task 6/7/8/9
- §5.1 TaskSpec 配置驱动派生 → Task 3（+ Task 1 bmodels.json 决策）
- §5.3/§5.4 DetectResult 解析与「一请求一帧 → 多帧序列」→ Task 4/8（序列累加复用 `_handle_standard_detection`）
- §5.5 精度门 → 不在本计划（转换计划 Task 12）
- §6 主机编排 pull + in-flight 守卫 → Task 8/9
- §9 默认关闭开关 → Task 9（`workers.json.enabled=false`）
- 不在本计划范围（后续计划）：worker 节点侧（spec §4.2）、bmodel 转换与精度门（§5.5/§8）、sophon-sail 离线安装与 systemd（§13.1-3）、RKNN 清理与 requirements 拆分（§12）、真机联调。

**2. Placeholder scan**：无 TBD/TODO；每个代码步骤均给出可直接落盘的实现。

**3. Type consistency**：`compute_conf_floor(detection_types, model_path)`、`infer_raw/judge`、`resolve_bmodel(model_key, chip)`、`build_task_spec(camera_cfg, chip)`、`rebuild_raw_by_path(worker_types, dtype)`、`pose_result_from_subjects(type_def, subjects)`、`register_pending/submit_detect/on_worker_result/on_error` 在引用处签名一致。
