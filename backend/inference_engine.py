"""
多类型安全检测器
采用懒加载策略，CPU/GPU 模型全局单例（RK3588 RKNN/NPU 支持已移除）
检测类型由 backend/detection_registry 配置驱动
"""

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import numpy as np
import cv2

logger = logging.getLogger(__name__)

# 尝试导入 ultralytics（CPU fallback）
try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logger.warning("ultralytics not available, CPU YOLO fallback disabled")

from backend.detection_registry import registry


# 项目根目录（用于解析相对路径）
PROJECT_ROOT = Path(__file__).parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"


# 内部 person 模型文件名（person 不在检测类型注册表中）
_PERSON_MODEL_CPU = "yolov8n.pt"


def detect_best_device() -> str:
    """检测最优可用设备，优先级: GPU > CPU（RK3588 NPU 已移除）

    Returns:
        device 为 "gpu" | "cpu"
    """
    # 1. 检查 CUDA GPU（执行实际计算验证，捕获架构不兼容）
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.current_device()
            (torch.tensor([1.0]).cuda() * 2).cpu()
            logger.info("CUDA GPU detected and verified, using GPU mode")
            return "gpu"
    except ImportError:
        pass
    except Exception as e:
        logger.warning(f"CUDA detection failed: {e}")

    # 2. 回退 CPU
    logger.info("No GPU detected, using CPU mode")
    return "cpu"


def _device_fallback_order(preferred: str) -> List[str]:
    """根据首选设备返回尝试顺序，优先级：gpu > cpu（RK3588 NPU 已移除）"""
    return ["gpu", "cpu"] if preferred == "gpu" else ["cpu"]


def _resolve_model_path(dtype: str, model_path: str) -> Optional[str]:
    """解析模型路径：按 dtype + model_path 精确选择，优先环境变量，其次按注册表文件名在标准目录中查找

    model_path 存储当前环境实际的模型文件名（CPU/GPU 部署配 .pt），程序不做后缀推导，读什么用什么。
    """
    env_key = f"{dtype.upper()}_MODEL"
    env_path = os.getenv(env_key)
    if env_path and os.path.exists(env_path):
        return env_path

    type_def = registry.get(dtype)
    if type_def is not None:
        models = type_def.get("models") or []
        # 校验请求的 model_path 确实属于该 dtype
        if not any(m.get("model_path") == model_path for m in models):
            return None
        filename = model_path
        candidates = [
            str(WEIGHTS_DIR / filename),
            str(PROJECT_ROOT / filename),
            f"models/{filename}",
        ]
    elif dtype == "person":
        # 内部 person 模型不在注册表中，按传入的 model_path 构造候选路径
        candidates = [
            str(WEIGHTS_DIR / model_path),
            str(PROJECT_ROOT / model_path),
            f"models/{model_path}",
        ]
    else:
        return None

    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _process_yolo_pose(raw_output, type_def: dict, frame: np.ndarray) -> dict:
    """yolo_pose 后处理：姿态模型 + sleep_detect 分析"""
    result = {"detected": False, "boxes": [], "scores": [], "subjects": [], "count": 0}
    try:
        from safety_detection.sleep_detect import process_frame
        model = raw_output  # yolo_pose 时 raw_output 就是模型实例
        conf = (type_def.get("models") or [{}])[0].get("model_confidence", 0.1)
        subjects = process_frame(model, frame, conf=conf)
        for s in subjects:
            result["boxes"].append(s["box"])
            result["scores"].append(s.get("sleep_confidence", 0))
            result["subjects"].append({
                "box": s["box"],
                "score": s.get("score", 0),
                "sleep_confidence": s.get("sleep_confidence", 0),
                "posture": s.get("posture_label", ""),
                "keypoints": s.get("keypoints"),
                "sleeping": s.get("sleeping", False),
            })
            if s.get("sleeping"):
                result["detected"] = True
                result["count"] += 1
        result["max_confidence"] = max(result["scores"]) if result["scores"] else 0.0
    except Exception as e:
        logger.error(f"Pose post-process error: {e}")
    return result


def _filter_boxes_by_roi(boxes: list, roi: list, roi_invert: bool, w: int, h: int) -> list:
    """raw box 列表按 ROI 多边形过滤（内联多边形判定，避免与 detector_core 循环引用）"""
    if not boxes or not roi:
        return boxes
    # 兼容单个多边形 [[x, y], ...] 或 polygon 列表
    if len(roi) > 0 and len(roi[0]) > 0 and isinstance(roi[0][0], (int, float)):
        rois = [roi]
    else:
        rois = roi
    polygons = [
        np.array([(int(x * w), int(y * h)) for x, y in polygon], dtype=np.int32)
        for polygon in rois
    ]
    kept = []
    for box in boxes:
        xyxy = box.get("xyxy")
        if xyxy is None or len(xyxy) < 4:
            continue
        cx = (xyxy[0] + xyxy[2]) / 2
        cy = (xyxy[1] + xyxy[3]) / 2
        inside_any = any(
            cv2.pointPolygonTest(polygon, (cx, cy), False) >= 0
            for polygon in polygons
        )
        if inside_any if not roi_invert else not inside_any:
            kept.append(box)
    return kept

POST_PROCESSORS = {
    "yolo_relation": None,  # 占位：走 detect() 内的专用分支
    "yolo_pose": _process_yolo_pose,
}


DEFAULT_CONF_FLOOR = 0.25


def compute_conf_floor(detection_types, model_path: str) -> float:
    """该模型被引用的最低 conf：模型级与所有条件侧 conf 的最小值（与旧内联逻辑一致）

    查不到任何引用时不能返回 1.0（那等于要求置信度饱和），返回 DEFAULT_CONF_FLOOR。
    """
    floor = None
    for dt in detection_types:
        td = registry.get(dt)
        if td is None:
            continue
        path_by_key = {m.get("model_key"): m.get("model_path")
                       for m in td.get("models", [])}
        for m in td.get("models", []):
            if m.get("model_path") == model_path:
                floor = min(floor if floor is not None else 1.0,
                            float(m.get("model_confidence", 0.5)))
        for g in (td.get("rule") or {}).get("groups", []):
            for c in g.get("conditions", []):
                for sn in ("left", "right"):
                    s = c.get(sn)
                    if s and s.get("conf") is not None \
                            and path_by_key.get(s.get("model_key")) == model_path:
                        floor = min(floor if floor is not None else 1.0, float(s["conf"]))
    return DEFAULT_CONF_FLOOR if floor is None else floor


class SafetyDetector:
    """
    安全检测器：支持多类型检测，懒加载模型
    CPU/GPU 模型：全局单例共享
    """

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._cpu_models: Dict[str, Any] = {}          # model_key -> model instance (also holds GPU models)
        self._model_lock = threading.RLock()
        # 加载失败负缓存与告警去重：多相机高频检测时避免每轮重复解析路径/刷日志
        self._load_failed: Dict[Tuple[str, str], float] = {}
        self._load_retry_interval = 60.0
        self._warned_missing: set = set()
        logger.info(f"SafetyDetector initialized (device={device})")

    # ------------------------------------------------------------------
    # 模型加载
    # ------------------------------------------------------------------

    def ensure_models_loaded(self, detection_types: List[str], device: str = None) -> None:
        """懒加载指定类型所需的模型，共享 model_path 的类型只加载一次"""
        if device is None:
            device = self.device
        loaded_paths = set()
        with self._model_lock:
            for dtype in detection_types:
                type_def = registry.get(dtype)
                if type_def is None:
                    logger.warning(f"Unknown detection type: {dtype}")
                    continue
                for m in type_def.get("models", []):
                    mpath = m.get("model_path")
                    if not mpath or mpath in loaded_paths:
                        continue
                    loaded_paths.add(mpath)
                    self._load_model(mpath, device)

    def _load_model(self, model_path: str, device: str) -> None:
        """通用模型加载：gpu / cpu 分支。model_path 为模型文件名（缓存 key）。"""
        # 按 model_path（文件名）查找使用此模型的第一个类型，用于解析实际路径
        def _first_dtype_by_path(mpath: str):
            for dt in registry.all_types():
                td = registry.get(dt) or {}
                if any(m.get("model_path") == mpath for m in td.get("models", [])):
                    return dt
            return None

        if model_path in self._cpu_models:
            return

        fail_key = (device, model_path)
        now = time.monotonic()
        last_fail = self._load_failed.get(fail_key)
        if last_fail is not None and (now - last_fail) < self._load_retry_interval:
            return  # 负缓存命中：短时间内不重复探测路径/刷日志

        dtype = _first_dtype_by_path(model_path)
        if dtype is None:
            self._load_failed[fail_key] = now
            return
        path = _resolve_model_path(dtype, model_path)

        if device == "gpu":
            if path and ULTRALYTICS_AVAILABLE:
                model = YOLO(path)
                try:
                    model = model.to("cuda")
                    logger.info(f"{model_path} GPU model loaded from {path}")
                except Exception as e:
                    logger.warning(f"Failed to move {model_path} to GPU: {e}")
                self._cpu_models[model_path] = model
                self._load_failed.pop(fail_key, None)
                self._warned_missing.discard(model_path)
            else:
                reason = "" if ULTRALYTICS_AVAILABLE else " (ultralytics unavailable)"
                logger.warning(f"{model_path} GPU model not found{reason}")
                self._load_failed[fail_key] = now
        else:
            if path and ULTRALYTICS_AVAILABLE:
                self._cpu_models[model_path] = YOLO(path)
                logger.info(f"{model_path} CPU model loaded from {path}")
                self._load_failed.pop(fail_key, None)
                self._warned_missing.discard(model_path)
            else:
                reason = "" if ULTRALYTICS_AVAILABLE else " (ultralytics unavailable)"
                logger.warning(f"{model_path} model not found{reason}")
                self._load_failed[fail_key] = now

    def _load_person_model(self, device: str = None) -> None:
        """加载通用人员检测模型（yolov8n.pt），按 gpu>cpu 自动适应"""
        if device is None:
            device = self.device
        dtype = "person"
        if dtype in self._cpu_models:
            return

        order = _device_fallback_order(device)
        loaded = False

        for try_device in order:
            if loaded:
                break
            try:
                if try_device == "gpu":
                    path = _resolve_model_path(dtype, _PERSON_MODEL_CPU)
                    if path and ULTRALYTICS_AVAILABLE:
                        model = YOLO(path)
                        model = model.to("cuda")
                        self._cpu_models[dtype] = model
                        loaded = True
                        logger.info(f"Person GPU model loaded from {path}")
                    else:
                        logger.warning("Person GPU model not found")

                else:  # cpu
                    path = _resolve_model_path(dtype, _PERSON_MODEL_CPU)
                    if path and ULTRALYTICS_AVAILABLE:
                        model = YOLO(path)
                        self._cpu_models[dtype] = model
                        loaded = True
                        logger.info(f"Person CPU model loaded from {path}")
                    else:
                        logger.warning("Person CPU model not found")
            except Exception as e:
                logger.warning(f"Person model load failed on {try_device}: {e}")

        if not loaded:
            logger.error("Failed to load person model on any device")

    # ------------------------------------------------------------------
    # 推理
    # ------------------------------------------------------------------

    def _run_model(self, model_path: str, frame: np.ndarray,
                   conf: float, is_pose: bool, core_id: int = 0):
        """执行模型推理，返回原始检测结果（pose 返回模型实例）"""
        with self._model_lock:
            model = self._cpu_models.get(model_path)

        if model is None:
            if model_path not in self._warned_missing:
                self._warned_missing.add(model_path)
                logger.warning(f"Model {model_path} not loaded")
            return None if is_pose else []
        if is_pose:
            return model
        try:
            pred = model.predict(frame, conf=conf, verbose=False)
            boxes = []
            if pred and pred[0].boxes is not None:
                for b in pred[0].boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    boxes.append({"xyxy": [x1, y1, x2, y2],
                                  "class_id": int(b.cls[0]),
                                  "confidence": float(b.conf[0])})
            return boxes
        except Exception as e:
            logger.error(f"Model {model_path} inference error: {e}")
            return []

    def detect(self, frame: np.ndarray, detection_types: List[str],
               core_id: int = 0, camera_id: str = None,
               frame_seq: int = None, roi_map: dict = None) -> Dict[str, dict]:
        """对单帧执行多类型检测（注册表驱动）

        共享模型文件的算法只推理一次；camera_id+frame_seq 提供时按帧缓存 raw 结果。
        roi_map: {dtype: (roi, roi_invert)}，relation 算法在判定前按 ROI 过滤目标框。
        """
        cached = None
        if camera_id is not None and frame_seq is not None:
            cache = getattr(self, "_raw_cache", None)
            if cache is not None and cache["key"] == (camera_id, frame_seq):
                cached = dict(cache["value"])  # 帧未变 -> 以上轮 raw 为种子
        raw_by_path = self.infer_raw(frame, detection_types, core_id, seed=cached)
        new_infer = bool(set(raw_by_path) - set(cached or {}))

        # 本轮有新推理且提供了帧标识 -> 更新帧缓存
        if new_infer and camera_id is not None and frame_seq is not None:
            self._raw_cache = {"key": (camera_id, frame_seq), "value": dict(raw_by_path)}

        return self.judge(detection_types, raw_by_path, frame, roi_map)

    def infer_raw(self, frame: np.ndarray, detection_types: List[str],
                  core_id: int = 0, seed: Dict[str, list] = None) -> Dict[str, list]:
        """第一遍：逐模型推理（同帧去重），返回 {model_path: raw}"""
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
        """第二遍：逐算法判定"""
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
            # relation：ROI 预过滤所有目标框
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

    def _detect_persons(self, frame: np.ndarray, core_id: int = 0) -> List[dict]:
        """通用人员检测（yolov8n.pt），仅返回 person 类别"""
        import time

        with self._model_lock:
            model = self._cpu_models.get("person")

        if model is None:
            return []

        try:
            t0 = time.perf_counter()
            pred = model.predict(frame, classes=[0], verbose=False)
            boxes = []
            if pred and pred[0].boxes is not None:
                for b in pred[0].boxes:
                    x1, y1, x2, y2 = map(int, b.xyxy[0])
                    score = float(b.conf[0])
                    boxes.append({"xyxy": [x1, y1, x2, y2], "confidence": score})
            t1 = time.perf_counter()
            dev = "gpu" if self.device == "gpu" else "cpu"
            logger.info(f"[PERSON_DETECT] device={dev} predict_time={(t1-t0)*1000:.1f}ms boxes={len(boxes)}")
            return boxes
        except Exception as e:
            logger.error(f"Person detection error: {e}")
            return []

    # ------------------------------------------------------------------
    # 资源管理
    # ------------------------------------------------------------------

    def release(self) -> None:
        """释放所有模型资源"""
        with self._model_lock:
            self._cpu_models.clear()

    @property
    def loaded_models(self) -> List[str]:
        """返回已加载的模型列表（model_key，不含内部 person 模型）"""
        models = []
        with self._model_lock:
            models.extend([k for k in self._cpu_models.keys() if k != "person"])
        return list(dict.fromkeys(models))

    def get_model_status(self) -> List[Dict[str, Any]]:
        """返回模型状态详情（注册表驱动）"""
        status = []
        with self._model_lock:
            for dtype in registry.all_types():
                type_def = registry.get(dtype)
                if type_def is None:
                    continue
                model_paths = [m.get("model_path") for m in type_def.get("models", [])]
                is_loaded = any(mp in self._cpu_models for mp in model_paths if mp)
                if is_loaded:
                    loaded_path = next(mp for mp in model_paths if mp and mp in self._cpu_models)
                    model = self._cpu_models[loaded_path]
                    model_device = getattr(model, "device", None)
                    if model_device is not None:
                        device_type = str(model_device).split(":")[0]
                    else:
                        device_type = "cpu"
                    if device_type == "cuda":
                        entry = {"type": dtype, "backend": "gpu", "device": "cuda", "loaded": True}
                    else:
                        entry = {"type": dtype, "backend": "cpu", "device": "pytorch", "loaded": True}
                else:
                    entry = {"type": dtype, "backend": self.device,
                             "device": self.device, "loaded": False}
                status.append(entry)
        return status


# ----------------------------------------------------------------------
# 工具函数
# ----------------------------------------------------------------------
