"""把 N460H 加速卡回传的检测结果接入既有的告警链路。

原理
----
卡上 soc_stream_service 负责解码 + 推理 + 后处理，把每帧检测框 POST 到
``/api/corerain/detections``（见 receiver.py）。本桥接器按固定节奏：

1. 从 DetectionCache 取该路视频最新一批检测框（归一化坐标）；
2. 从 CameraManager 取该路最新一帧（仅用于 ROI / 采样 / 告警截图，不做推理）；
3. 把检测框按 ``{"xyxy": [...], "class_id": int, "confidence": float}``
   还原成 registry 的 raw 格式；
4. 复用 ``SafetyDetector.judge`` + ``MultiDetector._handle_standard_detection``，
   采样、去重、冷却、告警落库全部沿用既有逻辑。

因此除本文件与一处初始化调用外，项目的规则引擎、VLM 复核、告警链路均无改动。

启用方式（环境变量）::

    CORERAIN_STREAMS="camera_id=stream_id,camera_id2=stream_id2"
    CORERAIN_INTERVAL=0.5     # 注入节奏（秒），默认 0.5
"""

import logging
import os
import threading
import time
from typing import Dict, List, Optional

from backend.corerain.receiver import cache
from backend.detection_registry import registry
from backend.model_registry import model_registry

logger = logging.getLogger(__name__)


def _parse_stream_map(spec: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        cam, sid = part.split("=", 1)
        cam, sid = cam.strip(), sid.strip()
        if cam and sid:
            mapping[cam] = sid
    return mapping


class CorerainBridge:
    def __init__(self, camera_manager, multi_detector, safety_detector,
                 stream_map: Dict[str, str], interval: float = 0.5,
                 max_age: float = 2.0):
        self.camera_manager = camera_manager
        self.multi_detector = multi_detector
        self.safety_detector = safety_detector
        self.stream_map = stream_map
        self.interval = max(0.1, interval)
        self.max_age = max_age
        # 卡侧 OSD 模式：相机源直接使用 soc_stream_service 推出的带框视频流
        # （rtsp://.../infer），画面与框天然同帧，后端不再二次叠加
        self.osd_mode = os.environ.get("CORERAIN_OSD", "0").strip().lower() in ("1", "true", "yes", "on")
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.frames_injected = 0
        self.judge_calls = 0
        self.errors = 0
        # 观测计数：用于快速判断卡在哪一环
        self.cache_miss = 0
        self.frame_miss = 0
        self.no_schedule = 0
        self.raw_empty = 0
        self.boxes_filtered = 0
        self.last_boxes = 0
        self.last_labels: Dict[str, int] = {}
        self._ticks = 0
        self._warned: set = set()
        # 主画面叠加缓存：camera_id -> ((卡侧时间戳, 类型元组), 结果, (w,h))
        self._overlay_cache: Dict[str, tuple] = {}
        # 叠加诊断计数
        self.overlay_calls = 0
        self.overlay_none = 0
        self.overlay_empty = 0
        self.overlay_types: Dict[str, int] = {}

    # ---------- 生命周期 ----------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="corerain-bridge", daemon=True)
        self._thread.start()
        logger.info("corerain bridge started: %s interval=%.2fs", self.stream_map, self.interval)

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=3)

    def snapshot(self) -> dict:
        """供 /api/corerain/stats 展示的注入侧统计"""
        return {
            "streams": self.stream_map,
            "interval": self.interval,
            "frames_injected": self.frames_injected,
            "judge_calls": self.judge_calls,
            "last_boxes": self.last_boxes,
            "last_labels": self.last_labels,
            "cache_miss": self.cache_miss,
            "frame_miss": self.frame_miss,
            "no_schedule": self.no_schedule,
            "raw_empty": self.raw_empty,
            "boxes_filtered": self.boxes_filtered,
            "errors": self.errors,
            "overlay_calls": self.overlay_calls,
            "overlay_none": self.overlay_none,
            "overlay_empty": self.overlay_empty,
            "overlay_types": self.overlay_types,
        }

    # ---------- 主画面叠加 ----------
    def is_managed(self, camera_id: str) -> bool:
        """该相机的检测是否由加速卡负责（此时本地推理应当让位）"""
        return camera_id in self.stream_map

    def display_results(self, camera_id: str, dtypes: List[str]):
        """供监控页主画面画框使用。

        与告警链路解耦：直接取卡侧最新一批框，按**当前显示帧**的尺寸还原坐标，
        因此不存在时间轴漂移/缩放错位；只有卡侧来了新结果才重新计算（≤25 次/秒）。
        返回 ``(results, (width, height))``，结果结构与 ``safety_detector.judge`` 一致，
        可直接交给 ``MultiDetector._annotate_frame``。
        """
        stream_id = self.stream_map.get(camera_id)
        if not stream_id:
            return None
        self.overlay_calls += 1
        item = cache.peek(stream_id, max_age=1.5)
        if item is None:
            self.overlay_none += 1
            return None
        ts, boxes = item
        frame = self.camera_manager.get_latest_frame(camera_id)
        if frame is None:
            self.overlay_none += 1
            return None

        cache_key = (round(ts, 3), tuple(dtypes))
        cached = self._overlay_cache.get(camera_id)
        if cached is not None and cached[0] == cache_key:
            return cached[1], cached[2]

        height, width = frame.shape[:2]
        schedules = self.multi_detector._schedules.get(camera_id, {})
        results: Dict[str, dict] = {}
        for dtype in dtypes:
            schedule = schedules.get(dtype)
            if schedule is None:
                continue
            raw = self._build_raw(dtype, boxes, width, height)
            if not raw:
                continue
            try:
                roi_map = {dtype: (schedule.roi, schedule.roi_invert)} if schedule.roi else None
                result = self.safety_detector.judge([dtype], raw, frame, roi_map).get(dtype)
            except Exception as exc:  # 叠加失败不影响告警链路
                logger.debug("corerain overlay %s/%s failed: %s", camera_id, dtype, exc)
                continue
            if result and result.get("boxes"):
                results[dtype] = result

        size = (width, height)
        self._overlay_cache[camera_id] = (cache_key, results, size)
        if not results:
            self.overlay_empty += 1
        for key in results:
            self.overlay_types[key] = self.overlay_types.get(key, 0) + 1
        return results, size

    # ---------- 内部 ----------
    def _class_index(self, model: dict) -> Dict[str, int]:
        """模型类别名 -> 类别 id。类别名来自 model_registry（等价于 .pt 的 names），
        规则引擎里 rule 引用的 classes 就是这套 id"""
        class_names = model.get("class_names") or {}
        if not class_names:
            meta = model_registry.get(model.get("model_key") or "") or {}
            class_names = meta.get("class_names") or {}
        result: Dict[str, int] = {}
        for cid, name in (class_names or {}).items():
            try:
                result[str(name)] = int(cid)
            except (TypeError, ValueError):
                continue
        return result

    @staticmethod
    def _is_plausible_person_box(label: str, w: float, h: float,
                                 width: int, height: int) -> bool:
        """人物躯干类（vest/no_vest）的几何合理性过滤。

        9 类小模型在墙面、控制台、货架等静态场景上会产生扁平的误检框
        （实测 w≈70px、h≈45px，h/w≈0.6），而真正的人体躯干框基本是竖长的
        （h/w ≥ 1.2）。这里只拦"明显不可能是人"的框，不做精确判断，
        阈值可通过 CORERAIN_PERSON_BOX_MIN_AREA / _MIN_HW 调整。
        """
        if label not in ("vest", "no_vest"):
            return True
        if w <= 1 or h <= 1:
            return False
        try:
            min_area = float(os.environ.get("CORERAIN_PERSON_BOX_MIN_AREA", "0.0008"))
        except ValueError:
            min_area = 0.0008
        try:
            min_hw = float(os.environ.get("CORERAIN_PERSON_BOX_MIN_HW", "1.2"))
        except ValueError:
            min_hw = 1.2
        if (w * h) / float(max(width * height, 1)) < min_area:
            return False
        if h / w < min_hw:
            return False
        return True

    def _build_raw(self, dtype: str, boxes: List[dict], width: int, height: int) -> Dict[str, List[dict]]:
        """归一化检测框 -> registry raw 格式（按 dtype 的模型逐个灌入）"""
        type_def = registry.get(dtype) or {}
        raw: Dict[str, List[dict]] = {}
        for model in type_def.get("models") or []:
            index_by_name = self._class_index(model)
            if not index_by_name:
                continue
            items: List[dict] = []
            for box in boxes:
                label = str(box.get("label"))
                class_id = index_by_name.get(label)
                if class_id is None:
                    continue
                x = float(box.get("x", 0.0)) * width
                y = float(box.get("y", 0.0)) * height
                w = float(box.get("w", 0.0)) * width
                h = float(box.get("h", 0.0)) * height
                if w <= 1 or h <= 1:
                    continue
                if not self._is_plausible_person_box(label, w, h, width, height):
                    self.boxes_filtered += 1
                    continue
                items.append({
                    "xyxy": [x, y, x + w, y + h],
                    "class_id": class_id,
                    "confidence": float(box.get("score", 0.0)),
                })
            if items:
                raw[model.get("model_path")] = items
        return raw

    def _inject_camera(self, camera_id: str, stream_id: str) -> None:
        boxes = cache.get(stream_id, self.max_age)
        if boxes is None:
            self.cache_miss += 1
            return
        frame = self.camera_manager.get_latest_frame(camera_id)
        if frame is None:
            self.frame_miss += 1
            return

        height, width = frame.shape[:2]
        now = time.time()
        schedules = self.multi_detector._schedules.get(camera_id, {})
        if not schedules:
            self.no_schedule += 1
            if camera_id not in self._warned:
                self._warned.add(camera_id)
                logger.warning("corerain: 相机 %s 尚未注册检测类型，跳过后台注入（已注册: %s）",
                               camera_id, list(self.multi_detector._schedules.keys()))
            return

        # 记录卡侧最近一帧的类别分布，便于核对模型实际输出
        labels: Dict[str, int] = {}
        for box in boxes:
            key = str(box.get("label"))
            labels[key] = labels.get(key, 0) + 1
        self.last_boxes = len(boxes)
        self.last_labels = labels

        self.frames_injected += 1
        for dtype, schedule in list(schedules.items()):
            try:
                if self.multi_detector.is_in_cooldown(camera_id, dtype, now):
                    continue
                raw = self._build_raw(dtype, boxes, width, height)
                if raw:
                    roi_map = {dtype: (schedule.roi, schedule.roi_invert)} if schedule.roi else None
                    results = self.safety_detector.judge([dtype], raw, frame, roi_map)
                    self.judge_calls += 1
                    result = results.get(dtype) or {"detected": False}
                else:
                    self.raw_empty += 1
                    result = {"detected": False}
                self.multi_detector._handle_standard_detection(
                    camera_id, dtype, frame, result, schedule, now=now)
            except Exception as exc:  # 单类型异常不影响其它类型
                self.errors += 1
                logger.error("corerain inject %s/%s failed: %s", camera_id, dtype, exc)

    def _loop(self) -> None:
        while self._running:
            for camera_id, stream_id in self.stream_map.items():
                if not self._running:
                    break
                try:
                    self._inject_camera(camera_id, stream_id)
                except Exception as exc:
                    self.errors += 1
                    logger.error("corerain loop %s failed: %s", camera_id, exc)
            self._ticks += 1
            if self._ticks % 20 == 0:
                logger.info(
                    "corerain 采样统计: 注入=%d judge=%d 框数=%d 标签=%s "
                    "cache_miss=%d frame_miss=%d no_schedule=%d raw_empty=%d errors=%d",
                    self.frames_injected, self.judge_calls, self.last_boxes, self.last_labels,
                    self.cache_miss, self.frame_miss, self.no_schedule, self.raw_empty, self.errors)
            time.sleep(self.interval)


_started: Optional[CorerainBridge] = None


def maybe_start(camera_manager, multi_detector, safety_detector, log=None) -> Optional[CorerainBridge]:
    """按环境变量 CORERAIN_STREAMS 决定是否启动；未配置则完全不影响现有行为"""
    global _started
    spec = (os.getenv("CORERAIN_STREAMS") or "").strip()
    if not spec:
        return None
    stream_map = _parse_stream_map(spec)
    if not stream_map:
        if log:
            log("CORERAIN_STREAMS 配置为空或格式不正确，跳过加速卡接入", "warning")
        return None
    try:
        interval = float(os.getenv("CORERAIN_INTERVAL", "0.5"))
    except ValueError:
        interval = 0.5

    # 这些相机的检测由加速卡负责，关闭本地推理，避免重复推理/重复告警
    for camera_id in stream_map:
        dtypes = list((multi_detector._schedules.get(camera_id) or {}).keys())
        if dtypes:
            multi_detector.mark_externally_managed(camera_id, dtypes)

    _started = CorerainBridge(camera_manager, multi_detector, safety_detector,
                              stream_map, interval=interval)
    _started.start()
    try:
        from backend.corerain import receiver as _receiver
        _receiver.extra_stats_provider = _started.snapshot
    except Exception:  # 统计注册失败不影响主链路
        logger.debug("corerain: 注入侧统计注册失败", exc_info=True)
    if log:
        log(f"N460H 加速卡接入已启用: {stream_map}（本地推理已让位）")
    return _started


def stop() -> None:
    global _started
    if _started is not None:
        _started.stop()
        _started = None
