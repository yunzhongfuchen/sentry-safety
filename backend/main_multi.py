"""
Sentry 多摄像头版本主程序
支持多路视频流并行处理；主服务可编排 BM1684X 远端推理 worker
"""

import asyncio
import base64
import concurrent.futures
import os
import sys
import json
import logging
import threading
import time
from typing import Dict, List, Optional, Tuple
from collections import deque
from pathlib import Path

# 把项目根目录和 backend 目录都加入 sys.path，确保：
# 1. 直接运行 python backend/main_multi.py 时，子模块中的 `from backend import xxx` 能解析。
# 2. 以模块方式 python -m backend.main_multi 运行时，`from camera_manager` 等能解析。
_project_root = Path(__file__).resolve().parent.parent
_backend_dir = _project_root / "backend"
for _path in (_project_root, _backend_dir):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse, Response, RedirectResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import uvicorn

from loop_guard import LoopGuard, heartbeat_loop, install_faulthandler

# 统一日志：项目模块 INFO、第三方 WARNING，控制台 + 按天轮转文件（logs/backend.log）
# 级别/保留天数可用环境变量 LOG_LEVEL / LIB_LOG_LEVEL / LOG_RETENTION_DAYS 覆盖
from log_setup import setup_logging

setup_logging()

logger = logging.getLogger(__name__)

# 导入模块
try:
    from camera_manager import CameraManager, CameraConfig, set_remote_health_provider
    from inference_engine import SafetyDetector, detect_best_device
    from safety_detection.detector_core import MultiDetector, SerialStrategy, select_detection_strategy
    from vlm_queue import VLMQueue
    from vlm_inspector import VLMInspector
    from understander import VideoUnderstander
    import performance_storage as storage
    import config as app_config
    from backend.detection_registry import registry
    from video_stream import get_stream_server
    from safety_detection.api import router as safety_router
    from alarm_state import create_record, apply_vlm_review, confirm_alarm, confirm_false_positive
    from backend.frame_utils import draw_timestamp_on_frame
    from backend.integrations import init_integration_manager, integrations_router
    from backend.integrations.manager import IntegrationManager
except ImportError as e:
    logger.error(f"Import error: {e}")
    raise

# 创建 FastAPI 应用
app = FastAPI(title="Sentry Multi-Camera Safety Detection API")

# ── API 访问日志中间件 ──
# 记录每个 API 请求的方法/路径/状态码/耗时；视频流与静态资源跳过防刷屏。
# 慢请求（>2s）升级为 WARNING，方便从日志里直接捞性能问题。
_access_logger = logging.getLogger("backend.api.access")
_ACCESS_SKIP_PREFIXES = (
    "/video", "/stream", "/mjpeg", "/monitor_frame", "/static",
    "/snapshot", "/hls", "/flv", "/ws",
)


@app.middleware("http")
async def _access_log_middleware(request: Request, call_next):
    path = request.url.path
    if path.startswith(_ACCESS_SKIP_PREFIXES):
        return await call_next(request)
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        elapsed_ms = (time.perf_counter() - start) * 1000
        _access_logger.error(
            "%s %s -> 500 (%.0f ms) client=%s",
            request.method, path, elapsed_ms,
            request.client.host if request.client else "-",
            exc_info=True,
        )
        raise
    elapsed_ms = (time.perf_counter() - start) * 1000
    level = logging.WARNING if elapsed_ms > 2000 else logging.INFO
    _access_logger.log(
        level, "%s %s -> %d (%.0f ms) client=%s",
        request.method, path, response.status_code, elapsed_ms,
        request.client.host if request.client else "-",
    )
    return response

# 挂载前端静态文件
frontend_path = Path(__file__).parent.parent / "frontend" / "safety_detection"
if frontend_path.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_path)), name="static")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载安全检测业务路由与外部系统对接集成接口
app.include_router(safety_router)
app.include_router(integrations_router)
from backend.remote.remote_api import router as remote_router, ResultSink
app.include_router(remote_router)

# N460H（鲲云）加速卡检测结果接收端（SoC 侧 POST 到 /api/corerain/detections）
from backend.corerain.receiver import router as corerain_router
app.include_router(corerain_router)

# ── 全局组件 ──
camera_manager: Optional[CameraManager] = None
safety_detector: Optional[SafetyDetector] = None
multi_detector: Optional[MultiDetector] = None
vlm_queue: Optional[VLMQueue] = None
vlm_inspector: Optional[VLMInspector] = None
stream_server = get_stream_server()
_global_settings: dict = {}
gpu_scheduler = None
_save_executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
# 外部系统集成推送管理器（init_components 中根据配置构建）
push_manager: Optional[IntegrationManager] = None
# 远端推理 worker 组件（init_components 中按 workers.json.enabled 构建）
remote_manager = None
remote_detector = None

# 事件循环守护（防止“半死”：循环挂掉但进程被非 daemon 线程吊住）
_loop_guard: Optional[LoopGuard] = None

# 卡流自愈监控：相机累计无新帧时调用平台播放接口重新触发上游起播
stream_recover_monitor = None

# 状态管理
_status_lock = threading.Lock()
_system_status = {
    "started_at": None,
    "camera_count": 0,
    "active_cameras": 0,
    "total_detections": 0,
    "logs": deque(maxlen=100),
}

# 显示帧缓存 (用于视频流)
_display_frames: Dict[str, np.ndarray] = {}
_display_lock = threading.Lock()

# 记录管理
_records_lock = threading.Lock()
detection_records: List[dict] = []
_records_dirty = threading.Event()
# 单次 API 返回的最大记录帧数
_MAX_RECORD_FRAMES_PER_REQUEST = 20
# 小模型告警 VLM 复核待更新记录映射 (camera_id, dtype) -> deque(record_id, ...)
_pending_reviews: Dict[Tuple[str, str], "deque[str]"] = {}
_pending_reviews_lock = threading.Lock()

def log_message(msg: str, level: str = "info"):
    """记录日志"""
    timestamp = time.strftime("%H:%M:%S")
    full_msg = f"[{timestamp}] {msg}"
    
    with _status_lock:
        _system_status["logs"].append({
            "time": timestamp,
            "level": level,
            "message": msg
        })
    
    if level == "error":
        logger.error(msg)
    elif level == "warning":
        logger.warning(msg)
    else:
        logger.info(msg)


def encode_frame_to_bytes(frame: np.ndarray, quality: int = 70) -> bytes:
    """将帧编码为 JPEG 字节"""
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buffer.tobytes()


def _save_detection_frames_async(
    record_id: str,
    detection_frames: List[Tuple[float, bytes]],
):
    """后台保存检测帧序列。"""
    try:
        for i, (ts, jpg_bytes) in enumerate(detection_frames):
            storage.save_image(record_id, "frame", jpg_bytes, i)
        log_message(f"Saved {len(detection_frames)} detection frames for {record_id}")
    except Exception as e:
        logger.error(f"Failed to save detection frames for {record_id}: {e}")


def on_trigger(camera_id: str, dtype: str, frame: Optional[np.ndarray], result: dict):
    """检测触发回调（创建告警记录）"""
    global detection_records

    with _status_lock:
        _system_status["total_detections"] += 1

    log_message(f"Camera {camera_id}: {dtype} detected, level={result.get('level', 'small_model_alarm')}")

    trigger_ts = time.time()
    record_id = f"{camera_id}_{dtype}_{int(trigger_ts * 1000)}"
    snapshot_bytes = None

    # 保存快照（只画触发类型的框）
    if frame is not None:
        trigger_results = {dtype: result}
        annotated = MultiDetector._annotate_frame(frame, trigger_results, camera_id, [])
        if _global_settings.get("save_image_timestamp", True):
            annotated = draw_timestamp_on_frame(annotated.copy(), trigger_ts)
        snapshot_bytes = encode_frame_to_bytes(annotated, quality=_global_settings.get("snapshot_quality", 70))
        storage.save_image(record_id, "snapshot", snapshot_bytes)

    record = create_record(camera_id, dtype, result, record_id=record_id)
    record["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(trigger_ts))

    # 如果该类型启用了 VLM 复核，记录待更新映射，供 VLM 回调更新 level
    if result.get("pending_vlm_review"):
        with _pending_reviews_lock:
            _pending_reviews.setdefault((camera_id, dtype), deque()).append(record_id)

    with _records_lock:
        detection_records.insert(0, record)
        max_records = _global_settings.get("max_records", 100)
        if len(detection_records) > max_records:
            ratio = _global_settings.get("emergency_cleanup_ratio", 0.2)
            remove_count = max(1, int(len(detection_records) * ratio))
            to_remove = detection_records[-remove_count:]
            for old in to_remove:
                storage.delete_record_images(old["id"])
            detection_records = detection_records[:-remove_count]
    mark_records_dirty()

    # 保存检测帧序列
    detection_frames = result.get("detection_frames", [])
    try:
        record["frame_count"] = len(detection_frames)

        if _save_executor is not None:
            _save_executor.submit(
                _save_detection_frames_async,
                record_id,
                detection_frames,
            )
        else:
            _save_detection_frames_async(
                record_id,
                detection_frames,
            )
    except Exception as e:
        logger.error(f"Failed to schedule detection frames save for {record_id}: {e}")

    # 推送 alarm.created（后台线程，不阻塞检测主流程）
    if push_manager is not None and push_manager.enabled:
        try:
            snapshot_b64 = base64.b64encode(snapshot_bytes).decode("utf-8") if frame is not None else None
            frames_b64 = [base64.b64encode(fb).decode("utf-8") for _, fb in detection_frames]
            threading.Thread(
                target=push_manager.push_created,
                args=(record, snapshot_b64, frames_b64),
                daemon=True,
                name=f"alarm-push-{record_id}",
            ).start()
        except Exception as e:
            logger.error(f"Failed to schedule alarm push for {record_id}: {e}")


def _convert_ultralytics_result(dtype: str, result) -> Optional[dict]:
    """将 ultralytics Results 转换为 SafetyDetector 风格的 dict"""
    type_def = registry.get(dtype)
    is_pose = type_def.get("post_process") == "yolo_pose" if type_def else False

    if result is None or result.boxes is None or len(result.boxes) == 0:
        if is_pose:
            return {"detected": False, "boxes": [], "scores": [], "subjects": [], "count": 0}
        return {"detected": False, "boxes": [], "scores": [], "max_confidence": 0.0}

    boxes = []
    scores = []
    for b in result.boxes:
        boxes.append(list(map(int, b.xyxy[0])))
        scores.append(float(b.conf[0]))

    if is_pose:
        subjects = []
        detected = False
        count = 0
        if result.keypoints is not None and result.keypoints.data is not None:
            for i in range(len(result.boxes)):
                bbox = result.boxes.xyxy[i].cpu().numpy()
                kp = result.keypoints.data[i].cpu().numpy()
                if len(kp) >= 17:
                    from safety_detection.sleep_detect import analyze_sleep
                    info = analyze_sleep(kp, bbox)
                    subjects.append({
                        "box": bbox.tolist(),
                        "score": float(result.boxes.conf[i]),
                        "sleeping": info["is_sleeping"],
                        "posture_label": info["posture_label"],
                        "sleep_confidence": info["sleep_confidence"],
                        "keypoints": kp,
                    })
                    if info["is_sleeping"]:
                        detected = True
                        count += 1
        return {
            "detected": detected,
            "boxes": boxes,
            "scores": scores,
            "subjects": subjects,
            "count": count,
            "max_confidence": max(scores) if scores else 0.0,
        }

    max_conf = max(scores) if scores else 0.0
    return {
        "detected": len(boxes) > 0,
        "boxes": boxes,
        "scores": scores,
        "max_confidence": max_conf,
    }


# ── 初始化 ──

def init_components():
    """初始化所有组件（新架构）"""
    global camera_manager, safety_detector, multi_detector
    global vlm_queue, vlm_inspector, stream_server, _global_settings, gpu_scheduler
    global push_manager, remote_manager, remote_detector

    log_message("Initializing Sentry Safety Detection System...")

    # 1. 加载全局配置
    _global_settings = app_config.load_global_settings()
    log_message(f"Global settings loaded")

    # 1.1 初始化外部系统集成推送管理器（国经/飞书/钉钉等按配置装载）
    push_manager = init_integration_manager(_global_settings, log=log_message)

    # 2. 初始化摄像头管理器
    camera_manager = CameraManager()
    app.state.camera_manager = camera_manager

    # 从配置加载摄像头（应用全局默认值）
    camera_globals = app_config.load_camera_globals()
    camera_configs_data = app_config.load_camera_configs()
    camera_configs_merged = []
    for cam_data in camera_configs_data:
        # 应用全局默认值（不覆盖已有配置）
        cam_data = app_config.apply_camera_globals(cam_data, camera_globals)
        camera_configs_merged.append(cam_data)
        cfg = CameraConfig(
            camera_id=cam_data["camera_id"],
            source=cam_data["source"],
            name=cam_data.get("name", ""),
            enabled=cam_data.get("enabled", True),
            width=_parse_optional_int(cam_data.get("width")),
            height=_parse_optional_int(cam_data.get("height")),
            fps=cam_data.get("fps", 15),
            source_type=cam_data.get("source_type", "auto"),
            detection_types=cam_data.get("detection_types"),
        )
        camera_manager.register_camera(cfg)
        # 不在此处注册所有流缓冲，只由 set_main_camera 注册主画面

    log_message(f"Registered {len(camera_configs_data)} cameras")

    # 3. 检测设备优先级: GPU > CPU（RK3588 NPU 已移除）
    device = detect_best_device()
    log_message(f"Detection device: {device}")

    # 4. 初始化 SafetyDetector
    safety_detector = SafetyDetector(device=device)
    app.state.safety_detector = safety_detector
    # 懒加载所有摄像头启用的模型类型
    all_enabled_types: set = set()
    for cam_data in camera_configs_merged:
        for dtype, cfg in cam_data.get("detection_types", {}).items():
            if cfg.get("enabled", False):
                all_enabled_types.add(dtype)
    use_gpu_scheduler = _global_settings.get("use_gpu_scheduler", app_config.USE_GPU_SCHEDULER)
    if all_enabled_types:
        if use_gpu_scheduler and device == "gpu":
            # GPU scheduler 只接管 yolo_pose 算法，relation 算法依然由 safety_detector 处理
            pose_types = {dt for dt in all_enabled_types if (registry.get(dt) or {}).get("post_process") == "yolo_pose"}
            relation_types = all_enabled_types - pose_types
            if relation_types:
                safety_detector.ensure_models_loaded(list(relation_types))
                log_message(f"Models loaded for relation types: {list(relation_types)} on {device}")
            log_message(f"GPU scheduler mode: pose types deferred to scheduler")
        else:
            safety_detector.ensure_models_loaded(list(all_enabled_types))
            log_message(f"Models loaded for types: {list(all_enabled_types)} on {device}")

    # 5. 初始化 VLMQueue
    understander = VideoUnderstander()
    vlm_queue = VLMQueue(
        understander=understander,
        max_concurrent=_global_settings.get("vlm_max_concurrent", 3),
    )

    # 6. 选择调度策略（当前统一 SerialStrategy）
    strategy = select_detection_strategy(
        _global_settings.get("detection_strategy", "auto")
    )
    log_message(f"Using {type(strategy).__name__}")

    # 7. 初始化 MultiDetector

    def on_vlm_result(camera_id: str, dtype: str, vlm_result: dict):
        """VLM 复核/确认结果回调：更新已有记录 level，不改 status"""
        global detection_records
        record_id = None
        with _pending_reviews_lock:
            review_queue = _pending_reviews.get((camera_id, dtype))
            if review_queue:
                record_id = review_queue.popleft()
                if not review_queue:
                    del _pending_reviews[(camera_id, dtype)]
        if not record_id:
            return

        updated_record = None
        with _records_lock:
            for r in detection_records:
                if r.get("id") == record_id:
                    apply_vlm_review(r, vlm_result)
                    updated_record = r
                    break
        if updated_record:
            mark_records_dirty()
            log_message(f"Record {record_id} updated by VLM: level={updated_record['level']}, status={updated_record['status']}")
            # 推送 alarm.reviewed（后台线程，不阻塞主流程）
            if push_manager is not None and push_manager.enabled:
                threading.Thread(
                    target=push_manager.push_reviewed,
                    args=(updated_record,),
                    daemon=True,
                    name=f"alarm-push-reviewed-{record_id}",
                ).start()

    multi_detector = MultiDetector(
        camera_manager=camera_manager,
        safety_detector=safety_detector,
        vlm_queue=vlm_queue,
        strategy=strategy,
        trigger_callback=on_trigger,
        vlm_result_callback=on_vlm_result,
    )
    app.state.multi_detector = multi_detector

    # 8. 初始化选中摄像头独立显示模块（与检测解耦）
    global selected_camera_display
    display_types = _global_settings.get("display_detection_types", app_config.DEFAULT_GLOBAL_SETTINGS["display_detection_types"])
    display_interval = _global_settings.get("display_detection_interval", app_config.DEFAULT_GLOBAL_SETTINGS["display_detection_interval"])
    draw_ts = _global_settings.get("save_image_timestamp", app_config.DEFAULT_GLOBAL_SETTINGS.get("save_image_timestamp", True))
    selected_camera_display = SelectedCameraDisplay(
        camera_manager=camera_manager,
        stream_server=stream_server,
        device=device,
        display_types=display_types,
        display_interval=display_interval,
        draw_timestamp=draw_ts,
    )

    # 注册摄像头到检测器（detection_types 已由 apply_camera_globals 填充全局默认值）
    for cam_data in camera_configs_merged:
        detection_types = cam_data.get("detection_types", {})
        if detection_types:
            multi_detector.register_camera(cam_data["camera_id"], detection_types)

    # 远端推理 worker（默认关闭；workers.json.enabled=false 时完全等同现状）
    remote_manager = None
    remote_detector = None
    try:
        from backend.remote.remote_manager import RemoteManager
        from backend.remote.remote_detector import RemoteDetector
        from backend.remote.remote_api import init_remote_api
        remote_manager = RemoteManager.from_config()
        if remote_manager is not None and remote_manager.enabled:
            remote_detector = RemoteDetector(
                multi_detector, remote_manager, safety_detector,
                request_timeout_ms=remote_manager.timeout_ms,
            )
            multi_detector.set_remote_detector(remote_detector)
            remote_manager.start(camera_configs_merged)
            remote_detector.start()
            if selected_camera_display is not None:
                selected_camera_display.set_remote_detector(remote_detector)
            init_remote_api(ResultSink(remote_manager.token, remote_detector.on_worker_result))
            app.state.remote_manager = remote_manager
            log_message(f"Remote workers enabled: {len(remote_manager.nodes)} nodes")
            # 让相机状态反映远端真实存活：本地挂起的相机改用 worker /health 的 frame_age_s
            set_remote_health_provider(remote_manager.camera_health)
        else:
            log_message("Remote workers disabled")
    except Exception as e:
        log_message(f"Remote init failed: {e}", "error")

    # 7.4 N460H（鲲云）加速卡接入：由卡侧出检测结果，本地只做规则判定/告警
    #     启用条件：环境变量 CORERAIN_STREAMS="camera_id=stream_id,..."
    try:
        from backend.corerain.bridge import maybe_start as _corerain_maybe_start
        corerain_bridge = _corerain_maybe_start(
            camera_manager, multi_detector, safety_detector, log=log_message)
        if corerain_bridge is not None:
            app.state.corerain_bridge = corerain_bridge
            # 让监控页主画面直接叠加卡侧框（否则本地推理已让位，画面上不会出现任何框）
            if selected_camera_display is not None:
                selected_camera_display.set_corerain_bridge(corerain_bridge)
    except Exception as e:
        log_message(f"Corerain bridge init failed: {e}", "error")

    # 7.5 初始化 GPU 动态调度器（可选，仅 GPU 模式）
    gpu_scheduler = None
    app.state.gpu_scheduler = None
    if use_gpu_scheduler and device == "gpu":
        try:
            from gpu_scheduler import ModelConfig, GPUDynamicScheduler
            from inference_engine import _resolve_model_path

            def _gpu_on_result(cam_id: str, dtype: str, result):
                if multi_detector is None:
                    return
                res_dict = _convert_ultralytics_result(dtype, result)
                if res_dict is None:
                    return
                frame = getattr(result, "orig_img", None)
                multi_detector._latest_results.setdefault(cam_id, {})[dtype] = res_dict
                with multi_detector._lock:
                    schedule = multi_detector._schedules.get(cam_id, {}).get(dtype)
                    if schedule is None:
                        return
                    now = time.time()
                    if multi_detector.is_in_cooldown(cam_id, dtype, now):
                        return
                    schedule.last_sample_seq = (
                        camera_manager.get_frame_seq(cam_id) if camera_manager else -1
                    )
                    try:
                        multi_detector._handle_standard_detection(
                            cam_id, dtype, frame, res_dict, schedule, now=now
                        )
                    except Exception as e:
                        logger.error(f"GPU scheduler result handling error [{cam_id}/{dtype}]: {e}")

            model_configs = {}
            # 为每个 yolo_pose 类型单独创建 ModelConfig。
            # 一期：GPU 动态调度器只接管 pose 类型；relation 由 MultiDetector 自身 detect 处理。
            for dtype in registry.all_types():
                type_def = registry.get(dtype)
                # 一期：GPU 动态调度器只接管 pose 类型；relation 由 MultiDetector 自身 detect 处理
                if type_def is None or type_def.get("post_process") != "yolo_pose":
                    continue
                models = type_def.get("models") or []
                if not models:
                    continue
                # GPU 调度器当前按类型单一模型配置；取该类型第一个模型路径
                first_model_path = models[0].get("model_path")
                if not first_model_path:
                    continue
                model_path = _resolve_model_path(dtype, first_model_path)
                if not model_path:
                    continue
                classes = type_def.get("classes")
                confidence = type_def.get("model_confidence", 0.5)
                model_configs[dtype] = ModelConfig(
                    model_path, dtype, device="cuda",
                    confidence=confidence,
                    classes=classes,
                )

            num_queues = _global_settings.get("gpu_scheduler_num_queues", app_config.GPU_SCHEDULER_NUM_QUEUES) or None
            gpu_scheduler = GPUDynamicScheduler(
                camera_manager=camera_manager,
                model_configs=model_configs,
                num_queues=num_queues,
                interval=_global_settings.get("gpu_scheduler_interval", app_config.GPU_SCHEDULER_INTERVAL),
                on_result=_gpu_on_result,
                half=_global_settings.get("gpu_scheduler_half", app_config.GPU_SCHEDULER_HALF),
                cooldown_checker=multi_detector.is_in_cooldown,
                due_checker=multi_detector.is_type_due,
            )
            log_message(f"GPU scheduler initialized: {len(model_configs)} models, {gpu_scheduler.num_queues} queues")
            app.state.gpu_scheduler = gpu_scheduler

            # 让 MultiDetector 跳过已由 GPU scheduler 推理的类型，避免重复检测
            scheduler_types = list(model_configs.keys())
            for cam_data in camera_configs_data:
                camera_id = cam_data["camera_id"]
                multi_detector.mark_externally_managed(camera_id, scheduler_types)
        except Exception as e:
            log_message(f"GPU scheduler init failed: {e}", "error")
            gpu_scheduler = None

    # 8. 初始化告警图片后台保存线程池（避免阻塞检测流水线）
    global _save_executor
    if _save_executor is not None:
        _save_executor.shutdown(wait=False)
    _save_executor = concurrent.futures.ThreadPoolExecutor(
        max_workers=4, thread_name_prefix="save-image"
    )

    # 8. 初始化 VLMInspector
    vlm_inspector = VLMInspector(
        camera_manager=camera_manager,
        multi_detector=multi_detector,
        vlm_queue=vlm_queue,
        understander=understander,
        interval=_global_settings.get("vlm_inspection_interval", 30.0),
        max_cameras_per_inspection=3,
    )

    # 9. 加载历史记录
    global detection_records
    detection_records = storage.load_records()
    log_message(f"Loaded {len(detection_records)} historical records")

    # 10. 启动后台保存线程
    threading.Thread(target=_records_saver_loop, daemon=True).start()

    # 11. 启动存储清理线程
    def _cleanup_loop():
        storage.storage_cleanup_loop(
            max_records=_global_settings.get("max_records", 100000),
            max_storage_mb=_global_settings.get("max_storage_mb", 5000),
            memory_threshold_percent=_global_settings.get("memory_threshold_percent", 80),
            emergency_cleanup_ratio=_global_settings.get("emergency_cleanup_ratio", 0.2),
            interval_seconds=3600,
        )
    threading.Thread(target=_cleanup_loop, daemon=True).start()

    # 12. 启动本地解码协调线程（远端相机不在主机常驻解码）
    if not any(t.name == "local-decode-reconcile" for t in threading.enumerate()):
        threading.Thread(
            target=_local_decode_reconcile_loop, daemon=True, name="local-decode-reconcile"
        ).start()

    # 12.5 启动卡流自愈监控：相机累计无新帧时调用平台播放接口重新触发上游起播
    global stream_recover_monitor
    if stream_recover_monitor is not None:
        stream_recover_monitor.stop()
    try:
        from backend.stream_recover import StreamRecoverMonitor
        stream_recover_monitor = StreamRecoverMonitor(
            camera_manager=camera_manager,
            settings_provider=lambda: _global_settings,
            detector=multi_detector,
        )
        stream_recover_monitor.start()
    except Exception as e:
        stream_recover_monitor = None
        log_message(f"Stream recover monitor init failed: {e}", "error")

    # 更新系统状态
    with _status_lock:
        _system_status["started_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _system_status["camera_count"] = len(camera_configs_data)

    log_message("All components initialized successfully")


def _pick_default_main_camera() -> Optional[str]:
    """选择第一个启用的摄像头作为默认主画面"""
    if camera_manager is None:
        return None
    cam_ids = camera_manager.get_camera_ids()
    if not cam_ids:
        return None
    for cid in cam_ids:
        state = camera_manager._cameras.get(cid)
        if state and state.config.enabled:
            return cid
    return cam_ids[0]


_MAIN_SWITCH_UNSET = object()
_main_switch_lock = threading.Lock()
_main_switch_timer: Optional[threading.Timer] = None
_main_switch_pending: object = _MAIN_SWITCH_UNSET


def set_main_camera(camera_id: Optional[str]):
    """切换选中的摄像头。500ms 节流：窗口期内的连续切换只保留最新目标，
    避免主画面 reader session 被高频重建（疯狂点击/异常循环调用防护）。"""
    global _main_switch_timer, _main_switch_pending
    with _main_switch_lock:
        if _main_switch_timer is None:
            _do_set_main_camera(camera_id)
            _main_switch_timer = threading.Timer(0.5, _end_main_switch_throttle)
            _main_switch_timer.daemon = True
            _main_switch_timer.start()
        else:
            _main_switch_pending = camera_id


def _end_main_switch_throttle():
    global _main_switch_timer, _main_switch_pending
    with _main_switch_lock:
        pending = _main_switch_pending
        _main_switch_pending = _MAIN_SWITCH_UNSET
        _main_switch_timer = None
    if pending is not _MAIN_SWITCH_UNSET:
        set_main_camera(pending)


def _do_set_main_camera(camera_id: Optional[str]):
    """实际执行主画面切换，同步更新显示模块。保留旧流缓冲，避免前端切换时连接抖动。"""
    global stream_server

    if camera_manager:
        camera_manager.set_main_camera(camera_id)

    if camera_id:
        stream_server.register_camera(camera_id)
        log_message(f"Registered stream for selected camera {camera_id}")

    if selected_camera_display is not None:
        selected_camera_display.set_selected_camera(camera_id)

    _reconcile_local_decode()


def _records_saver_loop():
    """后台记录保存线程"""
    while True:
        _records_dirty.wait()
        _records_dirty.clear()
        time.sleep(1)
        
        try:
            with _records_lock:
                data = list(detection_records)
            storage.save_records(data)
        except Exception as e:
            logger.error(f"Failed to save records: {e}", exc_info=True)


def mark_records_dirty():
    """标记记录需要保存"""
    _records_dirty.set()


# ── 视频流生成 ──

def generate_camera_frames(camera_id: str, raw: bool = False):
    """生成单摄像头的 MJPEG 视频流 - 使用高性能流服务器
    Args:
        raw: True 输出原始帧流，False 输出标注帧流
    """
    yield from stream_server.generate_frames(camera_id, raw=raw)


# ── API 端点 ──

@app.get("/")
async def root():
    """根路径 - 返回监控中心"""
    fp = Path(__file__).parent.parent / "frontend" / "safety_detection" / "monitor.html"
    if fp.exists():
        return HTMLResponse(fp.read_text(encoding="utf-8"))
    return {
        "message": "Sentry Multi-Camera API",
        "version": "2.0",
        "cameras": len(camera_manager._cameras) if camera_manager else 0,
        "endpoints": [
            "/monitor - 监控中心",
            "/records.html - 检测记录",
            "/settings.html - 系统设置",
            "/cameras - 摄像头列表",
            "/status - 系统状态",
        ]
    }


@app.get("/monitor")
async def monitor_view():
    """Glass-clay 风格监控中心"""
    fp = Path(__file__).parent.parent / "frontend" / "safety_detection" / "monitor.html"
    if fp.exists():
        return HTMLResponse(fp.read_text(encoding="utf-8"))
    return {"error": "Monitor page not found"}


@app.get("/cameras")
async def list_cameras():
    """列出所有摄像头（包含 detection_types）"""
    if camera_manager is None:
        return {"cameras": []}

    status_list = camera_manager.get_all_status()

    # 合并检测状态和配置
    cameras_config = {c["camera_id"]: c for c in app_config.load_camera_configs()}
    if multi_detector:
        det_states = multi_detector.get_all_states()
        for s in status_list:
            cam_id = s["camera_id"]
            if cam_id in det_states:
                s["detection"] = det_states[cam_id]
            cfg = cameras_config.get(cam_id, {})
            s["source_type"] = cfg.get("source_type", "auto")
            s["detection_types"] = cfg.get("algorithms", cfg.get("detection_types", {}))

    return {"cameras": status_list}


@app.post("/cameras/{camera_id}/select")
async def select_main_camera(camera_id: str):
    """切换主画面摄像头"""
    if camera_manager is None or camera_id not in camera_manager._cameras:
        return JSONResponse({"error": "Camera not found"}, status_code=404)
    await asyncio.to_thread(set_main_camera, camera_id)
    return {"success": True, "main_camera": camera_id}


@app.get("/cameras/{camera_id}/stream")
async def camera_stream(camera_id: str, raw: bool = False):
    """单摄像头视频流
    Args:
        raw: True 返回原始帧（无画框），False 返回标注帧（带画框）
    """
    if camera_manager is None or camera_id not in camera_manager._cameras:
        return JSONResponse({"error": "Camera not found"}, status_code=404)
    if camera_id != camera_manager.get_main_camera():
        return JSONResponse({"error": "Camera is not the main stream"}, status_code=404)
    return StreamingResponse(
        generate_camera_frames(camera_id, raw=raw),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/cameras/{camera_id}/snapshot")
async def camera_snapshot(camera_id: str):
    """获取摄像头当前帧快照（用于 ROI 绘制）"""
    if camera_manager is None or camera_id not in camera_manager._cameras:
        return JSONResponse({"error": "Camera not found"}, status_code=404)
    if not camera_manager.is_local_decode_active(camera_id):
        # 远端相机主机不常驻解码：临时本地解码抓一帧，随后由协调线程回收
        _hold_local_decode(camera_id)
        await asyncio.to_thread(_reconcile_local_decode)
        start_seq = camera_manager.get_frame_seq(camera_id)
        deadline = time.time() + 5.0
        while time.time() < deadline:
            await asyncio.sleep(0.1)
            if camera_manager.get_frame_seq(camera_id) != start_seq:
                break
    frame = camera_manager.get_latest_frame(camera_id)
    if frame is None:
        return JSONResponse({"error": "No frame available"}, status_code=404)
    quality = _global_settings.get("snapshot_quality", 70)
    jpg_bytes = encode_frame_to_bytes(frame, quality=quality)
    return Response(content=jpg_bytes, media_type="image/jpeg")


@app.get("/status")
async def get_status():
    """获取系统状态"""
    with _status_lock:
        status = dict(_system_status)
        status["logs"] = list(_system_status["logs"])
    
    # 添加检测器状态
    if gpu_scheduler:
        status["detector"] = {
            "mode": "gpu_scheduler",
            "loaded_models": list(gpu_scheduler.detectors.keys()),
            "queues": gpu_scheduler.num_queues,
        }
    elif safety_detector:
        status["detector"] = {
            "loaded_models": safety_detector.loaded_models,
            "model_status": safety_detector.get_model_status(),
        }
    
    # 添加摄像头状态
    if camera_manager:
        cameras = camera_manager.get_all_status()
        status["active_cameras"] = sum(1 for c in cameras if c["status"] == "connected")
        # 汇总所有摄像头的解码后端
        status["decoder_backends"] = {
            c["camera_id"]: c.get("decoder_backend", "cpu")
            for c in cameras
        }

    # 修正 total_detections 为实际记录数（包含从磁盘加载的历史记录）
    with _records_lock:
        status["total_detections"] = len(detection_records)
        status["recent_records"] = [
            {
                "id": r.get("id"),
                "camera_id": r.get("camera_id", "unknown"),
                "time": r.get("time"),
                "detection_type": r.get("detection_type"),
                "level": r.get("level"),
                "confidence": r.get("confidence"),
            }
            for r in detection_records[:10]
        ]
    
    return status


@app.get("/records")
async def get_records():
    """获取所有记录"""
    with _records_lock:
        records = []
        for r in detection_records:
            item = {
                "id": r.get("id"),
                "camera_id": r.get("camera_id", "unknown"),
                "time": r.get("time"),
                "action": r.get("action"),
                "confidence": r.get("confidence"),
                "reason": r.get("reason"),
                "timing": r.get("timing"),
            }
            # 加载快照缩略图
            snap = storage.load_image_b64(r.get("id", ""), "snapshot")
            if snap:
                item["snapshot"] = snap
            records.append(item)
        return {"records": records}


@app.get("/records/summary")
async def get_records_summary():
    """获取记录统计摘要"""
    return storage.get_record_summary()


@app.get("/record/{record_id}")
async def get_record(record_id: str, include_frames: bool = True):
    """获取单条记录详情"""
    import urllib.parse
    # URL 解码
    decoded_id = urllib.parse.unquote(record_id)
    
    logger.info(f"Looking for record: {decoded_id}")
    
    with _records_lock:
        meta = None
        for r in detection_records:
            if r.get("id") == decoded_id:
                meta = dict(r)
                break
    
    if meta is None:
        logger.warning(f"Record not found: {decoded_id}, available: {[r.get('id') for r in detection_records[:5]]}")
        return JSONResponse({"error": "Record not found"}, status_code=404)
    
    # 检查是否有快照
    snapshot_path = storage.FRAMES_DIR / f"{record_id}_snapshot.jpg"
    meta["has_snapshot"] = snapshot_path.exists()
    
    # 按需加载图片
    if meta["has_snapshot"]:
        snapshot = storage.load_image_b64(record_id, "snapshot")
        if snapshot:
            meta["snapshot"] = snapshot
    
    # 按需加载帧
    if include_frames:
        frame_count = meta.get("frame_count", 0)
        frames = []
        for i in range(min(frame_count, _MAX_RECORD_FRAMES_PER_REQUEST)):
            b64 = storage.load_image_b64(record_id, "frame", i)
            if b64:
                frames.append(b64)
        meta["frames"] = frames
    
    return meta


@app.get("/record/{record_id}/snapshot")
async def get_record_snapshot(record_id: str):
    """单独获取记录快照图片"""
    import urllib.parse
    decoded_id = urllib.parse.unquote(record_id)
    snapshot = storage.load_image_b64(decoded_id, "snapshot")
    if snapshot:
        return {"snapshot": snapshot}
    return JSONResponse({"error": "Snapshot not found"}, status_code=404)


@app.get("/record/{record_id}/frames")
async def get_record_frames(record_id: str, start: int = 0, count: int = 10):
    """分页获取记录帧图片"""
    import urllib.parse
    decoded_id = urllib.parse.unquote(record_id)
    count = min(count, _MAX_RECORD_FRAMES_PER_REQUEST)  # 限制最大数量
    
    frames = []
    for i in range(start, start + count):
        b64 = storage.load_image_b64(decoded_id, "frame", i)
        if b64:
            frames.append(b64)
    
    return {
        "record_id": decoded_id,
        "start": start,
        "count": len(frames),
        "frames": frames
    }


@app.post("/cameras/{camera_id}/enable")
async def enable_camera(camera_id: str):
    """启用摄像头"""
    if camera_manager is None:
        return JSONResponse({"error": "Camera manager not initialized"}, status_code=500)
    
    # 更新配置中的 enabled 状态
    with camera_manager._lock:
        if camera_id not in camera_manager._cameras:
            return JSONResponse({"error": "Camera not found"}, status_code=404)
        camera_manager._cameras[camera_id].config.enabled = True

    await asyncio.to_thread(camera_manager.start_camera, camera_id)
    
    # 保存配置到文件
    save_camera_configs()
    
    return {"success": True, "camera_id": camera_id}


@app.post("/cameras/{camera_id}/disable")
async def disable_camera(camera_id: str):
    """禁用摄像头"""
    if camera_manager is None:
        return JSONResponse({"error": "Camera manager not initialized"}, status_code=500)
    
    # 更新配置中的 enabled 状态
    with camera_manager._lock:
        if camera_id not in camera_manager._cameras:
            return JSONResponse({"error": "Camera not found"}, status_code=404)
        camera_manager._cameras[camera_id].config.enabled = False

    await asyncio.to_thread(camera_manager.stop_camera, camera_id)
    
    # 保存配置到文件
    save_camera_configs()
    
    return {"success": True, "camera_id": camera_id}


# ── 全局设置 API ──

@app.get("/settings")
async def get_settings():
    """获取全局配置（检测类型默认值来自注册表）"""
    settings = app_config.load_global_settings()
    camera_globals = app_config.load_camera_globals()
    settings["default_detection_types"] = app_config.get_default_type_config()
    settings["default_camera_width"] = camera_globals.get("width")
    settings["default_camera_height"] = camera_globals.get("height")
    settings["default_camera_fps"] = camera_globals.get("fps", 15)
    return settings


@app.post("/settings")
async def update_settings(data: dict):
    """修改全局配置，实时生效并持久化"""
    try:
        # 检测类型默认值写入注册表（统一数据源）
        if "default_detection_types" in data:
            ddt = data.pop("default_detection_types")
            for dtype, defaults in ddt.items():
                if isinstance(defaults, dict):
                    registry.update_defaults(dtype, defaults)
            log_message("Default detection types updated in registry")

        # 分离摄像头全局默认参数
        camera_globals_update = {}
        for key in ("default_camera_width", "default_camera_height", "default_camera_fps"):
            if key in data:
                raw = data.pop(key)
                if key == "default_camera_fps":
                    camera_globals_update[key.replace("default_camera_", "")] = int(raw)
                else:
                    camera_globals_update[key.replace("default_camera_", "")] = _parse_optional_int(raw)

        # 保存摄像头全局默认参数
        if camera_globals_update:
            camera_globals = app_config.load_camera_globals()
            camera_globals.update(camera_globals_update)
            app_config.save_camera_globals(camera_globals)
            log_message(f"Camera globals updated: {list(camera_globals_update.keys())}")

        # 保存全局设置（排除摄像头默认参数）
        settings = app_config.load_global_settings()
        settings.update(data)
        app_config.save_global_settings(settings)
        global _global_settings, push_manager
        _global_settings = settings

        # 动态更新运行中组件的参数
        if multi_detector:
            # 冷却与 VLM 开关已下沉到 per-type 配置，动态更新通过摄像头配置接口处理
            pass
        if vlm_inspector:
            vlm_inspector.interval = settings.get("vlm_inspection_interval", 30.0)
            new_interval = settings.get("vlm_inspection_interval", 30.0)
            if new_interval > 0 and not vlm_inspector._running:
                vlm_inspector.start()
            elif new_interval <= 0 and vlm_inspector._running:
                vlm_inspector.stop()
        if selected_camera_display and ("display_detection_types" in data or "display_detection_interval" in data or "save_image_timestamp" in data):
            selected_camera_display.set_display_config(
                data.get("display_detection_types") if "display_detection_types" in data else None,
                data.get("display_detection_interval") if "display_detection_interval" in data else None,
                data.get("save_image_timestamp") if "save_image_timestamp" in data else None,
            )
        log_message("Global settings updated")

        # 推送通道配置变更：热重建推送管理器，免重启生效
        if any(k.startswith("dingtalk_") or k == "push_channels" for k in data):
            push_manager = init_integration_manager(settings, log=log_message)
            log_message("Integration push channels hot-reloaded")

        return {"success": True, "settings": settings}
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


def _generate_test_card_image() -> bytes:
    """生成一张内置的报警推送测试图片（640x360 JPEG，带深色现代卡片风格与测试提示）"""
    import cv2
    import numpy as np

    w, h = 640, 360
    # 深蓝灰渐变背景
    img = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        r = int(18 + (32 - 18) * (y / h))
        g = int(24 + (44 - 24) * (y / h))
        b = int(38 + (66 - 38) * (y / h))
        img[y, :] = (b, g, r)

    # 边框与内卡片
    cv2.rectangle(img, (20, 20), (w - 20, h - 20), (60, 80, 110), 1, cv2.LINE_AA)
    # 顶部绿色状态圆点与标题
    cv2.circle(img, (50, 60), 8, (80, 210, 100), -1, cv2.LINE_AA)
    cv2.putText(img, "SENTRY SAFETY - PUSH TEST", (70, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 245, 250), 2, cv2.LINE_AA)

    # 主体说明文字
    cv2.putText(img, "Snapshot Link: OK", (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 225, 130), 2, cv2.LINE_AA)
    cv2.putText(img, "External base_url is accessible.", (50, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (190, 200, 215), 1, cv2.LINE_AA)
    cv2.putText(img, "If you see this picture in DingTalk / Feishu,", (50, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 175, 195), 1, cv2.LINE_AA)
    cv2.putText(img, "your image service is correctly configured.", (50, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 175, 195), 1, cv2.LINE_AA)

    # 时间戳水印
    time_str = time.strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(img, f"Generated: {time_str}", (50, 315), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 135, 155), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    return buf.tobytes() if ok else b""


@app.get("/api/system/detected-base-url")
async def get_detected_base_url():
    """通过 Python 获取本机对外局域网 IP 组成的基础地址"""
    import socket
    ip = "127.0.0.1"
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
    except Exception:
        try:
            ip = socket.gethostbyname(socket.gethostname())
        except Exception:
            pass
    port = app_config.API_PORT
    return {"base_url": f"http://{ip}:{port}"}


@app.get("/api/test/image")
async def get_test_image():
    """获取报警推送测试图片（无需认证，供钉钉/飞书服务器拉取测试）"""
    image_bytes = _generate_test_card_image()
    if not image_bytes:
        return JSONResponse({"error": "Failed to generate test image"}, status_code=500)
    return Response(
        content=image_bytes,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.post("/settings/dingtalk/test")
async def test_dingtalk_push(data: dict):
    """用表单值临时构建推送通道，发送一条测试消息（不落盘、不影响运行中通道）"""
    from backend.integrations.dingtalk.channel import DingTalkChannel
    from backend.integrations.feishu.channel import FeishuChannel
    from backend.integrations.webhook.channel import WebhookChannel

    webhook_url = (data.get("webhook_url") or "").strip()
    if not webhook_url:
        return JSONResponse({"ok": False, "error": "Webhook 地址不能为空"}, status_code=400)

    platform = data.get("platform", "dingtalk")
    logs = []
    log_cb = lambda msg, level="info": logs.append((level, msg))
    time_str = time.strftime("%Y-%m-%d %H:%M:%S")

    if platform == "webhook":
        channel = WebhookChannel(webhook_url, timeout=10.0, log=log_cb)
        image_bytes = _generate_test_card_image()
        snapshot_b64 = base64.b64encode(image_bytes).decode("ascii") if image_bytes else ""
        test_record = {
            "id": "test_push",
            "camera_id": "test_camera",
            "detection_type": "fire",
            "level": "small_model_alarm",
            "status": "pending",
            "time": time_str,
            "confidence": 0.99,
            "reason": "测试消息：收到此报文说明自定义 Webhook 配置正确，报警推送通道可用。",
            "small_model": {"detected": True, "confidence": 0.99, "boxes": []},
            "vlm_review": None,
            "source": "small_model",
            "frame_count": 0,
        }
        payload = channel.build_event("alarm.created", test_record, snapshot_b64, [])
        ok = channel._post(payload)
        err = next((m for lv, m in reversed(logs) if lv == "error"), None)
        return {"ok": ok, "error": None if ok else (err or "推送失败")}

    channel_cls = {"dingtalk": DingTalkChannel, "feishu": FeishuChannel}.get(platform)
    if channel_cls is None:
        return JSONResponse({"ok": False, "error": f"不支持的平台类型：{platform}"}, status_code=400)

    base_url = (data.get("base_url") or "").strip().rstrip("/")
    test_image_url = f"{base_url}/api/test/image" if base_url else ""

    channel = channel_cls(
        webhook_url,
        secret=(data.get("secret") or "").strip(),
        snapshot_base_url=base_url,
        timeout=10.0,
        log=log_cb,
    )

    if platform == "feishu":
        elements = [
            {
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": (
                        f"**时间**：{time_str}\n\n"
                        "**说明**：收到此消息说明飞书机器人配置正确，报警推送通道可用。"
                        + (f"\n\n[点击查看测试快照]({test_image_url})" if test_image_url else "\n\n*(未配置对外访问地址，未附带快照)*")
                    ),
                },
            }
        ]
        payload = {
            "msg_type": "interactive",
            "card": {
                "header": {"title": {"tag": "plain_text", "content": "【测试消息】视频诊断系统"}, "template": "green"},
                "elements": elements,
            },
        }
        payload.update(channel._sign_fields())
    else:
        text_lines = [
            "### 【测试消息】视频诊断系统\n",
            f"**时间**：{time_str}\n",
            "**说明**：收到此消息说明钉钉机器人配置正确，报警推送通道可用。",
        ]
        if test_image_url:
            text_lines.append(f"\n**快照连通性测试**：\n\n![测试快照]({test_image_url})")
        else:
            text_lines.append("\n*(未配置对外访问地址，未附带快照)*")

        payload = {
            "msgtype": "markdown",
            "markdown": {
                "title": "【测试消息】视频诊断系统",
                "text": "\n".join(text_lines),
            },
        }
    ok = channel._post(payload)
    err = next((m for lv, m in reversed(logs) if lv == "error"), None)
    return {"ok": ok, "error": None if ok else (err or "推送失败")}


@app.get("/display-types")
async def get_display_types():
    """获取显示类型开关与刷新频率"""
    settings = app_config.load_global_settings()
    return {
        "display_detection_types": settings.get(
            "display_detection_types", app_config.DEFAULT_GLOBAL_SETTINGS["display_detection_types"]
        ),
        "display_detection_interval": settings.get(
            "display_detection_interval", app_config.DEFAULT_GLOBAL_SETTINGS["display_detection_interval"]
        ),
    }


@app.post("/display-types")
async def update_display_types(data: dict):
    """更新显示类型开关与刷新频率"""
    try:
        display_types = data.get("display_detection_types", {})
        display_interval = data.get("display_detection_interval")
        if not isinstance(display_types, dict):
            return JSONResponse({"error": "display_detection_types must be a dict"}, status_code=400)
        if display_interval is not None:
            try:
                display_interval = float(display_interval)
            except (TypeError, ValueError):
                return JSONResponse({"error": "display_detection_interval must be a number"}, status_code=400)

        settings = app_config.load_global_settings()
        settings["display_detection_types"] = display_types
        if display_interval is not None:
            settings["display_detection_interval"] = SelectedCameraDisplay._clamp_display_interval(display_interval)
        app_config.save_global_settings(settings)
        global _global_settings
        _global_settings = settings

        if selected_camera_display:
            selected_camera_display.set_display_config(
                display_types,
                settings.get("display_detection_interval"),
            )

        log_message(f"Display config updated: types={display_types}, interval={settings.get('display_detection_interval')}")
        return {
            "success": True,
            "display_detection_types": display_types,
            "display_detection_interval": settings.get("display_detection_interval"),
        }
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


# ── 告警记录 API ──

@app.get("/alerts")
async def get_alerts(
    camera_id: Optional[str] = None,
    level: Optional[str] = None,
    type: Optional[str] = None,
    status: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    page: int = 1,
    page_size: int = 20,
):
    """分页获取告警记录，支持过滤"""
    records, total = storage.get_records_paginated(
        page=page, page_size=page_size,
        camera_id=camera_id, level=level, dtype=type, status=status,
        date_from=date_from, date_to=date_to,
    )
    return {"records": records, "total": total, "page": page, "page_size": page_size}


@app.get("/alerts/stats")
async def get_alerts_stats():
    """获取告警统计"""
    summary = storage.get_record_summary()
    return {
        "total": summary.get("total", 0),
        "pending": summary.get("by_status", {}).get("pending", 0),
        "confirmed": summary.get("by_status", {}).get("confirmed", 0),
        "false_positive": summary.get("by_status", {}).get("false_positive", 0),
    }


@app.post("/alerts/{record_id}/confirm")
async def confirm_alert(record_id: str):
    """标记告警为已确认"""
    global detection_records
    with _records_lock:
        found = False
        for r in detection_records:
            if r.get("id") == record_id:
                confirm_alarm(r)
                found = True
                break
        if not found:
            return JSONResponse({"error": "Record not found"}, status_code=404)
        data = list(detection_records)
    storage.save_records(data)
    return {"success": True}


@app.post("/alerts/{record_id}/ignore")
async def ignore_alert(record_id: str):
    """标记告警为误报"""
    global detection_records
    with _records_lock:
        found = False
        for r in detection_records:
            if r.get("id") == record_id:
                confirm_false_positive(r)
                found = True
                break
        if not found:
            return JSONResponse({"error": "Record not found"}, status_code=404)
        data = list(detection_records)
    storage.save_records(data)
    return {"success": True}


# ── 摄像头配置 API ──

def sanitize_camera_algorithms(raw: dict) -> dict:
    """摄像头级算法配置只保留 enabled/roi/roi_invert，参数由算法注册表统一维护"""
    keep = ("enabled", "roi", "roi_invert")
    return {
        dtype: {k: v for k, v in (cfg or {}).items() if k in keep}
        for dtype, cfg in raw.items()
    }


def _parse_optional_int(value) -> Optional[int]:
    """把前端传来的空字符串/None转成None，否则转int。"""
    if value is None or value == "":
        return None
    return int(value)


@app.post("/cameras/{camera_id}/config")
async def update_camera_config(camera_id: str, data: dict):
    """动态修改单路摄像头配置（检测类型 + 名称/源/分辨率等）"""
    if camera_manager is None or multi_detector is None:
        return JSONResponse({"error": "Not initialized"}, status_code=500)

    # 存在性校验：运行时与持久化配置中都不存在 → 404，避免静默"假成功"
    state = camera_manager._cameras.get(camera_id)
    cameras = app_config.load_camera_configs()
    if state is None and not any(c["camera_id"] == camera_id for c in cameras):
        return JSONResponse({"error": "Camera not found"}, status_code=404)

    has_types = "algorithms" in data or "detection_types" in data
    detection_types = sanitize_camera_algorithms(
        data.get("algorithms") or data.get("detection_types") or {}
    )
    if has_types:
        multi_detector.update_camera_config(camera_id, detection_types)

    # 更新运行时配置
    if state:
        cfg = state.config
        if "name" in data:
            cfg.name = data["name"]
        if "source" in data and "source_type" in data:
            await asyncio.to_thread(camera_manager.set_camera_source, camera_id, data["source"], data["source_type"])
        if "width" in data:
            cfg.width = _parse_optional_int(data["width"])
        if "height" in data:
            cfg.height = _parse_optional_int(data["height"])
        if "enabled" in data:
            cfg.enabled = bool(data["enabled"])
            if cfg.enabled:
                # set_camera_source 已重启时跳过，避免 "already running" 重复启动
                cam_state = camera_manager._cameras.get(camera_id)
                if cam_state is None or not cam_state.running:
                    await asyncio.to_thread(camera_manager.start_camera, camera_id)
            else:
                await asyncio.to_thread(camera_manager.stop_camera, camera_id)
        if has_types:
            cfg.detection_types = detection_types

    # 持久化
    updated_cam = None
    for cam in cameras:
        if cam["camera_id"] == camera_id:
            updated_cam = cam
            if "name" in data:
                cam["name"] = data["name"]
            if "source" in data:
                cam["source"] = data["source"]
            if "source_type" in data:
                cam["source_type"] = data["source_type"]
            if "width" in data:
                cam["width"] = _parse_optional_int(data["width"])
            if "height" in data:
                cam["height"] = _parse_optional_int(data["height"])
            if "enabled" in data:
                cam["enabled"] = bool(data["enabled"])
            if has_types:
                cam["algorithms"] = detection_types
            break
    app_config.save_camera_configs(cameras)

    if updated_cam is not None:
        await asyncio.to_thread(_push_remote_camera_config, updated_cam)

    log_message(f"Camera {camera_id} config updated")
    return {"success": True}


@app.post("/cameras/batch-config")
async def batch_camera_config(data: dict):
    """批量修改多路摄像头配置"""
    if camera_manager is None or multi_detector is None:
        return JSONResponse({"error": "Not initialized"}, status_code=500)

    camera_ids = data.get("camera_ids", [])
    detection_types = sanitize_camera_algorithms(
        data.get("algorithms") or data.get("detection_types") or {}
    )

    cameras = app_config.load_camera_configs()
    persisted_ids = {c["camera_id"] for c in cameras}
    updated, not_found = [], []
    for cid in camera_ids:
        if cid in persisted_ids or cid in camera_manager._cameras:
            updated.append(cid)
        else:
            not_found.append(cid)

    for cam in cameras:
        if cam["camera_id"] in updated:
            cam["algorithms"] = detection_types
    for cid in updated:
        # 同步运行时配置，避免后续 save_camera_configs 用旧值覆盖本次批量修改
        state = camera_manager._cameras.get(cid)
        if state:
            state.config.detection_types = detection_types
        multi_detector.update_camera_config(cid, detection_types)

    app_config.save_camera_configs(cameras)
    for cam in cameras:
        if cam["camera_id"] in updated:
            await asyncio.to_thread(_push_remote_camera_config, cam)
    log_message(f"Batch config updated for {len(updated)} cameras")
    return {"success": True, "updated": updated, "not_found": not_found}


@app.post("/cameras/{camera_id}/reset-config")
async def reset_camera_config(camera_id: str):
    """将单个摄像头配置恢复为全局默认值（保留 source/name/camera_id）"""
    if camera_manager is None or multi_detector is None:
        return JSONResponse({"error": "Not initialized"}, status_code=500)

    cameras = app_config.load_camera_configs()
    target_cam = None
    for cam in cameras:
        if cam["camera_id"] == camera_id:
            target_cam = cam
            break

    if target_cam is None:
        return JSONResponse({"error": "Camera not found"}, status_code=404)

    # 加载全局默认值
    camera_globals = app_config.load_camera_globals()

    # 构建恢复后的配置（保留摄像头身份信息和视频源）
    restored = {
        "camera_id": target_cam["camera_id"],
        "source": target_cam.get("source", ""),
        "name": target_cam.get("name", ""),
        "enabled": target_cam.get("enabled", True),
        "source_type": target_cam.get("source_type", "auto"),
    }
    # 其他参数全部用全局默认值覆盖
    restored["width"] = camera_globals.get("width")
    restored["height"] = camera_globals.get("height")
    restored["fps"] = camera_globals.get("fps", 15)
    restored["algorithms"] = sanitize_camera_algorithms({
        dtype: registry.get_defaults(dtype) for dtype in registry.all_types()
    })

    # 更新内存中的摄像头配置
    state = camera_manager._cameras.get(camera_id)
    if state:
        state.config.width = restored["width"]
        state.config.height = restored["height"]
        state.config.fps = restored["fps"]
        state.config.detection_types = restored["algorithms"]

    # 更新检测器
    multi_detector.update_camera_config(camera_id, restored["algorithms"])

    # 持久化
    for cam in cameras:
        if cam["camera_id"] == camera_id:
            cam.update(restored)
            break
    app_config.save_camera_configs(cameras)

    await asyncio.to_thread(_push_remote_camera_config, restored)

    log_message(f"Camera {camera_id} config reset to global defaults")
    return {"success": True, "camera_id": camera_id}


# ── 视频源切换 API ──

@app.post("/cameras/{camera_id}/source")
async def switch_camera_source(camera_id: str, data: dict):
    """切换视频源（摄像头索引 / RTSP / 本地视频文件路径）"""
    if camera_manager is None:
        return JSONResponse({"error": "Camera manager not initialized"}, status_code=500)

    source = data.get("source")
    source_type = data.get("source_type", "auto")
    if not source:
        return JSONResponse({"error": "source is required"}, status_code=400)
    if camera_id not in camera_manager._cameras:
        return JSONResponse({"error": "Camera not found"}, status_code=404)

    success = camera_manager.set_camera_source(camera_id, source, source_type)
    if success:
        # 持久化
        cameras = app_config.load_camera_configs()
        for cam in cameras:
            if cam["camera_id"] == camera_id:
                cam["source"] = source
                cam["source_type"] = source_type
                break
        app_config.save_camera_configs(cameras)
        switched_cam = next((c for c in cameras if c["camera_id"] == camera_id), None)
        if switched_cam is not None:
            await asyncio.to_thread(_push_remote_camera_config, switched_cam)
        log_message(f"Camera {camera_id} source switched to {source}")
        return {"success": True}
    return JSONResponse({"error": "Failed to switch source"}, status_code=400)


def save_camera_configs():
    """保存摄像头配置到文件（新格式）"""
    try:
        cameras_data = []
        if camera_manager:
            for cam_id, state in camera_manager._cameras.items():
                cfg = state.config
                cam_data = {
                    "camera_id": cfg.camera_id,
                    "source": cfg.source,
                    "name": cfg.name,
                    "enabled": cfg.enabled,
                    "width": cfg.width,
                    "height": cfg.height,
                    "fps": cfg.fps,
                    "source_type": cfg.source_type,
                    "detection_types": cfg.detection_types or {},
                }
                if cfg.detection_roi:
                    cam_data["detection_roi"] = cfg.detection_roi
                cameras_data.append(cam_data)

        app_config.save_camera_configs(cameras_data)
        log_message("Camera configs saved")
        return True
    except Exception as e:
        log_message(f"Failed to save camera configs: {e}", "error")
        return False


# ── 主机本地解码协调 ──
# 远端 worker 接管推理的相机不应占用主机解码资源：主机只对「本地相机 / 被选中的
# 主画面 / 正在录像 / 临时按需抓帧」的相机常驻解码，其余远端相机只做结果处理。
_LOCAL_DECODE_HOLD_S = 8.0
_local_decode_holds: Dict[str, float] = {}
_local_decode_holds_lock = threading.Lock()


def _hold_local_decode(camera_id: str, seconds: float = _LOCAL_DECODE_HOLD_S) -> None:
    """临时让某相机在主机本地解码一段时间（如按需快照），到期由协调线程自动回收。"""
    with _local_decode_holds_lock:
        _local_decode_holds[camera_id] = time.time() + max(0.0, float(seconds))


def _camera_needs_local_decode(camera_id: str) -> bool:
    """判断某相机是否需要在主机本地解码。

    远端（已分配给 worker）的相机默认不在主机解码，只有被选中为主画面（本地推流
    预览）或正在录像时才占用主机解码资源。本地相机、以及 Windows 等未启用 worker
    的环境一律保持本地解码，行为与改造前一致。
    """
    if camera_manager is None:
        return True
    if remote_detector is None or not remote_detector.is_remote(camera_id):
        return True
    if camera_manager.get_main_camera() == camera_id:
        return True
    state = camera_manager._cameras.get(camera_id)
    if state is not None and getattr(state, "recording", False):
        return True
    with _local_decode_holds_lock:
        hold_until = _local_decode_holds.get(camera_id, 0.0)
    return hold_until > time.time()


def _reconcile_local_decode() -> None:
    """把各相机的本地解码状态同步到 _camera_needs_local_decode 的结果（幂等）。"""
    if camera_manager is None:
        return
    for camera_id, state in list(camera_manager._cameras.items()):
        if not state.config.enabled:
            continue
        need = _camera_needs_local_decode(camera_id)
        active = camera_manager.is_local_decode_active(camera_id)
        if need and not active:
            camera_manager.set_local_decode(camera_id, True)
        elif not need and active:
            camera_manager.set_local_decode(camera_id, False)


def _local_decode_reconcile_loop() -> None:
    """周期性协调本地解码，覆盖相机增删/启用/选中/录像等所有变更路径。"""
    while True:
        try:
            _reconcile_local_decode()
        except Exception as e:
            logger.error(f"local decode reconcile failed: {e}")
        time.sleep(2.0)

def _push_remote_camera_config(cam_persisted: dict) -> None:
    """相机配置变更后把最新 TaskSpec 热更新到 worker（未启用远端时为空操作）。

    TaskSpec 只在启动时下发过，运行时改算法/源/开关都需重下发，否则 worker 仍跑旧配置，
    新增的算法既不会被检测也不会出现在显示路径的过滤白名单里。
    """
    if remote_manager is None or not remote_manager.enabled:
        return
    cid = (cam_persisted or {}).get("camera_id")
    try:
        merged = app_config.apply_camera_globals(
            dict(cam_persisted), app_config.load_camera_globals()
        )
        remote_manager.on_camera_config_changed(merged)
        _reconcile_local_decode()
    except Exception as e:
        log_message(f"Remote task re-push failed for {cid}: {e}", "error")


@app.post("/cameras/add")
async def add_camera(data: dict):
    """动态添加摄像头"""
    if camera_manager is None:
        return JSONResponse({"error": "Camera manager not initialized"}, status_code=500)

    if not data.get("camera_id"):
        return JSONResponse({"error": "camera_id is required"}, status_code=400)
    if not data.get("source"):
        return JSONResponse({"error": "source is required"}, status_code=400)

    try:
        from camera_manager import CameraConfig

        # 新摄像头：自动应用全局默认值（传入的配置可覆盖）
        camera_globals = app_config.load_camera_globals()
        cam_data = dict(data)
        cam_data = app_config.apply_camera_globals(cam_data, camera_globals)

        cfg = CameraConfig(
            camera_id=cam_data["camera_id"],
            source=cam_data["source"],
            name=cam_data.get("name", ""),
            enabled=cam_data.get("enabled", True),
            width=cam_data.get("width", 640),
            height=cam_data.get("height", 480),
            fps=cam_data.get("fps", 15),
            source_type=cam_data.get("source_type", "auto"),
            detection_types=cam_data.get("detection_types"),
        )

        success = camera_manager.register_camera(cfg)
        if not success:
            return JSONResponse({"error": "Camera ID already exists"}, status_code=400)

        # 不在这里注册流缓冲；只有主画面才注册
        # 如果当前没有主画面，可以设为新主画面
        if camera_manager.get_main_camera() is None:
            await asyncio.to_thread(set_main_camera, cfg.camera_id)

        if multi_detector and cfg.detection_types:
            multi_detector.register_camera(cfg.camera_id, cfg.detection_types)

        if cfg.enabled:
            await asyncio.to_thread(camera_manager.start_camera, cfg.camera_id)

        save_camera_configs()

        await asyncio.to_thread(_push_remote_camera_config, cam_data)

        log_message(f"Camera {cfg.camera_id} added dynamically")
        return {"success": True, "camera_id": cfg.camera_id}

    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=400)


@app.delete("/cameras/{camera_id}")
async def delete_camera(camera_id: str):
    """删除摄像头"""
    if camera_manager is None:
        return JSONResponse({"error": "Camera manager not initialized"}, status_code=500)
    
    # 从检测器注销
    if multi_detector:
        multi_detector.unregister_camera(camera_id)
    
    # 从流服务器注销
    stream_server.unregister_camera(camera_id)
    
    # 从管理器注销
    success = camera_manager.unregister_camera(camera_id)

    # 如果删除的是主画面，自动选择新的默认主画面
    if success and camera_manager.get_main_camera() is None:
        new_main = _pick_default_main_camera()
        if new_main:
            await asyncio.to_thread(set_main_camera, new_main)

    if success:
        # 保存配置到文件
        save_camera_configs()

        await asyncio.to_thread(_push_remote_camera_config, {"camera_id": camera_id, "enabled": False})

        log_message(f"Camera {camera_id} deleted")
        return {"success": True}
    else:
        return JSONResponse({"error": "Camera not found"}, status_code=404)


@app.get("/records.html")
async def records_page():
    """记录页面"""
    fp = Path(__file__).parent.parent / "frontend" / "safety_detection" / "records.html"
    if fp.exists():
        return HTMLResponse(fp.read_text(encoding="utf-8"))
    return {"error": "Records page not found"}


@app.get("/settings.html")
async def settings_page():
    """设置页面"""
    fp = Path(__file__).parent.parent / "frontend" / "safety_detection" / "settings.html"
    if fp.exists():
        return HTMLResponse(fp.read_text(encoding="utf-8"))
    return {"error": "Settings page not found"}


@app.get("/types.html")
async def types_page():
    """重定向到算法管理页面"""
    return RedirectResponse(url="/algorithms.html")


@app.get("/algorithms.html")
async def algorithms_page():
    """算法管理页面"""
    fp = Path(__file__).parent.parent / "frontend" / "safety_detection" / "algorithms.html"
    if fp.exists():
        return HTMLResponse(fp.read_text(encoding="utf-8"))
    return {"error": "Algorithms page not found"}


@app.get("/models.html")
async def models_page():
    """模型管理页面"""
    fp = Path(__file__).parent.parent / "frontend" / "safety_detection" / "models.html"
    if fp.exists():
        return HTMLResponse(fp.read_text(encoding="utf-8"))
    return {"error": "Models page not found"}


@app.get("/system/mode")
async def get_system_mode():
    """获取当前运行模式和检测设备"""
    mode = os.environ.get("SENTRY_MODE", "multi")
    device = detect_best_device()
    return {"mode": mode, "device": device}


@app.get("/autostart")
async def get_autostart():
    """查询开机自启状态"""
    from backend import autostart
    return {"supported": autostart.supported(), "enabled": autostart.is_enabled()}


@app.post("/autostart")
async def set_autostart(data: dict):
    """开启/关闭开机自启（Windows 计划任务）"""
    from backend import autostart
    if not autostart.supported():
        return JSONResponse({"ok": False, "error": "当前系统不支持开机自启（仅支持 Windows）"}, status_code=400)
    ok, msg = autostart.enable() if data.get("enabled") else autostart.disable()
    if not ok:
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    log_message(f"Autostart {'enabled' if data.get('enabled') else 'disabled'}: {msg}")
    return {"ok": True, "message": msg, "enabled": autostart.is_enabled()}


@app.post("/system/restart")
async def restart_system():
    """重启检测服务（重新初始化所有组件）"""
    try:
        log_message("System restart requested via API")
        # 停止现有组件
        stop_selected_camera_display()
        if vlm_inspector:
            vlm_inspector.stop()
        if vlm_queue:
            vlm_queue.stop()
        if gpu_scheduler:
            gpu_scheduler.stop()
        elif multi_detector:
            multi_detector.stop()
        if camera_manager:
            camera_manager.stop_all()
        if safety_detector:
            safety_detector.release()

        # 关闭旧保存线程池
        global _save_executor
        if _save_executor is not None:
            _save_executor.shutdown(wait=False)
            _save_executor = None

        # 重新初始化
        init_components()
        if camera_manager:
            camera_manager.start_all()
        if gpu_scheduler:
            gpu_scheduler.start()
        elif multi_detector:
            multi_detector.start()
        if vlm_queue:
            vlm_queue.start()
        if vlm_inspector and _global_settings.get("vlm_inspection_interval", 30.0) > 0:
            vlm_inspector.start()
        start_selected_camera_display()

        log_message("System restart completed")
        return {"success": True, "message": "Detection service restarted"}
    except Exception as e:
        log_message(f"Restart failed: {e}", "error")
        return JSONResponse({"error": str(e)}, status_code=500)


# ------------------------------------------------------------------
# 选中摄像头独立显示模块（与检测完全解耦）
# ------------------------------------------------------------------
selected_camera_display: Optional["SelectedCameraDisplay"] = None


class SelectedCameraDisplay:
    """
    独立显示模块：只负责当前选中摄像头的前端展示。
    - 自己单独解码，25 FPS 流畅播放。
    - 每秒独立检测一次（只测显示开关开启的类型），只画框，不告警。
    - 检测与推流分两个线程，避免检测耗时阻塞前端帧率。
    """

    def __init__(
        self,
        camera_manager,
        stream_server,
        device: str,
        display_types: Optional[Dict[str, bool]] = None,
        display_interval: float = 1.0,
        draw_timestamp: bool = True,
    ):
        self.camera_manager = camera_manager
        self.stream_server = stream_server
        self._device = device
        self._display_types: Dict[str, bool] = dict(display_types) if display_types else {}
        self._display_interval: float = self._clamp_display_interval(display_interval)
        self._draw_timestamp_enabled: bool = draw_timestamp
        self._lock = threading.RLock()
        self._running = False
        self._reader_thread: Optional[threading.Thread] = None
        self._display_thread: Optional[threading.Thread] = None
        self._detect_thread: Optional[threading.Thread] = None
        self._selected_camera_id: Optional[str] = None
        self._active_session_id: int = 0
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_session_id: int = 0
        self._frame_timestamp: float = 0.0
        self._frame_serial: int = 0
        self._last_detection_results: Dict[str, dict] = {}
        self._overlay_expires_at: float = 0.0
        self._sleep_tracker = None  # 睡岗显示防抖，切换摄像头时重置
        # 远端检测（worker 推理）叠加框：结果来自 worker 的帧，尺寸可能与显示帧不同
        self._last_detection_size: Optional[tuple] = None
        self._remote_detector = None
        self._remote_display_rid: Optional[str] = None
        self._remote_display_deadline: float = 0.0
        # N460H 加速卡：由卡侧出框，本地只取框画在主画面上
        self._corerain_bridge = None
        self._overlay_dbg_ts = 0.0

    def set_corerain_bridge(self, bridge) -> None:
        """接入加速卡桥接器（未配置 CORERAIN_STREAMS 时为 None，行为不变）"""
        self._corerain_bridge = bridge

    @staticmethod
    def _clamp_display_interval(value: float) -> float:
        """把刷新频率限制在 0.1 ~ 10.0 秒之间。"""
        try:
            value = float(value)
        except (TypeError, ValueError):
            return 1.0
        if value < 0.1:
            return 0.1
        if value > 10.0:
            return 10.0
        return value

    def set_selected_camera(self, camera_id: Optional[str]):
        """切换当前选中的摄像头：启动新的独立 reader session，旧 session 自行退出。"""
        with self._lock:
            if self._selected_camera_id == camera_id:
                return
            self._active_session_id += 1
            session_id = self._active_session_id
            self._selected_camera_id = camera_id
            # 不清空 _latest_frame：继续显示旧画面直到新 session 有帧，避免切换黑屏
            self._last_detection_results = {}
            self._overlay_expires_at = 0.0
            self._last_detection_size = None
            self._remote_display_rid = None
            self._remote_display_deadline = 0.0
            self._sleep_tracker = None  # 换摄像头后跟踪状态作废，重新建立

        if camera_id is not None and self._running:
            threading.Thread(
                target=self._reader_session,
                args=(session_id, camera_id),
                daemon=True,
                name=f"selected-camera-reader-{camera_id}",
            ).start()

    def set_display_types(self, display_types: Dict[str, bool]):
        """更新显示类型开关（向后兼容）。"""
        self.set_display_config(display_types)

    def set_display_config(
        self,
        display_types: Optional[Dict[str, bool]] = None,
        display_interval: Optional[float] = None,
        draw_timestamp: Optional[bool] = None,
    ):
        """更新显示类型开关、刷新频率和/或时间戳绘制开关。"""
        with self._lock:
            if display_types is not None:
                self._display_types = dict(display_types)
                if not any(self._display_types.values()):
                    self._last_detection_results = {}
                    self._overlay_expires_at = 0.0
                    self._last_detection_size = None
            if display_interval is not None:
                self._display_interval = self._clamp_display_interval(display_interval)
            if draw_timestamp is not None:
                self._draw_timestamp_enabled = bool(draw_timestamp)

    def set_remote_detector(self, remote_detector):
        """注入远端检测适配器；为 None 时主画面退回本地 ultralytics 检测（Windows 场景）"""
        self._remote_detector = remote_detector

    def start(self):
        """启动显示线程和检测线程"""
        if self._running:
            return
        self._running = True
        with self._lock:
            session_id = self._active_session_id
            camera_id = self._selected_camera_id
        if camera_id is not None:
            self._reader_thread = threading.Thread(
                target=self._reader_session,
                args=(session_id, camera_id),
                daemon=True,
                name=f"selected-camera-reader-{camera_id}",
            )
            self._reader_thread.start()
        self._display_thread = threading.Thread(
            target=self._display_loop, daemon=True, name="selected-camera-display"
        )
        self._display_thread.start()
        self._detect_thread = threading.Thread(
            target=self._detect_loop, daemon=True, name="selected-camera-detect"
        )
        self._detect_thread.start()
        log_message("SelectedCameraDisplay started")

    def stop(self):
        """停止所有线程"""
        self._running = False
        if self._reader_thread:
            self._reader_thread.join(timeout=2)
            self._reader_thread = None
        if self._display_thread:
            self._display_thread.join(timeout=2)
            self._display_thread = None
        if self._detect_thread:
            self._detect_thread.join(timeout=2)
            self._detect_thread = None
        log_message("SelectedCameraDisplay stopped")

    def _reader_session(self, session_id: int, camera_id: str):
        """主画面读取会话：从 camera_manager 共享帧轮询，切换时旧 session 自行退出。
        不再自建 VideoCapture，消除切换时重建 RTSP 连接的延迟。
        """
        log_message(f"SelectedCameraDisplay reader session started: {camera_id}#{session_id}")
        try:
            last_seq = -1
            while self._running:
                with self._lock:
                    if session_id != self._active_session_id:
                        break

                seq = self.camera_manager.get_frame_seq(camera_id)
                if seq == last_seq:
                    time.sleep(0.005)
                    continue
                frame = self.camera_manager.get_latest_frame(camera_id)
                if frame is None:
                    time.sleep(0.02)
                    continue
                last_seq = seq
                if not self._update_session_frame(session_id, frame):
                    break
        finally:
            log_message(f"SelectedCameraDisplay reader session stopped: {camera_id}#{session_id}")

    def _update_session_frame(self, session_id: int, frame: np.ndarray) -> bool:
        """只有当前 session 才能更新最新帧，防止旧 session 迟到覆盖画面。"""
        with self._lock:
            if session_id != self._active_session_id:
                return False
            self._latest_frame = frame
            self._frame_session_id = session_id
            self._frame_timestamp = time.time()
            self._frame_serial += 1
            return True

    def _scale_for_display(self, frame: np.ndarray, camera_id: str) -> np.ndarray:
        """按摄像头配置的最大分辨率等比例缩放，降低推流编码压力（不改变检测分辨率）。
        width/height 为空时使用原始分辨率。"""
        state = self.camera_manager._cameras.get(camera_id)
        if state is None:
            return frame
        max_w = getattr(state.config, "width", None)
        max_h = getattr(state.config, "height", None)
        if max_w is None or max_h is None:
            return frame
        src_h, src_w = frame.shape[:2]
        if src_w <= max_w and src_h <= max_h:
            return frame
        scale = min(max_w / src_w, max_h / src_h)
        new_w = max(1, int(src_w * scale))
        new_h = max(1, int(src_h * scale))
        return cv2.resize(frame, (new_w, new_h))

    def _draw_timestamp(self, frame: np.ndarray, timestamp: float) -> np.ndarray:
        """在帧右上角绘制采集时间戳（白字黑边）。"""
        return draw_timestamp_on_frame(frame, timestamp)

    def _display_loop(self):
        """显示主循环：从缓存取最新帧，25 FPS 推流（只推标注帧，前端不消费原始帧）"""
        log_message("SelectedCameraDisplay display loop started")
        frame_count = 0
        last_log_time = time.time()
        last_serial = -1
        while self._running:
            try:
                with self._lock:
                    camera_id = self._selected_camera_id
                    frame = self._latest_frame
                    results = dict(self._last_detection_results)
                    results_size = self._last_detection_size
                    display_types = dict(self._display_types)
                    frame_session_id = self._frame_session_id
                    active_session_id = self._active_session_id
                    frame_timestamp = self._frame_timestamp
                    frame_serial = self._frame_serial

                if camera_id is None or frame is None:
                    time.sleep(0.05)
                    continue

                # 跳过旧 session 残留帧，防止切换后旧帧闪入新摄像头流（A-B-A-B 问题）
                if frame_session_id != active_session_id:
                    time.sleep(0.05)
                    continue

                # only push when a new decoded frame arrived: match decode cadence, avoid duplicate encodes/jitter
                if frame_serial == last_serial:
                    time.sleep(0.005)
                    continue
                last_serial = frame_serial

                now = time.time()
                frame_to_push = frame
                enabled_types = [dtype for dtype, enabled in display_types.items() if enabled]
                # N460H：卡侧框直接覆盖在本地帧上（坐标按当前帧还原，无需缩放）
                overlay_done = False
                bridge = self._corerain_bridge
                # OSD 模式下相机源本身就是卡侧推出的带框视频，再叠加会画两遍
                if bridge is not None and bridge.osd_mode and bridge.is_managed(camera_id):
                    overlay_done = True
                if bridge is not None and not overlay_done and enabled_types and bridge.is_managed(camera_id):
                    try:
                        ext = bridge.display_results(camera_id, enabled_types)
                    except Exception as e:
                        ext = None
                        logger.debug(f"SelectedCameraDisplay {camera_id} corerain overlay error: {e}")
                    if ext is not None:
                        ext_results, ext_size = ext
                        overlay_done = True
                        if ext_results:
                            if now - self._overlay_dbg_ts >= 2.0 and os.environ.get("CORERAIN_OVERLAY_LOG"):
                                self._overlay_dbg_ts = now
                                logger.info(
                                    "[corerain overlay] %s size=%s frame=%dx%d boxes=%s",
                                    camera_id, ext_size, frame.shape[1], frame.shape[0],
                                    {k: len(v.get("boxes") or []) for k, v in ext_results.items()},
                                )
                            draw_results = self._scale_results_to_frame(
                                ext_results, ext_size, (frame.shape[1], frame.shape[0])
                            )
                            frame_to_push = MultiDetector._annotate_frame(
                                frame.copy(), draw_results, camera_id, enabled_types
                            )
                if not overlay_done and results and enabled_types:
                    draw_results = self._scale_results_to_frame(
                        results, results_size, (frame.shape[1], frame.shape[0])
                    )
                    frame_to_push = MultiDetector._annotate_frame(
                        frame.copy(), draw_results, camera_id, enabled_types
                    )

                display_frame = self._scale_for_display(frame_to_push, camera_id)
                if self._draw_timestamp_enabled:
                    display_frame = self._draw_timestamp(display_frame, frame_timestamp)
                self.stream_server.update_frame(camera_id, display_frame, raw=False)

                frame_count += 1
                if now - last_log_time >= 5.0:
                    fps = frame_count / (now - last_log_time)
                    logger.info(f"SelectedCameraDisplay {camera_id} display FPS: {fps:.1f}")
                    frame_count = 0
                    last_log_time = now

                time.sleep(0.002)
            except Exception as e:
                logger.error(f"SelectedCameraDisplay display loop error: {e}")
                time.sleep(0.1)
        log_message("SelectedCameraDisplay display loop stopped")

    def _stabilize_pose_results(self, results: dict):
        """对含 subjects 的姿态类结果做时序防抖，消除阈值附近的逐帧闪烁。"""
        subjects_results = [res for res in results.values() if res and res.get("subjects")]
        if not subjects_results:
            return
        if self._sleep_tracker is None:
            from safety_detection.sleep_detect import SleepDisplayTracker
            self._sleep_tracker = SleepDisplayTracker()
        for res in subjects_results:
            self._sleep_tracker.update(res["subjects"])
            res["count"] = sum(1 for s in res["subjects"] if s.get("sleeping"))
            res["detected"] = res["count"] > 0
            res["scores"] = [s.get("sleep_confidence", 0) for s in res["subjects"]]
            res["max_confidence"] = max(res["scores"]) if res["scores"] else 0.0

    def _detect_loop(self):
        """检测循环：按配置间隔直接对最新帧做推理并更新显示缓存。

        GIL 竞争说明：本循环在独立 daemon 线程（selected-camera-detect）中运行，
        与显示线程（selected-camera-display）完全解耦。
        - CPU/GPU 模式：ultralytics/YOLO predict() 在内部使用 PyTorch，
          GIL 释放粒度足以让显示线程以 25 FPS 正常运行，实测无明显抖动。
        因此本线程直接调用 safety_detector.detect()，无需 subprocess 隔离。
        """
        log_message("SelectedCameraDisplay detect loop started")
        next_time = time.time()
        while self._running:
            try:
                sleep_time = next_time - time.time()
                if sleep_time > 0:
                    time.sleep(sleep_time)
                next_time = time.time() + self._display_interval

                with self._lock:
                    camera_id = self._selected_camera_id
                    frame = self._latest_frame
                    display_types = dict(self._display_types)

                if camera_id is None or frame is None:
                    continue
                if not any(display_types.values()):
                    continue

                types_to_detect = [dtype for dtype, enabled in display_types.items() if enabled]

                # N460H：该相机的检测由加速卡负责，本地不再加载模型/推理
                # （主画面框由 display 线程直接取卡侧结果，见 _corerain_bridge.display_results）
                if self._corerain_bridge is not None and self._corerain_bridge.is_managed(camera_id):
                    with self._lock:
                        self._last_detection_results = {}
                        self._last_detection_size = None
                        self._overlay_expires_at = 0.0
                    continue

                # 远端相机：主画面对框改由 worker 推理（云端/节点模式），本地无模型也能画框
                rd = self._remote_detector
                if rd is not None and rd.is_remote(camera_id):
                    self._remote_display_tick(rd, camera_id, types_to_detect)
                    continue

                if safety_detector is None:
                    continue
                try:
                    safety_detector.ensure_models_loaded(types_to_detect)
                    results = safety_detector.detect(frame.copy(), types_to_detect)
                    self._stabilize_pose_results(results)
                except Exception as e:
                    logger.error(f"SelectedCameraDisplay {camera_id} detection error: {e}")
                    continue

                with self._lock:
                    visible_results = {
                        dtype: results.get(dtype)
                        for dtype in types_to_detect
                        if results.get(dtype)
                    }
                    self._overlay_expires_at = time.time() + max(self._display_interval, 0.1)
                    self._last_detection_results = visible_results
            except Exception as e:
                logger.error(f"SelectedCameraDisplay detect loop error: {e}")
        log_message("SelectedCameraDisplay detect loop stopped")

    def _remote_display_tick(self, rd, camera_id: str, display_types: list):
        """按显示间隔向 worker 提交一次只画框的检测；同一时刻只保留一个在途请求。"""
        now = time.time()
        with self._lock:
            if self._remote_display_rid is not None and now < self._remote_display_deadline:
                return
            self._remote_display_rid = None
            session_id = self._active_session_id

        # 只请求该相机已下发到 worker 的类型，避免 worker 反复记录「未下发类型」告警
        wanted = [d for d in display_types if d in rd.remote_types_for(camera_id)]
        if not wanted:
            with self._lock:
                self._last_detection_results = {}
                self._last_detection_size = None
                self._overlay_expires_at = 0.0
            return

        def _on_result(cid, results, frame_size):
            self._on_remote_display_results(session_id, cid, results, frame_size)

        rid = rd.submit_display_detect(camera_id, wanted, _on_result)
        if rid is None:
            return
        with self._lock:
            if session_id != self._active_session_id:
                return
            self._remote_display_rid = rid
            self._remote_display_deadline = time.time() + float(
                getattr(rd, "_display_lease", 5.0)
            )

    def _on_remote_display_results(self, session_id: int, camera_id: str,
                                   results: dict, frame_size):
        """worker 回传结果 -> 更新主画面叠加缓存（仅当前 session、仅开启的类型）。"""
        with self._lock:
            if session_id != self._active_session_id or camera_id != self._selected_camera_id:
                return
            self._remote_display_rid = None
            self._remote_display_deadline = 0.0
            if results is None:
                # worker 未受理本轮（busy 等）：仅释放占位，保留上次叠加框避免闪烁
                return
            display_types = dict(self._display_types)
            visible = {
                dtype: res for dtype, res in results.items()
                if display_types.get(dtype) and res
            }
            self._stabilize_pose_results(visible)
            self._last_detection_results = visible
            self._last_detection_size = frame_size
            self._overlay_expires_at = time.time() + max(self._display_interval, 0.1)

    @staticmethod
    def _scale_results_to_frame(results: dict, src_size, dst_size) -> dict:
        """把检测结果从推理帧坐标缩放到当前显示帧坐标。

        远端 worker 的推理帧尺寸可能与主机显示帧不同（如相机配了 width/height
        而 worker 按原生分辨率解码），不缩放会导致框错位。
        """
        if not src_size or not dst_size:
            return results
        sw, sh = src_size
        dw, dh = dst_size
        if sw <= 0 or sh <= 0 or (sw == dw and sh == dh):
            return results
        fx, fy = dw / sw, dh / sh
        scaled = {}
        for dtype, res in results.items():
            if not res:
                continue
            new = dict(res)
            boxes = res.get("boxes")
            if boxes:
                new["boxes"] = [
                    [b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy] + list(b[4:]) for b in boxes
                ]
            subjects = res.get("subjects")
            if subjects:
                new_subjects = []
                for s in subjects:
                    s2 = dict(s)
                    box = s2.get("box")
                    if box:
                        s2["box"] = [box[0] * fx, box[1] * fy, box[2] * fx, box[3] * fy]
                    kpts = s2.get("keypoints")
                    if kpts:
                        s2["keypoints"] = [
                            [k[0] * fx, k[1] * fy] + list(k[2:]) for k in kpts
                        ]
                    new_subjects.append(s2)
                new["subjects"] = new_subjects
            scaled[dtype] = new
        return scaled


def _start_loop_guard() -> None:
    """启动事件循环守护：心跳协程 + 看门狗线程。

    循环一旦停滞超过阈值，看门狗会 dump 全线程栈并强制退出进程，交由
    systemd（Restart=always）重新拉起，避免“进程活着但 API 已死”。
    """
    global _loop_guard
    if _loop_guard is not None:
        return
    stall = float(os.environ.get("SENTRY_LOOP_STALL_SECONDS", "120"))
    grace = float(os.environ.get("SENTRY_LOOP_GRACE_SECONDS", "180"))
    _loop_guard = LoopGuard(stall_seconds=stall, grace_seconds=grace)
    _loop_guard.start()
    asyncio.create_task(heartbeat_loop(_loop_guard))
    log_message(f"Event-loop guard started (stall>{stall:.0f}s, grace={grace:.0f}s)")


def start_selected_camera_display():
    """启动选中摄像头显示模块"""
    global selected_camera_display
    if selected_camera_display is not None:
        selected_camera_display.start()


def stop_selected_camera_display():
    """停止选中摄像头显示模块"""
    global selected_camera_display
    if selected_camera_display is not None:
        selected_camera_display.stop()


@app.on_event("startup")
async def startup():
    """服务启动：耗时初始化放到后台线程，避免阻塞事件循环，让前端尽快可访问"""
    _start_loop_guard()

    def _do_startup():
        init_components()

        # 启动摄像头
        if camera_manager:
            camera_manager.start_all()

        # 设置默认主画面
        main_id = _pick_default_main_camera()
        if main_id:
            set_main_camera(main_id)
        _reconcile_local_decode()

        # 启动检测器
        if multi_detector:
            multi_detector.start()
            log_message("MultiDetector started")
        if gpu_scheduler:
            gpu_scheduler.start()
            log_message("GPU scheduler started")

        # 启动 VLM 队列
        if vlm_queue:
            vlm_queue.start()

        # 启动 VLM 巡检（由 vlm_inspection_interval 控制）
        if vlm_inspector and _global_settings.get("vlm_inspection_interval", 30.0) > 0:
            vlm_inspector.start()

        # 启动选中摄像头独立显示模块（画框 + 送流，与检测解耦）
        start_selected_camera_display()

        log_message(f"Sentry Safety Detection started on {app_config.API_HOST}:{app_config.API_PORT}")
        log_message(f"Access the monitoring center at http://{app_config.API_HOST}:{app_config.API_PORT}/monitor")

    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, _do_startup)


@app.on_event("shutdown")
async def shutdown():
    """服务关闭"""
    log_message("Shutting down...")
    stop_selected_camera_display()

    if vlm_inspector:
        vlm_inspector.stop()

    if vlm_queue:
        vlm_queue.stop()

    if gpu_scheduler:
        gpu_scheduler.stop()
    if remote_detector:
        remote_detector.stop()
    if remote_manager:
        remote_manager.stop()
    if stream_recover_monitor:
        stream_recover_monitor.stop()
    if multi_detector:
        multi_detector.stop()

    if camera_manager:
        camera_manager.stop_all()

    if safety_detector:
        safety_detector.release()

    log_message("Shutdown complete")


# ── 主入口 ──

if __name__ == "__main__":
    install_faulthandler()
    _exit_code = 0
    try:
        uvicorn.run(
            app,
            host=app_config.API_HOST,
            port=app_config.API_PORT,
            log_level="warning"
        )
    except BaseException:
        logger.exception("uvicorn server exited with an error")
        _exit_code = 1
    finally:
        # 强制退出：避免非 daemon 线程（线程池等）把进程吊住形成“半死”进程，
        # 让 systemd 能干净地重启。
        try:
            logging.shutdown()
        except Exception:
            pass
        os._exit(_exit_code)
