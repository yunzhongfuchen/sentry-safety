"""
多摄像头管理模块 - 多路视频流管理
"""

import logging
import os
import queue
import threading
import time
from typing import Dict, List, Optional, Callable, Tuple
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

# RTSP 默认使用 TCP 传输，避免 WSL2 / 某些网络环境下 UDP 丢包导致超时。
# nobuffer / low_delay / max_delay=0 用来抑制 FFmpeg 的预读缓冲：
# 不加这几个参数时，拉流端会把收到的包全部堆进内部队列，而读取侧按
# 目标帧率一帧一帧取，队列永远消化不完，画面延迟会稳定在数秒量级。
# 对监控来说「慢几秒」比「偶尔丢一帧」严重得多，所以优先低延迟。
os.environ.setdefault(
    "OPENCV_FFMPEG_CAPTURE_OPTIONS",
    "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0",
)

import cv2
import numpy as np

import gpu_decoder
from decode_scheduler import DecodeScheduler

logger = logging.getLogger(__name__)

ONLINE_FRAME_MAX_AGE_S = 5.0          # 本地解码：最近一帧超过该秒数视为离线
REMOTE_ONLINE_FRAME_MAX_AGE_S = float(os.environ.get("SENTRY_REMOTE_ONLINE_MAX_AGE_S", "60"))  # 远端：frame_age_s 阈值
_REMOTE_HEALTH_PROVIDER = None


def set_remote_health_provider(provider) -> None:
    """注入远端相机存活查询：provider(camera_id) ->
    {"connected": bool, "frame_age_s": float|None} 或 None（未启用远端/节点不可达）。"""
    global _REMOTE_HEALTH_PROVIDER
    _REMOTE_HEALTH_PROVIDER = provider


def _compute_camera_online(state) -> Tuple[bool, Optional[float]]:
    """返回 (是否真实在线, 最近一帧距今秒数)。

    本地解码的相机看 last_frame_time；远端托管（本地挂起）的相机看 worker
    /health 上报的 frame_age_s。没有可用信号时一律判为离线，避免"假在线"。
    """
    if state.local_decode_suspended:
        provider = _REMOTE_HEALTH_PROVIDER
        if provider is None:
            return (False, None)
        info = provider(state.config.camera_id)
        if not info:
            return (False, None)
        age = info.get("frame_age_s")
        # ondemand 采集下 worker 的 connected 不代表取到帧（空闲即断开），以最近一帧时间为准
        online = age is not None and age <= REMOTE_ONLINE_FRAME_MAX_AGE_S
        return (online, age)
    ago = (time.time() - state.last_frame_time) if state.last_frame_time else None
    online = bool(state.running) and ago is not None and ago <= ONLINE_FRAME_MAX_AGE_S
    return (online, ago)


class CameraStatus(Enum):
    """摄像头状态"""
    IDLE = "idle"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    ERROR = "error"
    RECONNECTING = "reconnecting"


@dataclass
class CameraConfig:
    """摄像头配置"""
    camera_id: str
    source: str  # 摄像头索引、RTSP地址或视频流URL
    name: str = ""  # 摄像头显示名称
    enabled: bool = True
    # 视频流配置
    width: Optional[int] = None
    height: Optional[int] = None
    fps: int = 15
    buffer_size: int = 1
    # 视频源类型
    source_type: str = "auto"  # "camera" | "rtsp" | "auto"
    # 重连配置
    reconnect_interval: int = 5
    max_reconnect_attempts: int = 0  # 0 = 无限重连（生产环境摄像头检修/网络抖动常见）
    # 检测配置
    detection_enabled: bool = True
    detection_types: Optional[dict] = None  # 各检测类型配置
    detection_roi: Optional[List[int]] = None  # [x, y, w, h] 检测区域


@dataclass
class CameraState:
    """摄像头运行时状态"""
    config: CameraConfig
    status: CameraStatus = CameraStatus.IDLE
    cap: Optional[cv2.VideoCapture] = None
    current_frame: Optional[np.ndarray] = None
    frame_seq: int = 0
    last_frame_time: float = 0
    frame_count: int = 0
    error_count: int = 0
    reconnect_attempts: int = 0
    thread: Optional[threading.Thread] = None
    running: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)
    # 按需解码调度状态
    last_decode_time: float = 0.0
    decode_queued: bool = False
    # 统计信息
    fps_stats: deque = field(default_factory=lambda: deque(maxlen=10))
    # 检测命中帧缓存：dtype -> deque[(timestamp, jpeg_bytes)]
    detection_frames: Dict[str, "deque[Tuple[float, bytes]]"] = field(default_factory=dict)
    # 录制状态
    recording: bool = False
    record_writer: Optional[cv2.VideoWriter] = None
    record_path: Optional[str] = None
    record_lock: threading.Lock = field(default_factory=threading.Lock)
    record_queue: Optional[queue.Queue] = None
    record_thread: Optional[threading.Thread] = None
    # 预览录制（低分辨率 VP8，供浏览器播放）
    record_preview_writer: Optional[cv2.VideoWriter] = None
    record_preview_path: Optional[str] = None
    record_preview_queue: Optional[queue.Queue] = None
    record_preview_thread: Optional[threading.Thread] = None
    # 独立帧读取线程：把网络 I/O 与解码 worker 解耦，避免 grab 循环阻塞共享 worker
    reader_thread: Optional[threading.Thread] = None
    reader_stop: threading.Event = field(default_factory=threading.Event)
    reader_queue: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=1))
    reader_error_count: int = 0
    # 下次允许重连的时间戳（指数退避节奏；0 = 立即可重连）
    next_reopen_time: float = 0.0
    # 读帧节拍的绝对截止时间（0 = 尚未初始化），用于消除累积漂移
    next_read_deadline: float = 0.0
    # local decode suspended flag (remote worker owns inference for this camera)
    local_decode_suspended: bool = False
    # 切换视频源的过渡期截止时间：期间协调线程不得插手启停（避免读到旧源）
    transition_until: float = 0.0

    def get_avg_fps(self) -> float:
        """计算平均FPS"""
        if not self.fps_stats:
            return 0.0
        return sum(self.fps_stats) / len(self.fps_stats)


class CameraManager:
    """
    多摄像头管理器
    支持多路视频流的统一管理、自动重连、状态监控
    """
    
    def __init__(self):
        self._cameras: Dict[str, CameraState] = {}
        self._lock = threading.RLock()
        self._global_frame_callback: Optional[Callable[[str, np.ndarray], None]] = None
        self._main_camera_id: Optional[str] = None
        self.decode_scheduler = DecodeScheduler(self, num_workers=4)
        # 读帧时是否丢弃 OpenCV 内部积压（见 _read_latest）。默认开启：
        # 不开的话画面会比真实时间慢 5~6 秒，卡侧检测结果与画面对不上。
        # 设 CAMERA_CHASE_LATEST=0 可退回旧的 cap.read() 行为。
        self._chase_latest = os.environ.get(
            "CAMERA_CHASE_LATEST", "1"
        ).strip().lower() not in ("0", "false", "no", "off")

    def register_camera(self, config: CameraConfig) -> bool:
        """注册摄像头"""
        with self._lock:
            if config.camera_id in self._cameras:
                logger.warning(f"Camera {config.camera_id} already registered")
                return False
            
            state = CameraState(config=config)
            self._cameras[config.camera_id] = state
            logger.info(f"Camera {config.camera_id} registered: {config.source}")
            return True
    
    def unregister_camera(self, camera_id: str) -> bool:
        """注销摄像头"""
        with self._lock:
            if camera_id not in self._cameras:
                return False

        # 在锁外停止线程，避免 join 阻塞其他需要锁的操作（如 get_frame）
        self.stop_camera(camera_id)

        with self._lock:
            self._cameras.pop(camera_id, None)
            if self._main_camera_id == camera_id:
                self._main_camera_id = None
                self.decode_scheduler.set_main_camera(None)
        logger.info(f"Camera {camera_id} unregistered")
        return True
    
    def start_camera(self, camera_id: str) -> bool:
        """启动指定摄像头"""
        with self._lock:
            if camera_id not in self._cameras:
                logger.error(f"Camera {camera_id} not found")
                return False

            state = self._cameras[camera_id]
            if state.running:
                logger.warning(f"Camera {camera_id} already running")
                return True

            state.running = True
            state.error_count = 0
            state.reconnect_attempts = 0
            state.next_reopen_time = 0.0
            state.last_decode_time = 0.0
            state.frame_count = 0
            state.last_frame_count = 0
            state.last_fps_time = 0.0
            state.fps_stats.clear()
            state.reader_error_count = 0
            state.reader_stop.clear()

            # 启动 DecodeScheduler（首次启动时）
            if not self.decode_scheduler._running.is_set():
                self.decode_scheduler.start()

        # 启动独立帧读取线程；初次打开也由 reader 循环按退避节奏统一负责
        # （next_reopen_time 初始为 0，首轮循环即触发 _reopen_capture），
        # 不再单独开 open 线程，避免与 reader 重连并发打开两个 cap
        self._ensure_reader_thread(camera_id)

        logger.info(f"Camera {camera_id} started")
        return True
    
    def stop_camera(self, camera_id: str) -> bool:
        """停止指定摄像头"""
        with self._lock:
            if camera_id not in self._cameras:
                return False

            state = self._cameras[camera_id]
            state.running = False

        # 先停止帧读取线程，避免在释放 cap 时发生 use-after-release
        reader_thread = self._stop_reader_thread(camera_id)

        # 给 DecodeScheduler worker 留出时间完成当前任务
        time.sleep(0.15)

        with self._lock:
            if camera_id not in self._cameras:
                return True

            state = self._cameras[camera_id]
            with state.lock:
                cap = state.cap
                state.cap = None
                # 停止线程后清空检测命中帧缓存
                state.detection_frames.clear()

            state.status = CameraStatus.IDLE

        self._defer_release(camera_id, cap, reader_thread)
        logger.info(f"Camera {camera_id} stopped")
        return True

    def set_local_decode(self, camera_id: str, enabled: bool) -> bool:
        """挂起/恢复主机本地解码（不改变摄像头的启用状态）。

        远端 worker 接管推理的相机不需要主机常驻解码：挂起时停止 reader 线程并释放
        cap，但保留 config.enabled 与最近一帧缓存，状态仍显示为已连接。
        """
        with self._lock:
            state = self._cameras.get(camera_id)
        if state is None:
            return False

        if enabled:
            if self.is_local_decode_transitioning(camera_id):
                return False
            state.local_decode_suspended = False
            if state.config.enabled and not state.running:
                return self.start_camera(camera_id)
            return True

        if state.local_decode_suspended:
            return True
        state.local_decode_suspended = True
        self._suspend_local_decode(camera_id)
        return True

    def _suspend_local_decode(self, camera_id: str) -> None:
        """停止 reader 线程并释放 cap，保留启用状态与状态显示（用于远端相机）"""
        with self._lock:
            state = self._cameras.get(camera_id)
            if state is None:
                return
            state.running = False

        reader_thread = self._stop_reader_thread(camera_id)
        # 给 DecodeScheduler worker 留出时间完成当前任务后再释放 cap
        time.sleep(0.15)

        with self._lock:
            state = self._cameras.get(camera_id)
            if state is None:
                return
            with state.lock:
                cap = state.cap
                state.cap = None
            state.decode_queued = False

        self._defer_release(camera_id, cap, reader_thread)
        logger.info(f"Camera {camera_id} local decode suspended")

    def is_local_decode_transitioning(self, camera_id: str) -> bool:
        """是否处于切换视频源的过渡期（协调线程此时不应插手启停）"""
        with self._lock:
            state = self._cameras.get(camera_id)
        if state is None:
            return False
        return state.transition_until > time.time()

    def is_local_decode_active(self, camera_id: str) -> bool:
        """主机当前是否正在为该相机本地解码"""
        with self._lock:
            state = self._cameras.get(camera_id)
        if state is None:
            return False
        return bool(state.running and not state.local_decode_suspended)

    def _ensure_reader_thread(self, camera_id: str):
        """启动该摄像头的独立帧读取线程（幂等）"""
        with self._lock:
            if camera_id not in self._cameras:
                return
            state = self._cameras[camera_id]
            if state.reader_thread is not None and state.reader_thread.is_alive():
                return
            state.reader_stop.clear()
            state.reader_thread = threading.Thread(
                target=self._reader_loop,
                args=(camera_id,),
                daemon=True,
                name=f"reader-{camera_id}",
            )
            state.reader_thread.start()
            logger.info(f"Camera {camera_id} reader thread started")

    def _stop_reader_thread(self, camera_id: str):
        """停止帧读取线程并清空残留帧，返回 reader 线程对象（供延后释放 cap 判断）

        注意：join 只等 1 秒。cap.read() 最长会阻塞 NET_STREAM_TIMEOUT_MS（20s），
        所以返回的线程很可能仍然活着——此时绝不能在调用方 release cap。
        """
        with self._lock:
            if camera_id not in self._cameras:
                return None
            state = self._cameras[camera_id]
            state.reader_stop.set()
            reader_thread = state.reader_thread
            reader_queue = state.reader_queue

        # 清空队列，让 reader 的阻塞 get/put 有机会退出
        if isinstance(reader_queue, queue.Queue):
            while not reader_queue.empty():
                try:
                    reader_queue.get_nowait()
                except queue.Empty:
                    break

        if reader_thread is not None and reader_thread.is_alive():
            reader_thread.join(timeout=1.0)

        with self._lock:
            if camera_id in self._cameras:
                self._cameras[camera_id].reader_thread = None

        return reader_thread

    def _defer_release(self, camera_id: str, cap, reader_thread) -> None:
        """释放 VideoCapture：reader 线程还在跑时延后到它退出后再释放。

        cv2 的 read 会阻塞最长 20 秒，若主线程此时 release，FFmpeg 会在另一个线程
        访问已释放的上下文，实测表现为 SEGV / "Fatal Python error: Aborted"（无
        Python 栈）。延迟释放把这次跨线程 UAF 消掉，代价是旧连接晚几秒关闭。
        """
        if cap is None:
            return

        def _release() -> None:
            try:
                cap.release()
            except Exception:
                pass

        if reader_thread is None or not reader_thread.is_alive():
            _release()
            return

        def _wait_and_release() -> None:
            deadline = time.time() + 35.0
            while reader_thread.is_alive() and time.time() < deadline:
                time.sleep(0.2)
            logger.warning(f"Camera {camera_id} 旧 reader 已退出，延后释放 cap")
            _release()

        threading.Thread(
            target=_wait_and_release, daemon=True, name=f"cap-release-{camera_id}"
        ).start()

    def _reader_loop(self, camera_id: str):
        """reader 线程入口：内部循环抛出任何意外异常（如退避计算溢出）时
        只记录日志并重新进入循环，保证读帧/重连线程永不静默死亡。"""
        while True:
            try:
                self._reader_loop_inner(camera_id)
                return
            except Exception as e:
                logger.error(
                    f"Camera {camera_id} reader loop crashed unexpectedly, restarting: {e}",
                    exc_info=True,
                )
                time.sleep(0.5)

    def _reader_interval(self, camera_id: str) -> float:
        """reader 线程的读帧间隔：主画面 25 FPS，其余 1 FPS。

        cap.read() 每一帧都要完整解码，2560x1440 H265 全速解码实测约 1.2 核/路；
        按 1 FPS 读取同一路实测只要 0.06 核/路。非主画面本来也只需要 1 FPS
        （DecodeScheduler._BACKGROUND_CAMERA_INTERVAL），没必要全速解码。
        """
        main_camera = getattr(self.decode_scheduler, "_main_camera", None)
        if camera_id == main_camera:
            return 1.0 / 25.0
        return 1.0

    def _pace_reader(self, camera_id: str, state) -> None:
        """按绝对节拍限制读帧速率（25 FPS 即严格 40ms 周期），摄像头停止时快速退出。

        原实现是 ``deadline = now + interval`` 配 ``sleep(0.02)`` 轮询：sleep 实际
        粒度约 20~21ms，两轮就是 40~42ms、偶发拖到 60ms，且每帧重新以 now 起算，
        处理耗时会持续叠加。结果周期变成 ~42ms（≈23.8 FPS），而源是 25 FPS，
        显示端表现为每秒固定掉一帧、画面一顿一顿。
        这里改为在上一帧截止时间上累加固定间隔，并按剩余时间精确睡眠。
        """
        interval = self._reader_interval(camera_id)
        now = time.time()
        # 首次运行、切换主画面（间隔 1s <-> 40ms）或长时间暂停后恢复：重新对齐节拍
        if state.next_read_deadline <= 0 or abs(state.next_read_deadline - now) > 2 * interval:
            state.next_read_deadline = now + interval
        else:
            state.next_read_deadline += interval

        while True:
            remaining = state.next_read_deadline - time.time()
            if remaining <= 0:
                # 落后超过一个周期（读帧阻塞/调度抖动）：重置节拍，避免连读追赶
                if -remaining > interval:
                    state.next_read_deadline = time.time()
                return
            if state.reader_stop.is_set() or not state.running:
                return
            time.sleep(min(remaining, 0.005))

    def _read_latest(self, cap) -> Tuple[bool, Optional[np.ndarray]]:
        """读取最新一帧，先丢弃 OpenCV 内部积压。

        OpenCV 的 FFmpeg 后端会把收到的包全部堆进内部队列，而
        ``CAP_PROP_BUFFERSIZE`` 对它不起作用。读取侧如果严格按目标帧率
        一帧一帧取（主画面 25 FPS、非主画面 1 FPS），队列永远消化不完：

        * 非主画面按 1 FPS 读、源是 25 FPS，每秒多积压 24 帧，队列无限增长；
        * 主画面 25 FPS 与源持平，但网络抖动留下的积压也不会自己消失。

        实测同一路 RTSP：ffmpeg 直读延迟仅 0.05 秒，OpenCV 读却稳定在
        5~6 秒。画面比检测结果旧数秒，主画面就会出现「框和画面对不上」。

        这里在 retrieve 前连续 grab：队列里有货时 grab 在微秒级返回，等
        网络时则要几十毫秒，用它判断是否已追到最新。追上之后每帧仍然只
        grab 一次，开销与原来的 ``read()`` 等价。
        """
        if not self._chase_latest:
            return cap.read()
        for _ in range(32):
            t0 = time.time()
            if not cap.grab():
                return False, None
            if time.time() - t0 > 0.005:
                break
        return cap.retrieve()

    def _reader_loop_inner(self, camera_id: str):
        """独立帧读取线程：持续从 cap 读取最新帧，丢弃旧帧。

        把网络 I/O 从 DecodeScheduler 的共享 worker 中剥离，避免多路 RTSP
        的缓冲跳过/读超时阻塞整个解码池。
        """
        while True:
            with self._lock:
                if camera_id not in self._cameras:
                    return
                state = self._cameras[camera_id]
                if state.reader_stop.is_set() or not state.running:
                    return
                cap = state.cap

            if cap is None or not cap.isOpened():
                # cap 未就绪（初次打开失败/连接断开/错误超限）：按退避节奏重连
                now = time.time()
                with self._lock:
                    if camera_id not in self._cameras:
                        return
                    state = self._cameras[camera_id]
                    next_time = state.next_reopen_time
                if now >= next_time:
                    self._reopen_capture(camera_id)
                else:
                    time.sleep(0.02)
                continue

            try:
                ret, frame = self._read_latest(cap)
            except Exception as e:
                logger.debug(f"Camera {camera_id} reader read exception: {e}")
                ret, frame = False, None

            if not ret or frame is None:
                time.sleep(0.05)
                with state.lock:
                    state.reader_error_count += 1
                # 错误过多时释放 cap 置 None，交给上方 cap=None 分支按退避节奏重连，
                # 避免在此直接 reopen 绕过退避形成重连风暴
                if state.reader_error_count > 100:
                    logger.warning(f"Camera {camera_id} reader too many errors, will reconnect with backoff")
                    with state.lock:
                        state.reader_error_count = 0
                        try:
                            if state.cap:
                                state.cap.release()
                        except Exception:
                            pass
                        state.cap = None
                continue

            with state.lock:
                state.reader_error_count = 0
                state.last_frame_time = time.time()

            # 只保留最新一帧；队列满时丢弃旧帧再放入新帧
            q = state.reader_queue
            if isinstance(q, queue.Queue):
                try:
                    q.put_nowait(frame)
                except queue.Full:
                    try:
                        q.get_nowait()
                        q.put_nowait(frame)
                    except (queue.Empty, queue.Full):
                        pass

            # 限速读取：避免以源帧率（25 FPS）全量解码，具体收益见 _reader_interval
            self._pace_reader(camera_id, state)

    def start_all(self):
        """启动所有已启用的摄像头"""
        with self._lock:
            for camera_id, state in self._cameras.items():
                if state.config.enabled:
                    self.start_camera(camera_id)
    
    def stop_all(self):
        """停止所有摄像头"""
        self.decode_scheduler.stop()
        with self._lock:
            camera_ids = list(self._cameras.keys())
        for camera_id in camera_ids:
            self.stop_camera(camera_id)
    
    def get_frame(self, camera_id: str, allow_paused: bool = True) -> Optional[np.ndarray]:
        """获取指定摄像头的当前帧。"""
        with self._lock:
            if camera_id not in self._cameras:
                return None

            state = self._cameras[camera_id]
            with state.lock:
                return state.current_frame.copy() if state.current_frame is not None else None

    def get_frame_seq(self, camera_id: str) -> int:
        """当前帧序号（解码线程每写一帧 +1），无此摄像头返回 -1"""
        with self._lock:
            state = self._cameras.get(camera_id)
        if state is None:
            return -1
        with state.lock:
            return state.frame_seq

    def get_latest_frame(self, camera_id: str) -> Optional[np.ndarray]:
        """获取指定摄像头的最新帧"""
        return self.get_frame(camera_id, allow_paused=True)

    def set_main_camera(self, camera_id: Optional[str]) -> bool:
        """设置主画面摄像头"""
        with self._lock:
            if camera_id is not None and camera_id not in self._cameras:
                logger.warning(f"Cannot set main camera {camera_id}: not found")
                self._main_camera_id = None
                self.decode_scheduler.set_main_camera(None)
                return False

            self._main_camera_id = camera_id
            self.decode_scheduler.set_main_camera(camera_id)
            logger.info(f"Main camera set to {camera_id}")
            return True

    def get_main_camera(self) -> Optional[str]:
        """获取当前主画面摄像头 ID"""
        with self._lock:
            return self._main_camera_id

    def add_detection_frame(
        self,
        camera_id: str,
        dtype: str,
        timestamp: float,
        jpeg_bytes: bytes,
        maxlen: int,
    ) -> None:
        with self._lock:
            if camera_id not in self._cameras:
                return
            state = self._cameras[camera_id]
            with state.lock:
                existing = state.detection_frames.get(dtype)
                if existing is None or existing.maxlen != maxlen:
                    existing = deque(maxlen=maxlen)
                    state.detection_frames[dtype] = existing
                existing.append((timestamp, jpeg_bytes))

    def clear_detection_frames(self, camera_id: str, dtype: str) -> None:
        with self._lock:
            if camera_id not in self._cameras:
                return
            state = self._cameras[camera_id]
            with state.lock:
                if dtype in state.detection_frames:
                    state.detection_frames[dtype].clear()

    def get_detection_frames(self, camera_id: str, dtype: str) -> List[Tuple[float, bytes]]:
        with self._lock:
            if camera_id not in self._cameras:
                return []
            state = self._cameras[camera_id]
            with state.lock:
                return list(state.detection_frames.get(dtype, []))

    def clear_all_detection_frames(self, camera_id: str) -> None:
        with self._lock:
            if camera_id not in self._cameras:
                return
            state = self._cameras[camera_id]
            with state.lock:
                state.detection_frames.clear()

    def get_all_frames(self) -> Dict[str, np.ndarray]:
        """获取所有摄像头的当前帧"""
        frames = {}
        with self._lock:
            for camera_id, state in self._cameras.items():
                if state.status == CameraStatus.CONNECTED:
                    with state.lock:
                        if state.current_frame is not None:
                            frames[camera_id] = state.current_frame.copy()
        return frames
    
    def get_camera_status(self, camera_id: str) -> Optional[dict]:
        """获取摄像头状态信息"""
        with self._lock:
            if camera_id not in self._cameras:
                return None

            state = self._cameras[camera_id]
            # 判断解码后端
            decoder_backend = "cpu"
            if state.cap is not None:
                if hasattr(state.cap, "backend"):
                    decoder_backend = state.cap.backend
                elif hasattr(state.cap, "isOpened"):
                    decoder_backend = "cpu"

            # 状态修正：cap 已打开但还没读到第一帧时，实际仍是连接中
            actual_status = state.status.value
            if state.local_decode_suspended:
                # 远端托管的相机主机不本地解码，连接状态由 worker 侧维护；
                # 不再用本地帧做「连接中」修正，否则重启后永远显示 connecting
                actual_status = CameraStatus.CONNECTED.value
            elif state.status == CameraStatus.CONNECTED and state.current_frame is None:
                actual_status = CameraStatus.CONNECTING.value

            online, last_ago = _compute_camera_online(state)

            return {
                "camera_id": camera_id,
                "name": state.config.name,
                "source": state.config.source,
                "status": actual_status,
                "enabled": state.config.enabled,
                "width": state.config.width,
                "height": state.config.height,
                "fps": state.get_avg_fps(),
                "frame_count": state.frame_count,
                "error_count": state.error_count,
                "reconnect_attempts": state.reconnect_attempts,
                "decoder_backend": decoder_backend,
                "local_decode": not state.local_decode_suspended,
                "online": online,
                "last_frame_ago": (None if last_ago is None else round(last_ago, 2)),
            }
    
    def get_all_status(self) -> List[dict]:
        """获取所有摄像头状态"""
        with self._lock:
            return [
                self.get_camera_status(camera_id)
                for camera_id in self._cameras.keys()
            ]
    
    def set_frame_callback(self, callback: Callable[[str, np.ndarray], None]):
        """设置全局帧回调函数"""
        self._global_frame_callback = callback

    def set_camera_source(self, camera_id: str, source: str, source_type: str = "auto") -> bool:
        """动态切换视频源"""
        with self._lock:
            if camera_id not in self._cameras:
                return False
            state = self._cameras[camera_id]
            was_running = state.running
            # 标记过渡期：协调线程在这段时间内不要重新启动本地解码
            state.transition_until = time.time() + 5.0

        # 在锁外停止摄像头，避免 stop_camera 的 join 与旧线程抢锁
        self.stop_camera(camera_id)

        with self._lock:
            if camera_id not in self._cameras:
                return False
            state = self._cameras[camera_id]
            state.config.source = source
            state.config.source_type = source_type
            logger.info(f"Camera {camera_id} source switched to {source} (type={source_type})")

        if was_running:
            self.start_camera(camera_id)
        with self._lock:
            if camera_id in self._cameras:
                self._cameras[camera_id].transition_until = 0.0
        return True

    def get_camera_ids(self) -> List[str]:
        """获取所有摄像头ID列表"""
        with self._lock:
            return list(self._cameras.keys())

    def get_camera_ids_with_type(self, dtype: str, enabled_only: bool = False) -> List[str]:
        """获取配置了指定检测类型的摄像头 ID 列表

        enabled_only=True: 只返回启用该类型的摄像头
        enabled_only=False: 返回所有配置了该类型的摄像头（无论是否启用）
        """
        matched = []
        with self._lock:
            for camera_id, state in self._cameras.items():
                detection_types = state.config.detection_types
                if detection_types and dtype in detection_types:
                    if enabled_only and not detection_types[dtype].get("enabled", False):
                        continue
                    matched.append(camera_id)
        return matched

    def remove_type_from_all_cameras(self, dtype: str) -> None:
        """从所有摄像头配置中移除指定检测类型（用于算法删除前清理禁用引用）"""
        with self._lock:
            for state in self._cameras.values():
                detection_types = state.config.detection_types
                if detection_types and dtype in detection_types:
                    del detection_types[dtype]

    def start_recording(self, camera_id: str, output_dir: Optional[str] = None) -> Optional[str]:
        """开始录制原始视频帧，返回高清录制文件路径。
        同时生成一份 640px 限制的 VP8 预览视频，供浏览器直接播放。"""
        with self._lock:
            if camera_id not in self._cameras:
                return None
            state = self._cameras[camera_id]

        if state.recording:
            return state.record_path

        # 默认输出目录
        if output_dir is None:
            output_dir = os.path.join(os.getcwd(), "data", "recordings")
        os.makedirs(output_dir, exist_ok=True)
        preview_dir = os.path.join(output_dir, "previews")
        os.makedirs(preview_dir, exist_ok=True)

        timestamp = time.strftime("%Y%m%d_%H%M%S")

        # 获取当前 cap 的分辨率与帧率
        cap = state.cap
        if cap is None or not cap.isOpened():
            logger.warning(f"Camera {camera_id} not connected, cannot start recording")
            return None

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 25.0

        # ---- 高清轨道：mp4v + 原始分辨率（存档/下载） ----
        record_path = os.path.join(output_dir, f"{camera_id}_{timestamp}.mp4")
        hd_fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        hd_writer = cv2.VideoWriter(record_path, hd_fourcc, fps, (w, h))
        if not hd_writer.isOpened():
            logger.error(f"Failed to open HD VideoWriter for {record_path}")
            return None

        # ---- 预览轨道：VP8 + 最长边 640（浏览器播放） ----
        max_edge = max(w, h)
        if max_edge > 640:
            scale = 640 / max_edge
            pw = int(w * scale) // 2 * 2
            ph = int(h * scale) // 2 * 2
        else:
            pw, ph = w, h
        preview_path = os.path.join(preview_dir, f"{camera_id}_{timestamp}.webm")
        sd_fourcc = cv2.VideoWriter_fourcc(*"VP80")
        sd_writer = cv2.VideoWriter(preview_path, sd_fourcc, fps, (pw, ph))
        if not sd_writer.isOpened():
            logger.error(f"Failed to open preview VideoWriter for {preview_path}, falling back to HD only")
            sd_writer = None

        # 创建帧队列和后台写入线程（限制容量，避免高分辨率录制时内存暴涨）
        hd_queue: queue.Queue = queue.Queue(maxsize=15)
        sd_queue: queue.Queue = queue.Queue(maxsize=15)

        def _hd_writer_loop():
            dropped = 0
            written = 0
            try:
                while True:
                    try:
                        item = hd_queue.get(timeout=0.5)
                    except queue.Empty:
                        if not state.recording:
                            break
                        continue
                    if item is None:
                        break
                    try:
                        hd_writer.write(item)
                        written += 1
                    except Exception as e:
                        logger.error(f"Camera {camera_id} HD write error: {e}")
                        dropped += 1
            finally:
                try:
                    hd_writer.release()
                except Exception:
                    pass
                logger.info(f"Camera {camera_id} HD writer done: written={written}")

        def _sd_writer_loop():
            dropped = 0
            written = 0
            try:
                while True:
                    try:
                        item = sd_queue.get(timeout=0.5)
                    except queue.Empty:
                        if not state.recording:
                            break
                        continue
                    if item is None:
                        break
                    try:
                        if sd_writer is not None:
                            # 动态缩放到预览分辨率
                            if item.shape[1] != pw or item.shape[0] != ph:
                                item = cv2.resize(item, (pw, ph))
                            sd_writer.write(item)
                            written += 1
                    except Exception as e:
                        logger.error(f"Camera {camera_id} preview write error: {e}")
                        dropped += 1
            finally:
                if sd_writer is not None:
                    try:
                        sd_writer.release()
                    except Exception:
                        pass
                logger.info(f"Camera {camera_id} preview writer done: written={written}")

        hd_thread = threading.Thread(target=_hd_writer_loop, name=f"rec-hd-{camera_id}", daemon=True)
        sd_thread = threading.Thread(target=_sd_writer_loop, name=f"rec-sd-{camera_id}", daemon=True)

        with state.record_lock:
            state.recording = True
            state.record_writer = hd_writer
            state.record_path = record_path
            state.record_queue = hd_queue
            state.record_thread = hd_thread
            state.record_preview_writer = sd_writer
            state.record_preview_path = preview_path
            state.record_preview_queue = sd_queue
            state.record_preview_thread = sd_thread

        hd_thread.start()
        sd_thread.start()
        logger.info(f"Camera {camera_id} recording started: HD={record_path} ({w}x{h}), Preview={preview_path} ({pw}x{ph})")
        return record_path

    def stop_recording(self, camera_id: str) -> Optional[str]:
        """停止录制，返回录制文件路径。不阻塞等待后台线程，避免卡住事件循环。"""
        with self._lock:
            if camera_id not in self._cameras:
                return None
            state = self._cameras[camera_id]

        if not state.recording:
            return None

        with state.record_lock:
            path = state.record_path
            frame_queue = state.record_queue
            writer_thread = state.record_thread
            preview_queue = state.record_preview_queue
            preview_thread = state.record_preview_thread
            state.recording = False
            state.record_writer = None
            state.record_path = None
            state.record_queue = None
            state.record_thread = None
            state.record_preview_writer = None
            state.record_preview_path = None
            state.record_preview_queue = None
            state.record_preview_thread = None

        # 发送停止信号，后台线程自行完成写入和释放
        if frame_queue is not None:
            try:
                frame_queue.put_nowait(None)
            except queue.Full:
                pass
        if preview_queue is not None:
            try:
                preview_queue.put_nowait(None)
            except queue.Full:
                pass
        # 极短超时：给已空队列的快速收尾一个同步窗口，不阻塞主循环
        if writer_thread is not None and writer_thread.is_alive():
            writer_thread.join(timeout=0.2)
        if preview_thread is not None and preview_thread.is_alive():
            preview_thread.join(timeout=0.2)

        logger.info(f"Camera {camera_id} recording stopped: {path}")
        return path

    def get_recording_status(self, camera_id: str) -> Optional[dict]:
        """获取录制状态"""
        with self._lock:
            if camera_id not in self._cameras:
                return None
            state = self._cameras[camera_id]
        return {
            "recording": state.recording,
            "record_path": state.record_path,
        }

    def _open_capture(self, camera_id: str):
        """打开视频源并初始化 cap"""
        with self._lock:
            if camera_id not in self._cameras:
                return
            state = self._cameras[camera_id]
            state.status = CameraStatus.CONNECTING

        source = state.config.source
        if source.isdigit():
            source = int(source)

        source_str = str(source)
        is_network = source_str.startswith(("http://", "https://", "rtsp://"))
        is_rtsp = source_str.startswith("rtsp://")
        is_localhost = "localhost" in source_str or "127.0.0.1" in source_str
        cap = None

        # RTSP 流优先尝试 GPU 硬件解码
        if is_rtsp and gpu_decoder.gpu_available():
            gpu_reader = gpu_decoder.GPUVideoReader(str(source))
            if gpu_reader.start():
                cap = gpu_reader
                logger.info(f"Camera {camera_id} using GPU decoder")

        # 回退到 OpenCV CPU 解码：网络流强制用 FFMPEG，本地摄像头可回退
        # 注：localhost 的 MJPEG 流用 CAP_ANY 自动选择后端（MSMF/DirectShow 对 MJPEG 支持更好）
        # 网络流先用 HTTP GET 预检测（连接 3s / 首字节 20s），避免 VideoCapture() 内部的长时间阻塞
        if cap is None:
            if is_network and source_str.startswith(("http://", "https://")):
                import requests
                try:
                    resp = requests.get(source_str, stream=True, timeout=(3.05, 20.0))
                    resp.close()
                except requests.exceptions.Timeout:
                    # 按需起播的源（ZLM 等）首帧要十几秒：超时只能说明"通但慢"，
                    # 这里放行，交给 VideoCapture 自己的 open/read 超时去等首帧。
                    logger.info(f"Camera {camera_id} source slow to first byte, opening anyway")
                except Exception as e:
                    raise RuntimeError(f"Failed to reach video source: {source_str} ({e})")

            if is_localhost:
                cap = cv2.VideoCapture(source)  # CAP_ANY，让 OpenCV 自动选择
            else:
                cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if not cap.isOpened() and not is_network:
                cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {source}")

        cap.set(cv2.CAP_PROP_BUFFERSIZE, state.config.buffer_size)
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 8000)
        if state.config.width is not None and state.config.height is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, state.config.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, state.config.height)
        cap.set(cv2.CAP_PROP_FPS, state.config.fps)

        with self._lock:
            state.cap = cap
            state.status = CameraStatus.CONNECTED
            state.reconnect_attempts = 0
            state.next_reopen_time = 0

        logger.info(f"Camera {camera_id} connected")

    def _reopen_capture(self, camera_id: str):
        """重新打开视频源（指数退避节奏，stop 后放弃）

        退避通过 state.next_reopen_time 时间戳实现，不在线程内 sleep，
        reader 循环在 cap=None 时按该时间戳决定是否发起下次重连。
        """
        with self._lock:
            if camera_id not in self._cameras:
                return
            state = self._cameras[camera_id]
            # 竞态防护：stop/set_camera_source 后旧 reader 线程的 reopen 直接放弃
            if not state.running:
                return
            state.status = CameraStatus.RECONNECTING
            state.reconnect_attempts += 1
            # 指数退避：1s→2s→4s→…→30s 封顶（连接成功后 attempts 重置）
            # 指数先封顶再求幂，避免 attempts 累积过大时 2**N 溢出炸死 reader 线程
            backoff = min(30.0, 2.0 ** min(state.reconnect_attempts - 1, 5))
            state.next_reopen_time = time.time() + backoff

            max_attempts = state.config.max_reconnect_attempts
            if max_attempts > 0 and state.reconnect_attempts > max_attempts:
                logger.error(f"Camera {camera_id} max reconnect attempts reached")
                state.status = CameraStatus.ERROR
                state.running = False
                # reader 线程发现 running=False 后会自行退出；这里不调用 _stop_reader_thread，
                # 避免在 reader 线程内 join 自身导致死锁
                if state.cap:
                    try:
                        state.cap.release()
                    except Exception:
                        pass
                    state.cap = None
                return

            if state.cap:
                try:
                    state.cap.release()
                except Exception:
                    pass
                state.cap = None

        try:
            self._open_capture(camera_id)
        except Exception as e:
            logger.error(
                f"Camera {camera_id} reopen failed: {e}", exc_info=True
            )
        else:
            logger.info(
                f"Camera {camera_id} reopened successfully "
                f"(source={getattr(state.config, 'source', '')})"
            )


class CameraConfigLoader:
    """摄像头配置加载器"""
    
    @staticmethod
    def from_env() -> List[CameraConfig]:
        """从环境变量加载摄像头配置"""
        import os
        configs = []
        
        # 解析 CAMERAS 环境变量 (格式: id:source:id2:source2...)
        cameras_env = os.getenv("CAMERAS", "")
        if cameras_env:
            parts = cameras_env.split(":")
            for i in range(0, len(parts), 2):
                if i + 1 < len(parts):
                    camera_id = parts[i]
                    source = parts[i + 1]
                    configs.append(CameraConfig(
                        camera_id=camera_id,
                        source=source,
                        name=f"Camera {camera_id}",
                        enabled=True
                    ))
        
        # 如果没有配置，使用默认摄像头
        if not configs:
            video_source = os.getenv("VIDEO_SOURCE", "0")
            configs.append(CameraConfig(
                camera_id="cam_0",
                source=video_source,
                name="Default Camera",
                enabled=True
            ))
        
        return configs
    
    @staticmethod
    def from_dict(data: List[dict]) -> List[CameraConfig]:
        """从字典列表加载配置"""
        configs = []
        for item in data:
            roi = item.get("detection_roi")
            if roi:
                roi = [int(x) for x in roi]

            configs.append(CameraConfig(
                camera_id=item["camera_id"],
                source=item["source"],
                name=item.get("name", ""),
                enabled=item.get("enabled", True),
                width=item.get("width", 640),
                height=item.get("height", 480),
                fps=item.get("fps", 15),
                source_type=item.get("source_type", "auto"),
                detection_enabled=item.get("detection_enabled", True),
                detection_types=item.get("algorithms", item.get("detection_types")),
                detection_roi=roi,
            ))
        return configs
