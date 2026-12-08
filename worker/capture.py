"""相机采集：每相机一个线程维护"最新帧 + 递增序号"，断流自动重连。"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional, Tuple

# RTSP 默认走 TCP：节点上 UDP 丢包会导致 H.264 解码失败/反复重连（与主机侧 camera_manager 一致）
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

logger = logging.getLogger(__name__)


def _default_cv2():
    import cv2  # 节点上来自 sophon-opencv
    return cv2


class CameraCapture:
    """只保留最新帧（慢消费者不会积压），seq 单调递增用于帧去重/变更检测。"""

    def __init__(self, camera_id: str, source: str, cv2_module=None,
                 reconnect_min: float = 1.0, reconnect_max: float = 30.0,
                 open_timeout_ms: int = 5000, read_stale_s: float = 20.0):
        self.camera_id = camera_id
        self.source = source
        self._cv2 = cv2_module or _default_cv2()
        self._reconnect_min = float(reconnect_min)
        self._reconnect_max = float(reconnect_max)
        self._open_timeout_ms = int(open_timeout_ms)
        # 读超时看门狗阈值：超过这么久没有新帧就强制释放连接重连。
        # cap.read() 在上游停推时会永久阻塞（不报错也不返回），没有看门狗线程就再也醒不过来。
        self._read_stale_s = max(1.0, float(read_stale_s))
        self._lock = threading.Lock()
        self._latest = None
        self._latest_ts = 0.0
        self._seq = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._watchdog: Optional[threading.Thread] = None
        self._cap = None
        self._activity_ts = 0.0
        self._connected = False

    # -- 生命周期 -------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=f"cap-{self.camera_id}", daemon=True)
        self._thread.start()
        self._watchdog = threading.Thread(target=self._watch_stale, name=f"cap-wd-{self.camera_id}", daemon=True)
        self._watchdog.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._running = False
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)
        self._thread = None
        self._watchdog = None
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    # -- 读取 -----------------------------------------------------------
    def latest(self) -> Tuple[Optional["object"], int]:
        with self._lock:
            return self._latest, self._seq

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def last_frame_age_s(self) -> Optional[float]:
        """最近一帧的年龄（秒）；还没有任何帧时返回 None。"""
        with self._lock:
            if self._latest is None:
                return None
            return time.time() - self._latest_ts

    # -- 内部 -----------------------------------------------------------
    def _open(self):
        cv2 = self._cv2
        if isinstance(self.source, int) or (isinstance(self.source, str) and self.source.isdigit()):
            cap = cv2.VideoCapture(int(self.source))
        else:
            cap = cv2.VideoCapture(self.source)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        # 后端支持时让底层自己超时，配合看门狗形成双保险
        for name, value in (("CAP_PROP_OPEN_TIMEOUT_MSEC", self._open_timeout_ms),
                            ("CAP_PROP_READ_TIMEOUT_MSEC", int(self._read_stale_s * 1000))):
            prop = getattr(cv2, name, None)
            if prop is None:
                continue
            try:
                cap.set(prop, value)
            except Exception:
                pass
        return cap

    def _loop(self) -> None:
        delay = self._reconnect_min
        while self._running:
            cap = None
            try:
                cap = self._open()
                ok = bool(cap.isOpened()) if hasattr(cap, "isOpened") else True
                if not ok:
                    raise RuntimeError(f"打开失败: {self.source}")
                with self._lock:
                    self._connected = True
                delay = self._reconnect_min
                logger.info("相机已连接: %s (%s)", self.camera_id, self.source)
                self._cap = cap
                self._activity_ts = time.time()
                while self._running:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        raise RuntimeError("读帧失败/流中断")
                    with self._lock:
                        self._latest = frame
                        self._latest_ts = time.time()
                        self._activity_ts = time.time()
                        self._seq += 1
            except Exception as e:
                if self._running:
                    logger.warning("相机 %s 采集异常(%s)，%.1fs 后重连", self.camera_id, e, delay)
            finally:
                with self._lock:
                    self._connected = False
                if self._cap is cap:
                    self._cap = None
                try:
                    if cap is not None:
                        cap.release()
                except Exception:
                    pass
            if not self._running:
                break
            slept = 0.0
            while self._running and slept < delay:
                time.sleep(min(0.2, delay - slept))
                slept += 0.2
            delay = min(self._reconnect_max, max(self._reconnect_min, delay * 2))

    def _watch_stale(self) -> None:
        """看门狗：长时间没有新帧就释放 cap，把阻塞在 read() 的采集线程踹回重连分支。"""
        tick = min(1.0, self._read_stale_s / 4.0)
        while self._running:
            time.sleep(tick)
            cap = self._cap
            if cap is None or not self._running:
                continue
            age = time.time() - self._activity_ts
            if age <= self._read_stale_s:
                continue
            logger.warning("相机 %s 已 %.0fs 无新帧，释放连接触发重连", self.camera_id, age)
            try:
                cap.release()
            except Exception:
                pass



class OnDemandCapture:
    """按需采集：只在 acquire() 请求时连接源，取到帧后空闲 idle_close_s 再断开。

    与 CameraCapture 保持同一套接口（start/stop/latest/is_connected/last_frame_age_s/source），
    额外提供 acquire(timeout) —— 请求一帧“新”帧。用于主码流等带宽受限场景：
    连接只在检测窗口内建立，窗口结束即释放，避免常连占满带宽。
    """

    mode = "ondemand"

    def __init__(self, camera_id: str, source: str, cv2_module=None,
                 idle_close_s: float = 3.0, open_timeout_ms: int = 5000,
                 reconnect_min: float = 1.0, reconnect_max: float = 30.0,
                 read_interval_s: float = 1.0, catchup_budget_s: float = 0.15,
                 read_stale_s: float = 20.0):
        self.camera_id = camera_id
        self.source = source
        self._cv2 = cv2_module or _default_cv2()
        self._idle_close_s = max(0.1, float(idle_close_s))
        # 刷新节奏：连接保持期间按这个间隔“追帧 + 只解码最新一帧”
        self._read_interval_s = max(0.05, float(read_interval_s))
        self._catchup_budget_s = max(0.01, float(catchup_budget_s))
        self._reconnect_min = float(reconnect_min)
        self._reconnect_max = float(reconnect_max)
        self._open_timeout_ms = int(open_timeout_ms)
        # 与 CameraCapture 相同的读超时看门狗：grab()/read() 卡住时靠它释放连接
        self._read_stale_s = max(1.0, float(read_stale_s))
        self._lock = threading.Lock()
        self._latest = None
        self._latest_ts = 0.0
        self._seq = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._watchdog: Optional[threading.Thread] = None
        self._connected = False
        self._cap = None
        self._activity_ts = 0.0
        self._demand_until = 0.0
        self._backoff_until = 0.0
        # lazy read: only decode up to the requested frame seq (avoid full-rate idle drain)
        self._want_seq = 0

    # -- 生命周期 -------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=f"odcap-{self.camera_id}", daemon=True)
        self._thread.start()
        self._watchdog = threading.Thread(target=self._watch_stale, name=f"odcap-wd-{self.camera_id}", daemon=True)
        self._watchdog.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._running = False
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)
        self._thread = None
        self._watchdog = None
        self._close()

    def _watch_stale(self) -> None:
        """看门狗：连接保持期间长时间没有新帧就释放连接，让阻塞的 grab() 尽快返回。"""
        tick = min(1.0, self._read_stale_s / 4.0)
        while self._running:
            time.sleep(tick)
            cap = self._cap
            if cap is None or not self._running:
                continue
            age = time.time() - self._activity_ts
            if age <= self._read_stale_s:
                continue
            logger.warning("按需采集 %s 已 %.0fs 无新帧，释放连接触发重连", self.camera_id, age)
            try:
                cap.release()
            except Exception:
                pass

    # -- 读取 -----------------------------------------------------------
    def acquire(self, timeout: float = 5.0) -> Tuple[Optional["object"], int]:
        """请求一帧“比调用时更新”的帧；连接未建立时会先连接。

        每次调用都会把空闲关闭时间往后推，保证同一检测窗内的多次请求复用同一条连接。
        超时 / 不可达时返回 (None, seq)。
        """
        with self._lock:
            self._demand_until = time.time() + self._idle_close_s
            target = self._seq + 1
            self._want_seq = max(self._want_seq, target)
            backoff_until = self._backoff_until
            # 常连模式下 _latest 已按 _read_interval_s 刷新，够新就直接给，
            # 不必等 seq 推进（否则又会退化成“每次重新等一帧”）。
            fresh = (self._latest is not None
                     and (time.time() - self._latest_ts) <= max(0.5, self._read_interval_s))
            if fresh:
                return self._latest, self._seq
        # 源已知连不上（退避中）时立即返回：不空等 timeout，避免一路坏源长时间占用
        # worker 的在途推理槽，进而拖垮整个节点。
        if time.time() < backoff_until:
            with self._lock:
                return self._latest, self._seq
        deadline = time.time() + max(0.1, float(timeout))
        while time.time() < deadline:
            with self._lock:
                if self._latest is not None and self._seq >= target:
                    return self._latest, self._seq
                self._demand_until = time.time() + self._idle_close_s
                if time.time() < self._backoff_until:
                    break
            time.sleep(0.02)
        with self._lock:
            return self._latest, self._seq

    def latest(self) -> Tuple[Optional["object"], int]:
        with self._lock:
            return self._latest, self._seq

    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def last_frame_age_s(self) -> Optional[float]:
        with self._lock:
            if self._latest is None:
                return None
            return time.time() - self._latest_ts

    # -- 内部 -----------------------------------------------------------
    def _open(self):
        cv2 = self._cv2
        if isinstance(self.source, int) or (isinstance(self.source, str) and self.source.isdigit()):
            cap = cv2.VideoCapture(int(self.source))
        else:
            cap = cv2.VideoCapture(self.source)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        # 后端支持时让底层自己超时，配合看门狗形成双保险
        for name, value in (("CAP_PROP_OPEN_TIMEOUT_MSEC", self._open_timeout_ms),
                            ("CAP_PROP_READ_TIMEOUT_MSEC", int(self._read_stale_s * 1000))):
            prop = getattr(cv2, name, None)
            if prop is None:
                continue
            try:
                cap.set(prop, value)
            except Exception:
                pass
        return cap

    def _close(self) -> None:
        cap, self._cap = self._cap, None
        with self._lock:
            self._connected = False
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass

    def _grab_latest(self) -> bool:
        """追帧到队尾后只解码最新一帧。

        `cap.grab()` 只解包不解码，逐次前进；缓冲区有积压时返回很快，
        积压追平后 grab() 会阻塞等下一个包，于是按 catchup 预算退出，
        此时 retrieve() 拿到的就是刚刚那一帧（延迟 ≈ 一个帧间隔）。
        """
        cap = self._cap
        if cap is None:
            return False
        if hasattr(cap, "grab") and hasattr(cap, "retrieve"):
            deadline = time.time() + self._catchup_budget_s
            while time.time() < deadline:
                if not cap.grab():
                    return False
            try:
                ret, frame = cap.retrieve()
            except Exception:
                return False
        else:
            ret, frame = cap.read()
        if not ret or frame is None:
            return False
        with self._lock:
            self._latest = frame
            self._latest_ts = time.time()
            self._activity_ts = time.time()
            self._seq += 1
        return True

    def _sleep(self, seconds: float) -> None:
        """可被 stop() 打断的退避等待。"""
        end = time.time() + max(0.0, float(seconds))
        while self._running and time.time() < end:
            time.sleep(min(0.2, max(0.0, end - time.time())))

    def _loop(self) -> None:
        delay = self._reconnect_min
        while self._running:
            with self._lock:
                active = time.time() < self._demand_until
            if not active:
                if self._cap is not None:
                    self._close()
                time.sleep(0.05)
                continue
            if self._cap is None:
                try:
                    self._cap = self._open()
                    ok = bool(self._cap.isOpened()) if hasattr(self._cap, "isOpened") else True
                    if not ok:
                        raise RuntimeError(f"打开失败: {self.source}")
                    with self._lock:
                        self._connected = True
                        self._backoff_until = 0.0
                    delay = self._reconnect_min
                    logger.info("按需采集已连接: %s (%s)", self.camera_id, self.source)
                    self._activity_ts = time.time()
                except Exception as e:
                    self._close()
                    logger.warning("按需采集 %s 连接失败(%s)，%.1fs 后重试", self.camera_id, e, delay)
                    with self._lock:
                        self._backoff_until = time.time() + delay
                    self._sleep(delay)
                    delay = min(self._reconnect_max, delay * 2)
                    continue
            with self._lock:
                has_latest = self._latest is not None
                latest_ts = self._latest_ts
            # 连接保持期间按 _read_interval_s 刷新：追帧到队尾，只解码最新一帧。
            if has_latest and (time.time() - latest_ts) < self._read_interval_s:
                time.sleep(0.02)
                continue
            try:
                ok = self._grab_latest()
            except Exception:
                ok = False
            if not ok:
                self._close()
                with self._lock:
                    self._backoff_until = time.time() + delay
                self._sleep(delay)
                delay = min(self._reconnect_max, delay * 2)
                continue
            delay = self._reconnect_min
        self._close()

