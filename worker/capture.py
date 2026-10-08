"""相机采集：每相机一个线程维护"最新帧 + 递增序号"，断流自动重连。"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def _default_cv2():
    import cv2  # 节点上来自 sophon-opencv
    return cv2


class CameraCapture:
    """只保留最新帧（慢消费者不会积压），seq 单调递增用于帧去重/变更检测。"""

    def __init__(self, camera_id: str, source: str, cv2_module=None,
                 reconnect_min: float = 1.0, reconnect_max: float = 30.0,
                 open_timeout_ms: int = 5000):
        self.camera_id = camera_id
        self.source = source
        self._cv2 = cv2_module or _default_cv2()
        self._reconnect_min = float(reconnect_min)
        self._reconnect_max = float(reconnect_max)
        self._open_timeout_ms = int(open_timeout_ms)
        self._lock = threading.Lock()
        self._latest = None
        self._latest_ts = 0.0
        self._seq = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._connected = False

    # -- 生命周期 -------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=f"cap-{self.camera_id}", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._running = False
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)
        self._thread = None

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
                while self._running:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        raise RuntimeError("读帧失败/流中断")
                    with self._lock:
                        self._latest = frame
                        self._latest_ts = time.time()
                        self._seq += 1
            except Exception as e:
                if self._running:
                    logger.warning("相机 %s 采集异常(%s)，%.1fs 后重连", self.camera_id, e, delay)
            finally:
                with self._lock:
                    self._connected = False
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
