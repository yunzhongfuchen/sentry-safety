"""事件循环守护（Loop Guard）。

用途：防止进程进入"半死"状态——事件循环已经不再服务（uvicorn 停止监听、
API 无响应），但进程本身没有退出（大量非 daemon 线程池线程把它吊住），
于是 systemd 的 Restart=always 也无法察觉。

做法：
  * 事件循环里跑一个心跳协程，周期性刷新时间戳；
  * 独立看门狗线程监测该时间戳，超过阈值没有心跳就 dump 全线程栈并强制
    退出进程（默认 os._exit），交由 systemd 重新拉起；
  * 同时启用 faulthandler：致命错误自动 dump，并注册 SIGUSR1 手动抓栈。

阈值/宽限期可用环境变量覆盖：SENTRY_LOOP_STALL_SECONDS、SENTRY_LOOP_GRACE_SECONDS。
退出动作与时间源均可注入，便于单测。
"""

import asyncio
import faulthandler
import logging
import os
import signal
import sys
import tempfile
import threading
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

DEFAULT_STALL_SECONDS = 120.0
DEFAULT_CHECK_INTERVAL = 5.0
DEFAULT_GRACE_SECONDS = 180.0


def _default_dump_dir() -> str:
    return os.environ.get("SENTRY_DUMP_DIR") or tempfile.gettempdir()


def install_faulthandler(dump_dir: Optional[str] = None) -> Optional[str]:
    """启用 faulthandler。

    - enable()：段错误等致命错误时自动打印栈；
    - register(SIGUSR1)：手动 kill -USR1 <pid> 抓所有线程栈（Windows 无此信号）。

    返回 SIGUSR1 dump 文件路径（未注册则为 None）。
    """
    try:
        faulthandler.enable()
    except Exception as e:  # pragma: no cover - 平台相关
        logger.warning(f"faulthandler.enable failed: {e}")

    if not hasattr(signal, "SIGUSR1"):
        return None

    dump_dir = dump_dir or _default_dump_dir()
    try:
        os.makedirs(dump_dir, exist_ok=True)
        path = os.path.join(dump_dir, "sentry-faulthandler.log")
        # 句柄常开，供信号处理使用
        fh = open(path, "a", buffering=1)
        faulthandler.register(signal.SIGUSR1, file=fh, all_threads=True, chain=False)
        return path
    except Exception as e:  # pragma: no cover - 平台相关
        logger.warning(f"faulthandler SIGUSR1 register failed: {e}")
        return None


class LoopGuard:
    """心跳 + 看门狗，监测事件循环是否停滞。"""

    def __init__(
        self,
        stall_seconds: float = DEFAULT_STALL_SECONDS,
        check_interval: float = DEFAULT_CHECK_INTERVAL,
        grace_seconds: float = DEFAULT_GRACE_SECONDS,
        exit_func: Optional[Callable[[int], None]] = None,
        dump_dir: Optional[str] = None,
        time_func: Callable[[], float] = time.time,
    ):
        self.stall_seconds = float(stall_seconds)
        self.check_interval = float(check_interval)
        self.grace_seconds = float(grace_seconds)
        self._exit_func = exit_func or os._exit
        self._dump_dir = dump_dir or _default_dump_dir()
        self._time = time_func
        self._lock = threading.Lock()
        self._started_at = self._time()
        self._last_beat = self._started_at
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.tripped = False

    def beat(self) -> None:
        """刷新心跳（由事件循环中的心跳协程调用）。"""
        with self._lock:
            self._last_beat = self._time()

    def lag(self) -> float:
        with self._lock:
            return self._time() - self._last_beat

    def should_trip(self) -> bool:
        now = self._time()
        if now - self._started_at < self.grace_seconds:
            return False
        return self.lag() > self.stall_seconds

    def _dump_stacks(self) -> None:
        try:
            os.makedirs(self._dump_dir, exist_ok=True)
            path = os.path.join(self._dump_dir, "sentry-loop-stall.log")
            with open(path, "a") as fh:
                fh.write(
                    f"\n===== loop stall {time.strftime('%Y-%m-%d %H:%M:%S')} "
                    f"(lag={self.lag():.1f}s > {self.stall_seconds:.1f}s) =====\n"
                )
                faulthandler.dump_traceback(file=fh, all_threads=True)
        except Exception as e:  # pragma: no cover
            logger.error(f"loop stall dump failed: {e}")

    def _watch(self) -> None:
        while not self._stop.wait(self.check_interval):
            if self.should_trip():
                self.tripped = True
                logger.error(
                    "Event loop stalled for %.1fs (> %.1fs); forcing process exit "
                    "so the supervisor can restart it",
                    self.lag(),
                    self.stall_seconds,
                )
                self._dump_stacks()
                try:
                    sys.stderr.flush()
                except Exception:
                    pass
                self._exit_func(1)
                return

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._watch, daemon=True, name="loop-guard"
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


async def heartbeat_loop(guard: LoopGuard, interval: float = 1.0) -> None:
    """在事件循环中运行的心跳协程；循环一旦停滞就不再刷新时间戳。"""
    while True:
        guard.beat()
        await asyncio.sleep(interval)