"""事件循环守护（LoopGuard）单元测试。

不依赖 main_multi / torch，可在任意平台运行。
"""

import os
import threading
import time

from backend.loop_guard import LoopGuard, heartbeat_loop, install_faulthandler


class _Recorder:
    def __init__(self):
        self.codes = []
        self.event = threading.Event()

    def __call__(self, code):
        self.codes.append(code)
        self.event.set()


def test_beat_updates_lag():
    guard = LoopGuard(stall_seconds=100, grace_seconds=0)
    guard.beat()
    assert guard.lag() < 1.0


def test_grace_period_prevents_trip():
    guard = LoopGuard(stall_seconds=0.01, grace_seconds=60)
    time.sleep(0.05)
    assert guard.should_trip() is False


def test_trip_when_heartbeat_missing():
    rec = _Recorder()
    guard = LoopGuard(
        stall_seconds=0.05,
        check_interval=0.01,
        grace_seconds=0,
        exit_func=rec,
    )
    guard.start()
    try:
        assert rec.event.wait(2.0), "watchdog should have tripped"
        assert guard.tripped is True
        assert rec.codes == [1]
    finally:
        guard.stop()


def test_no_trip_while_beating():
    rec = _Recorder()
    guard = LoopGuard(
        stall_seconds=0.3,
        check_interval=0.01,
        grace_seconds=0,
        exit_func=rec,
    )
    guard.start()
    stop = threading.Event()

    def beat_forever():
        while not stop.is_set():
            guard.beat()
            time.sleep(0.02)

    beater = threading.Thread(target=beat_forever, daemon=True)
    beater.start()
    try:
        time.sleep(0.6)
        assert guard.tripped is False
        assert rec.codes == []
    finally:
        stop.set()
        beater.join(timeout=1)
        guard.stop()


def test_stop_ends_watchdog_thread():
    guard = LoopGuard(stall_seconds=1000, grace_seconds=1000)
    guard.start()
    assert guard._thread is not None and guard._thread.is_alive()
    guard.stop()
    assert not guard._thread.is_alive()


def test_install_faulthandler_does_not_raise(tmp_path):
    path = install_faulthandler(dump_dir=str(tmp_path))
    if hasattr(os, "kill") and hasattr(__import__("signal"), "SIGUSR1"):
        assert path is not None
        assert os.path.exists(path)
    else:
        assert path is None