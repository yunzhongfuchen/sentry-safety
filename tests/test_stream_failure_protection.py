"""流故障防护修复测试：reopen 退避、竞态防护、主画面切换节流"""
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from backend.camera_manager import CameraManager, CameraConfig
from backend import main_multi


class TestReopenBackoff:
    """_reopen_capture 指数退避（通过 next_reopen_time 时间戳实现）"""

    def _make_manager(self):
        cm = CameraManager()
        cm.register_camera(CameraConfig(camera_id="cam_01", source="0"))
        state = cm._cameras["cam_01"]
        state.running = True
        state.cap = MagicMock()
        return cm, state

    def test_reopen_sets_next_time_with_exponential_backoff(self):
        """连续 reopen 的 next_reopen_time 间隔应为 1s→2s→4s"""
        cm, state = self._make_manager()
        intervals = []
        with patch.object(cm, "_open_capture"):
            for _ in range(3):
                before = time.time()
                cm._reopen_capture("cam_01")
                intervals.append(state.next_reopen_time - before)
        assert intervals[0] == pytest.approx(1.0, abs=0.1)
        assert intervals[1] == pytest.approx(2.0, abs=0.1)
        assert intervals[2] == pytest.approx(4.0, abs=0.1)

    def test_reopen_backoff_capped_at_30s(self):
        """退避上限 30s"""
        cm, state = self._make_manager()
        state.reconnect_attempts = 10
        with patch.object(cm, "_open_capture"):
            before = time.time()
            cm._reopen_capture("cam_01")
        assert state.next_reopen_time - before == pytest.approx(30.0, abs=0.1)

    def test_reopen_backoff_no_overflow_on_huge_attempts(self):
        """reconnect_attempts 累积到 1024+ 时退避计算不得溢出（修复 OverflowError 炸死 reader 线程）"""
        cm, state = self._make_manager()
        state.reconnect_attempts = 1024
        with patch.object(cm, "_open_capture"):
            before = time.time()
            cm._reopen_capture("cam_01")  # 旧代码此处抛 OverflowError: 2.0**1024
        assert state.reconnect_attempts == 1025
        assert state.next_reopen_time - before == pytest.approx(30.0, abs=0.1)

    def test_reader_loop_survives_unexpected_exception(self):
        """reader 线程遇到意外异常时不死亡，按重启节奏继续运行"""
        cm, state = self._make_manager()
        state.cap = None
        state.next_reopen_time = 0  # 立即触发重连

        with patch.object(
            cm, "_reopen_capture", side_effect=OverflowError("Result too large")
        ):
            t = threading.Thread(target=cm._reader_loop, args=("cam_01",), daemon=True)
            t.start()
            time.sleep(0.3)  # 已崩溃过一次并被外层捕获
            assert t.is_alive()  # 线程仍然存活
            state.reader_stop.set()
            t.join(timeout=2.0)
        assert not t.is_alive()

    def test_open_capture_resets_reopen_schedule(self):
        """连接成功后 reconnect_attempts 与 next_reopen_time 均重置"""
        cm, state = self._make_manager()
        state.reconnect_attempts = 5
        state.next_reopen_time = time.time() + 30

        class FakeCap:
            def isOpened(self):
                return True
            def set(self, *args, **kwargs):
                pass

        with patch("backend.camera_manager.cv2.VideoCapture", return_value=FakeCap()):
            cm._open_capture("cam_01")

        assert state.reconnect_attempts == 0
        assert state.next_reopen_time == 0


class TestReopenRaceGuard:
    """stop 之后旧 reader 线程的 reopen 必须放弃"""

    def test_reopen_skipped_when_not_running(self):
        cm = CameraManager()
        cm.register_camera(CameraConfig(camera_id="cam_01", source="0"))
        state = cm._cameras["cam_01"]
        state.running = False  # 已停止
        state.cap = MagicMock()
        attempts_before = state.reconnect_attempts

        with patch.object(cm, "_open_capture") as mock_open:
            cm._reopen_capture("cam_01")

        mock_open.assert_not_called()
        assert state.reconnect_attempts == attempts_before  # 未递增，说明直接返回
        state.cap.release.assert_not_called()  # 不应 release

    def test_reader_respects_next_reopen_time(self):
        """reader 循环在 cap=None 时只在到达 next_reopen_time 后才触发重连"""
        cm = CameraManager()
        cm.register_camera(CameraConfig(camera_id="cam_01", source="0"))
        state = cm._cameras["cam_01"]
        state.running = True
        state.cap = None
        state.next_reopen_time = time.time() + 60  # 远在未来

        with patch.object(cm, "_reopen_capture") as mock_reopen:
            # 手动跑一轮 reader 循环逻辑（通过短暂启动线程后停止）
            t = threading.Thread(target=cm._reader_loop, args=("cam_01",), daemon=True)
            t.start()
            time.sleep(0.1)
            state.reader_stop.set()
            t.join(timeout=1.0)

        mock_reopen.assert_not_called()


class TestMainCameraThrottle:
    """set_main_camera 500ms 节流"""

    def setup_method(self):
        # 每个测试前重置节流状态
        with main_multi._main_switch_lock:
            if main_multi._main_switch_timer is not None:
                main_multi._main_switch_timer.cancel()
                main_multi._main_switch_timer = None
            main_multi._main_switch_pending = main_multi._MAIN_SWITCH_UNSET

    def teardown_method(self):
        self.setup_method()

    def test_first_switch_executes_immediately(self):
        with patch.object(main_multi, "_do_set_main_camera") as mock_do:
            main_multi.set_main_camera("cam_01")
        mock_do.assert_called_once_with("cam_01")

    def test_rapid_switches_coalesce_to_latest(self):
        """节流窗口内连续切换只保留最新目标"""
        with patch.object(main_multi, "_do_set_main_camera") as mock_do:
            main_multi.set_main_camera("cam_01")  # 立即执行
            main_multi.set_main_camera("cam_02")  # pending
            main_multi.set_main_camera("cam_03")  # pending（覆盖 cam_02）
            assert mock_do.call_count == 1
            # 触发节流窗口结束
            main_multi._end_main_switch_throttle()
            assert mock_do.call_count == 2
            mock_do.assert_called_with("cam_03")

    def test_pending_none_switch_not_lost(self):
        """pending 目标为 None（取消主画面）也应被保留执行"""
        with patch.object(main_multi, "_do_set_main_camera") as mock_do:
            main_multi.set_main_camera("cam_01")
            main_multi.set_main_camera(None)
            main_multi._end_main_switch_throttle()
            assert mock_do.call_count == 2
            assert mock_do.call_args_list[1].args[0] is None
