from unittest.mock import MagicMock, patch

import numpy as np
import time

from backend.main_multi import SelectedCameraDisplay


def test_selected_camera_display_reader_session_uses_shared_frame():
    """_reader_session 从 camera_manager.get_latest_frame 取帧，不再自建 VideoCapture。"""
    frame = np.ones((16, 16, 3), dtype=np.uint8)

    camera_manager = MagicMock()
    stream_server = MagicMock()

    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")
    display._running = True
    display._active_session_id = 1

    def stop_after_first_frame(camera_id):
        display._running = False
        return frame.copy()

    camera_manager.get_latest_frame.side_effect = stop_after_first_frame

    display._reader_session(1, "cam_01")

    camera_manager.get_latest_frame.assert_called_with("cam_01")
    assert np.array_equal(display._latest_frame, frame)


def test_selected_camera_display_switch_clears_overlay_not_frame():
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")

    old_frame = np.ones((8, 8, 3), dtype=np.uint8)
    display._latest_frame = old_frame
    display._last_detection_results = {"fire": {"boxes": [[1, 1, 2, 2]]}}
    display._overlay_expires_at = 123.0

    display.set_selected_camera("cam_02")

    assert display._selected_camera_id == "cam_02"
    # 切换时不清空帧，避免黑屏，等新 capture 有帧后再替换
    assert np.array_equal(display._latest_frame, old_frame)
    assert display._last_detection_results == {}
    assert display._overlay_expires_at == 0.0
    assert display._active_session_id == 1


def test_selected_camera_display_clears_overlay_when_all_types_disabled():
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")

    display._last_detection_results = {"fire": {"boxes": [[1, 1, 2, 2]]}}
    display._overlay_expires_at = 123.0

    display.set_display_types({"fire": False})

    assert display._last_detection_results == {}
    assert display._overlay_expires_at == 0.0


@patch("backend.main_multi.MultiDetector._annotate_frame")
def test_display_loop_reuses_detection_results_on_latest_frame(mock_annotate):
    camera_manager = MagicMock()
    state = MagicMock()
    state.config.width = 640
    state.config.height = 480
    camera_manager._cameras = {"cam_01": state}
    stream_server = MagicMock()

    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")
    raw = np.zeros((8, 8, 3), dtype=np.uint8)
    annotated = np.full((8, 8, 3), 255, dtype=np.uint8)
    detection_results = {"fire": {"boxes": [[1, 1, 2, 2]]}}

    display._selected_camera_id = "cam_01"
    display._latest_frame = raw
    display._last_detection_results = detection_results
    display._display_types = {"fire": True}
    display._running = True

    mock_annotate.return_value = annotated

    def stop_after_first_update(*args, **kwargs):
        display._running = False

    stream_server.update_frame.side_effect = stop_after_first_update

    display._display_loop()

    annotate_args = mock_annotate.call_args.args
    assert np.array_equal(annotate_args[0], raw)
    assert annotate_args[1] == detection_results
    pushed = stream_server.update_frame.call_args.args[1]
    assert np.array_equal(pushed, annotated)


@patch("backend.main_multi.MultiDetector._annotate_frame")
def test_display_loop_uses_raw_frame_when_no_detection_results(mock_annotate):
    camera_manager = MagicMock()
    state = MagicMock()
    state.config.width = 640
    state.config.height = 480
    camera_manager._cameras = {"cam_01": state}
    stream_server = MagicMock()

    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")
    raw = np.zeros((8, 8, 3), dtype=np.uint8)

    display._selected_camera_id = "cam_01"
    display._latest_frame = raw
    display._last_detection_results = {}
    display._display_types = {"fire": True}
    display._running = True

    def stop_after_first_update(*args, **kwargs):
        display._running = False

    stream_server.update_frame.side_effect = stop_after_first_update

    display._display_loop()

    mock_annotate.assert_not_called()
    pushed = stream_server.update_frame.call_args.args[1]
    assert np.array_equal(pushed, raw)


def test_clamp_display_interval_bounds():
    assert SelectedCameraDisplay._clamp_display_interval(0.05) == 0.1
    assert SelectedCameraDisplay._clamp_display_interval(20.0) == 10.0
    assert SelectedCameraDisplay._clamp_display_interval("abc") == 1.0
    assert SelectedCameraDisplay._clamp_display_interval(5.0) == 5.0
    assert SelectedCameraDisplay._clamp_display_interval(None) == 1.0


def test_selected_camera_display_uses_configurable_interval():
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(
        camera_manager, stream_server, device="cpu", display_interval=0.5
    )
    assert display._display_interval == 0.5


def test_set_display_config_updates_interval_and_types():
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")

    display.set_display_config({"fire": True, "smoke": False}, 2.5)
    assert display._display_types == {"fire": True, "smoke": False}
    assert display._display_interval == 2.5

    # 只更新类型时，频率保持不变
    display.set_display_config({"fire": False, "smoke": True})
    assert display._display_types == {"fire": False, "smoke": True}
    assert display._display_interval == 2.5

    # 只更新频率时，类型保持不变
    display.set_display_config(display_interval=0.8)
    assert display._display_types == {"fire": False, "smoke": True}
    assert display._display_interval == 0.8


def test_set_display_config_interval_is_clamped():
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")

    display.set_display_config(display_interval=0.05)
    assert display._display_interval == 0.1

    display.set_display_config(display_interval=20.0)
    assert display._display_interval == 10.0


@patch("backend.main_multi.safety_detector")
def test_detect_loop_calls_safety_detector_and_updates_results(mock_detector):
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(
        camera_manager, stream_server, device="cpu", display_interval=0.001
    )

    display._latest_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    display._selected_camera_id = "cam_01"
    display._display_types = {"fire": True}
    display._running = True

    results = {"fire": {"boxes": [[1, 1, 2, 2]]}}

    def detect_once(*args, **kwargs):
        display._running = False
        return results

    mock_detector.detect.side_effect = detect_once

    display._detect_loop()

    mock_detector.ensure_models_loaded.assert_called_once_with(["fire"])
    mock_detector.detect.assert_called_once()
    submitted_frame, submitted_types = mock_detector.detect.call_args.args
    assert np.array_equal(submitted_frame, display._latest_frame)
    assert submitted_types == ["fire"]
    assert display._last_detection_results == results


@patch("backend.main_multi.safety_detector")
def test_detect_loop_skips_without_frame(mock_detector):
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(
        camera_manager, stream_server, device="cpu", display_interval=0.001
    )

    display._latest_frame = None
    display._selected_camera_id = "cam_01"
    display._display_types = {"fire": True}
    display._running = True

    def stop_on_sleep(*args):
        display._running = False

    with patch("backend.main_multi.time.sleep", side_effect=stop_on_sleep):
        display._detect_loop()

    mock_detector.ensure_models_loaded.assert_not_called()
    mock_detector.detect.assert_not_called()


@patch("backend.main_multi.safety_detector")
def test_detect_loop_skips_when_no_types_enabled(mock_detector):
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(
        camera_manager, stream_server, device="cpu", display_interval=0.001
    )

    display._latest_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    display._selected_camera_id = "cam_01"
    display._display_types = {"fire": False}
    display._running = True

    def stop_on_sleep(*args):
        display._running = False

    with patch("backend.main_multi.time.sleep", side_effect=stop_on_sleep):
        display._detect_loop()

    mock_detector.ensure_models_loaded.assert_not_called()
    mock_detector.detect.assert_not_called()


def test_detect_loop_skips_when_safety_detector_unavailable():
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(
        camera_manager, stream_server, device="cpu", display_interval=0.001
    )

    display._latest_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    display._selected_camera_id = "cam_01"
    display._display_types = {"fire": True}
    display._running = True

    def stop_on_sleep(*args):
        display._running = False

    with patch("backend.main_multi.safety_detector", None):
        with patch("backend.main_multi.time.sleep", side_effect=stop_on_sleep):
            display._detect_loop()


def test_stale_session_frame_cannot_update_latest_frame():
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")

    old_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    stale_frame = np.ones((8, 8, 3), dtype=np.uint8)
    display._latest_frame = old_frame
    display._active_session_id = 2

    updated = display._update_session_frame(1, stale_frame)

    assert updated is False
    assert np.array_equal(display._latest_frame, old_frame)


def test_active_session_frame_updates_latest_frame():
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")

    frame = np.ones((8, 8, 3), dtype=np.uint8)
    display._active_session_id = 2

    updated = display._update_session_frame(2, frame)

    assert updated is True
    assert np.array_equal(display._latest_frame, frame)


@patch("backend.main_multi.MultiDetector._annotate_frame")
def test_display_loop_does_not_push_stale_session_frame(mock_annotate):
    camera_manager = MagicMock()
    state = MagicMock()
    state.config.width = 640
    state.config.height = 480
    camera_manager._cameras = {"cam_new": state}
    stream_server = MagicMock()

    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")
    old_frame = np.zeros((8, 8, 3), dtype=np.uint8)

    display._selected_camera_id = "cam_new"
    display._active_session_id = 2
    display._latest_frame = old_frame
    display._frame_session_id = 1
    display._display_types = {"fire": True}
    display._running = True

    # 旧 session 帧不能被推到新 camera_id 的 stream buffer。
    # 第一次循环应跳过；第二次循环退出测试。
    loop_count = [0]
    original_sleep = time.sleep

    def sleep_once(_seconds):
        loop_count[0] += 1
        if loop_count[0] >= 2:
            display._running = False
        original_sleep(0)

    with patch("backend.main_multi.time.sleep", side_effect=sleep_once):
        display._display_loop()

    stream_server.update_frame.assert_not_called()
    mock_annotate.assert_not_called()


def test_reader_session_skips_when_camera_offline():
    """摄像头离线时 get_latest_frame 返回 None，reader 应持续等待而不崩溃。"""
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")
    display._running = True
    display._active_session_id = 1

    call_count = [0]

    def return_none_then_stop(camera_id):
        call_count[0] += 1
        if call_count[0] >= 3:
            display._running = False
        return None

    camera_manager.get_latest_frame.side_effect = return_none_then_stop

    with patch("backend.main_multi.time.sleep"):
        display._reader_session(1, "cam_01")

    assert display._latest_frame is None
    assert camera_manager.get_latest_frame.call_count >= 2


def test_reader_session_exits_when_session_superseded():
    """切换摄像头后旧 session 应在检查 _active_session_id 时自行退出，不再拉帧。"""
    frame = np.ones((8, 8, 3), dtype=np.uint8)
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")
    display._running = True
    display._active_session_id = 1

    def switch_then_return(camera_id):
        # 模拟拿到帧后，其他线程切换了摄像头
        display._active_session_id = 2
        return frame.copy()

    camera_manager.get_latest_frame.side_effect = switch_then_return

    display._reader_session(1, "cam_01")

    # session 1 的帧不能写入（session 2 已激活），_latest_frame 应保持 None
    assert display._latest_frame is None


def test_active_reader_session_clears_capture_after_read_failure():
    """保留：_update_session_frame 返回 False 时 session 退出（session 被抢占场景）。"""
    frame = np.ones((8, 8, 3), dtype=np.uint8)
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")
    display._running = True
    display._active_session_id = 2  # session 1 已过期

    camera_manager.get_latest_frame.return_value = frame

    display._reader_session(1, "cam_01")  # session_id=1 != active=2，直接退出

    camera_manager.get_latest_frame.assert_not_called()
    assert display._latest_frame is None


def test_active_reader_session_reconnects_after_read_failure():
    """摄像头恢复上线后，reader session 应拿到新帧并更新 _latest_frame。"""
    camera_manager = MagicMock()
    stream_server = MagicMock()
    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")
    display._running = True
    display._active_session_id = 1

    second_frame = np.ones((8, 8, 3), dtype=np.uint8)
    calls = [0]

    def offline_then_online(camera_id):
        calls[0] += 1
        if calls[0] == 1:
            return None  # 第一次离线
        display._running = False
        return second_frame.copy()  # 第二次上线

    camera_manager.get_latest_frame.side_effect = offline_then_online

    with patch("backend.main_multi.time.sleep"):
        display._reader_session(1, "cam_01")

    assert np.array_equal(display._latest_frame, second_frame)


def test_display_loop_draws_timestamp_only_when_enabled():
    """时间戳开关为 True 时绘制时间戳，为 False 时跳过绘制。"""
    camera_manager = MagicMock()
    state = MagicMock()
    state.config.width = 640
    state.config.height = 480
    camera_manager._cameras = {"cam_01": state}
    stream_server = MagicMock()
    display = SelectedCameraDisplay(
        camera_manager, stream_server, device="cpu", draw_timestamp=True
    )
    display._running = True
    display._selected_camera_id = "cam_01"
    display._active_session_id = 1
    display._frame_session_id = 1
    display._latest_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    display._frame_timestamp = 123456.0

    loop_count = [0]

    def stop_after_one_loop(_seconds):
        loop_count[0] += 1
        if loop_count[0] >= 1:
            display._running = False

    with patch("backend.main_multi.time.sleep", side_effect=stop_after_one_loop):
        with patch.object(display, "_draw_timestamp", wraps=display._draw_timestamp) as mock_draw:
            display._display_loop()
            assert mock_draw.call_count >= 1

    # 关闭时间戳
    display._running = True
    display.set_display_config(draw_timestamp=False)
    loop_count[0] = 0

    with patch("backend.main_multi.time.sleep", side_effect=stop_after_one_loop):
        with patch.object(display, "_draw_timestamp", wraps=display._draw_timestamp) as mock_draw:
            display._display_loop()
            assert mock_draw.call_count == 0


class _StubRemoteDetector:
    def __init__(self, remote=True, types=("fire",), lease=5.0):
        self._remote = remote
        self._types = set(types)
        self._display_lease = lease
        self.submitted = []
        self.callback = None

    def is_remote(self, cid):
        return self._remote

    def remote_types_for(self, cid):
        return set(self._types)

    def submit_display_detect(self, camera_id, dtypes, callback):
        self.submitted.append((camera_id, list(dtypes)))
        self.callback = callback
        return "rid-1"


def _display():
    camera_manager = MagicMock()
    stream_server = MagicMock()
    return SelectedCameraDisplay(camera_manager, stream_server, device="cpu"), stream_server


def test_remote_display_tick_filters_to_worker_types():
    display, _ = _display()
    rd = _StubRemoteDetector(types=("fire", "smoke"))
    display._selected_camera_id = "cam_01"
    display._active_session_id = 3
    display._remote_display_deadline = 0.0

    display._remote_display_tick(rd, "cam_01", ["fire", "uniform"])

    assert rd.submitted == [("cam_01", ["fire"])]  # uniform 未下发到 worker，被过滤
    assert display._remote_display_rid == "rid-1"
    assert display._remote_display_deadline > time.time()


def test_remote_display_tick_skips_while_inflight():
    display, _ = _display()
    rd = _StubRemoteDetector()
    display._selected_camera_id = "cam_01"
    display._remote_display_deadline = time.time() + 100
    display._remote_display_rid = "inflight"

    display._remote_display_tick(rd, "cam_01", ["fire"])

    assert rd.submitted == []
    assert display._remote_display_rid == "inflight"


def test_remote_display_tick_clears_overlay_when_no_remote_types():
    display, _ = _display()
    rd = _StubRemoteDetector(types=("sleep",))
    display._selected_camera_id = "cam_01"
    display._last_detection_results = {"fire": {"boxes": [[1, 1, 2, 2]]}}
    display._last_detection_size = (100, 100)
    display._overlay_expires_at = 123.0

    display._remote_display_tick(rd, "cam_01", ["fire"])

    assert rd.submitted == []
    assert display._last_detection_results == {}
    assert display._last_detection_size is None
    assert display._overlay_expires_at == 0.0


def test_on_remote_display_results_updates_overlay_for_current_session():
    display, _ = _display()
    display._selected_camera_id = "cam_01"
    display._active_session_id = 2
    display._display_types = {"fire": True, "smoke": False}
    results = {
        "fire": {"detected": True, "boxes": [[1, 2, 3, 4]], "scores": [0.9]},
        "smoke": {"detected": True, "boxes": [[5, 6, 7, 8]], "scores": [0.8]},
    }

    display._on_remote_display_results(2, "cam_01", results, (1280, 720))

    assert set(display._last_detection_results) == {"fire"}  # smoke 开关关闭被过滤
    assert display._last_detection_size == (1280, 720)
    assert display._overlay_expires_at > time.time()
    assert display._remote_display_rid is None


def test_on_remote_display_results_ignores_stale_session():
    display, _ = _display()
    display._selected_camera_id = "cam_01"
    display._active_session_id = 5
    display._last_detection_results = {}

    display._on_remote_display_results(4, "cam_01", {"fire": {"boxes": [[1, 1, 2, 2]]}}, (10, 10))

    assert display._last_detection_results == {}


def test_scale_results_to_frame_rescales_boxes_and_subjects():
    results = {
        "fire": {"detected": True, "boxes": [[0, 0, 100, 50]], "scores": [0.9]},
        "sleep": {"subjects": [{"box": [10, 10, 20, 20],
                                "keypoints": [[5, 5, 0.9], [6, 6, 0.8]]}]},
    }

    out = SelectedCameraDisplay._scale_results_to_frame(results, (200, 100), (400, 200))

    assert out["fire"]["boxes"] == [[0, 0, 200, 100]]
    assert out["sleep"]["subjects"][0]["box"] == [20, 20, 40, 40]
    assert out["sleep"]["subjects"][0]["keypoints"] == [[10, 10, 0.9], [12, 12, 0.8]]
    # 原结果不被就地修改
    assert results["fire"]["boxes"] == [[0, 0, 100, 50]]


def test_scale_results_to_frame_noop_when_size_matches_or_missing():
    results = {"fire": {"boxes": [[1, 2, 3, 4]], "scores": [0.5]}}
    assert SelectedCameraDisplay._scale_results_to_frame(results, (100, 100), (100, 100)) is results
    assert SelectedCameraDisplay._scale_results_to_frame(results, None, (100, 100)) is results
    assert SelectedCameraDisplay._scale_results_to_frame(results, (100, 100), None) is results


def test_detect_loop_uses_remote_results_for_overlay():
    """远端相机：_detect_loop 走 worker 推理，回传结果落到主画面叠加缓存。"""
    display, _ = _display()
    rd = _StubRemoteDetector(types=("fire",))
    display.set_remote_detector(rd)
    display._selected_camera_id = "cam_01"
    display._display_types = {"fire": True}
    display._latest_frame = np.zeros((8, 8, 3), dtype=np.uint8)
    display._running = True

    def stop_after_one(*args, **kwargs):
        display._running = False

    with patch("backend.main_multi.time.sleep", side_effect=stop_after_one):
        display._detect_loop()

    assert rd.submitted == [("cam_01", ["fire"])]
    # 模拟 worker 回传：结果写入叠加缓存，供显示线程画框
    rd.callback("cam_01", {"fire": {"detected": True, "boxes": [[1, 2, 3, 4]], "scores": [0.9]}}, (8, 8))
    assert display._last_detection_results["fire"]["boxes"] == [[1, 2, 3, 4]]
    assert display._last_detection_size == (8, 8)


@patch("backend.main_multi.MultiDetector._annotate_frame")
def test_display_loop_scales_remote_boxes_to_display_frame(mock_annotate):
    """远端推理帧尺寸与显示帧不同时，叠加框必须按比例缩放到显示帧坐标。"""
    camera_manager = MagicMock()
    state = MagicMock()
    state.config.width = None
    state.config.height = None
    camera_manager._cameras = {"cam_01": state}
    stream_server = MagicMock()

    display = SelectedCameraDisplay(camera_manager, stream_server, device="cpu")
    raw = np.zeros((180, 320, 3), dtype=np.uint8)
    display._selected_camera_id = "cam_01"
    display._latest_frame = raw
    display._display_types = {"fire": True}
    display._last_detection_results = {
        "fire": {"detected": True, "boxes": [[10, 10, 20, 20]], "scores": [0.9]}
    }
    display._last_detection_size = (160, 90)
    display._running = True
    mock_annotate.return_value = raw

    def stop_after_first_update(*args, **kwargs):
        display._running = False

    stream_server.update_frame.side_effect = stop_after_first_update

    display._display_loop()

    drawn = mock_annotate.call_args.args[1]
    assert drawn["fire"]["boxes"] == [[20, 20, 40, 40]]

