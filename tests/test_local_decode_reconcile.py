"""主机本地解码协调：远端相机不在主机常驻解码（90 路容量改造）。

- CameraManager.set_local_decode：挂起/恢复本地解码（保留启用状态与状态显示）
- main_multi._camera_needs_local_decode / _reconcile_local_decode：决策与协调
"""
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from backend import main_multi
from backend.camera_manager import CameraConfig, CameraManager, CameraStatus


class _FakeRemoteDetector:
    def __init__(self, remote_ids=()):
        self._ids = set(remote_ids)

    def is_remote(self, camera_id: str) -> bool:
        return camera_id in self._ids


class TestSetLocalDecode:
    def _manager(self):
        cm = CameraManager()
        cm.register_camera(CameraConfig(camera_id="cam_01", source="0"))
        state = cm._cameras["cam_01"]
        state.running = True
        state.current_frame = np.zeros((8, 8, 3), dtype=np.uint8)
        return cm, state

    def test_suspend_stops_decode_but_keeps_camera_enabled(self):
        cm, state = self._manager()
        with patch.object(cm, "_stop_reader_thread") as stop, patch("time.sleep"):
            assert cm.set_local_decode("cam_01", False) is True

        stop.assert_called_once_with("cam_01")
        assert state.running is False
        assert state.local_decode_suspended is True
        assert state.config.enabled is True
        assert cm.is_local_decode_active("cam_01") is False

    def test_suspend_releases_capture_and_preserves_status(self):
        cm, state = self._manager()
        state.cap = MagicMock()

        with patch.object(cm, "_stop_reader_thread"), patch("time.sleep"):
            cm.set_local_decode("cam_01", False)

        assert state.cap is None
        assert state.current_frame is not None

    def test_status_exposes_local_decode_flag(self):
        cm, _state = self._manager()
        assert cm.get_camera_status("cam_01")["local_decode"] is True

        with patch.object(cm, "_stop_reader_thread"), patch("time.sleep"):
            cm.set_local_decode("cam_01", False)

        assert cm.get_camera_status("cam_01")["local_decode"] is False

    def test_suspend_is_idempotent(self):
        cm, _state = self._manager()
        with patch.object(cm, "_stop_reader_thread") as stop, patch("time.sleep"):
            cm.set_local_decode("cam_01", False)
            cm.set_local_decode("cam_01", False)

        assert stop.call_count == 1

    def test_resume_restarts_decoding(self):
        cm, state = self._manager()
        with patch.object(cm, "_stop_reader_thread"), patch("time.sleep"):
            cm.set_local_decode("cam_01", False)

        with patch.object(cm, "start_camera", return_value=True) as start:
            assert cm.set_local_decode("cam_01", True) is True

        start.assert_called_once_with("cam_01")
        assert state.local_decode_suspended is False

    def test_resume_is_noop_when_already_decoding(self):
        cm, _state = self._manager()
        with patch.object(cm, "start_camera") as start:
            assert cm.set_local_decode("cam_01", True) is True

        start.assert_not_called()
        assert cm.is_local_decode_active("cam_01") is True

    def test_suspended_camera_reports_connected(self):
        cm = CameraManager()
        cm.register_camera(CameraConfig(camera_id="cam_01", source="0"))
        state = cm._cameras["cam_01"]
        state.running = True
        state.status = CameraStatus.CONNECTED

        # 挂起前：cap 已打开但没有本地帧 -> 连接中
        assert cm.get_camera_status("cam_01")["status"] == CameraStatus.CONNECTING.value

        with patch.object(cm, "_stop_reader_thread"), patch("time.sleep"):
            cm.set_local_decode("cam_01", False)

        # 挂起后：远端托管，不再用本地帧判定，避免重启后永久 connecting
        assert cm.get_camera_status("cam_01")["status"] == CameraStatus.CONNECTED.value

    def test_transition_window_blocks_resume(self):
        cm = CameraManager()
        cm.register_camera(CameraConfig(camera_id="cam_01", source="0"))
        cm._cameras["cam_01"].transition_until = time.time() + 60

        assert cm.is_local_decode_transitioning("cam_01") is True
        with patch.object(cm, "start_camera") as start:
            assert cm.set_local_decode("cam_01", True) is False
        start.assert_not_called()

    def test_source_switch_sets_and_clears_transition(self):
        cm = CameraManager()
        cm.register_camera(CameraConfig(camera_id="cam_01", source="0"))
        cm._cameras["cam_01"].running = True
        seen = {}

        def spy_start(cid):
            seen["transitioning"] = cm.is_local_decode_transitioning(cid)
            return True

        with patch.object(cm, "_stop_reader_thread"), patch("time.sleep"), \
                patch.object(cm, "start_camera", side_effect=spy_start):
            assert cm.set_camera_source("cam_01", "1") is True

        assert seen["transitioning"] is True
        assert cm.is_local_decode_transitioning("cam_01") is False

    def test_unknown_camera_returns_false(self):
        cm = CameraManager()
        assert cm.set_local_decode("missing", False) is False
        assert cm.set_local_decode("missing", True) is False
        assert cm.is_local_decode_active("missing") is False


class TestCameraNeedsLocalDecode:
    def _manager(self, camera_ids=("cam_01", "cam_02")):
        cm = CameraManager()
        for cid in camera_ids:
            cm.register_camera(CameraConfig(camera_id=cid, source="0"))
        cm.set_main_camera(camera_ids[0])
        return cm

    def _use(self, monkeypatch, cm, remote_ids):
        monkeypatch.setattr(main_multi, "camera_manager", cm)
        monkeypatch.setattr(main_multi, "remote_detector", _FakeRemoteDetector(remote_ids))

    def test_local_camera_always_decodes_locally(self, monkeypatch):
        cm = self._manager()
        self._use(monkeypatch, cm, remote_ids={"cam_02"})
        assert main_multi._camera_needs_local_decode("cam_01") is True

    def test_remote_camera_does_not_decode_locally(self, monkeypatch):
        cm = self._manager()
        self._use(monkeypatch, cm, remote_ids={"cam_02"})
        assert main_multi._camera_needs_local_decode("cam_02") is False

    def test_remote_camera_keeps_local_decode_when_selected(self, monkeypatch):
        cm = self._manager()
        self._use(monkeypatch, cm, remote_ids={"cam_02"})
        cm.set_main_camera("cam_02")
        assert main_multi._camera_needs_local_decode("cam_02") is True

    def test_remote_camera_keeps_local_decode_while_recording(self, monkeypatch):
        cm = self._manager()
        self._use(monkeypatch, cm, remote_ids={"cam_02"})
        cm._cameras["cam_02"].recording = True
        assert main_multi._camera_needs_local_decode("cam_02") is True

    def test_hold_forces_local_decode(self, monkeypatch):
        cm = self._manager()
        self._use(monkeypatch, cm, remote_ids={"cam_02"})
        assert main_multi._camera_needs_local_decode("cam_02") is False

        main_multi._hold_local_decode("cam_02", seconds=30)
        try:
            assert main_multi._camera_needs_local_decode("cam_02") is True
        finally:
            main_multi._hold_local_decode("cam_02", seconds=0)

        assert main_multi._camera_needs_local_decode("cam_02") is False

    def test_no_remote_detector_keeps_everything_local(self, monkeypatch):
        cm = self._manager()
        monkeypatch.setattr(main_multi, "camera_manager", cm)
        monkeypatch.setattr(main_multi, "remote_detector", None)
        assert main_multi._camera_needs_local_decode("cam_01") is True
        assert main_multi._camera_needs_local_decode("cam_02") is True


class TestReconcileLocalDecode:
    def _manager(self, camera_ids=("cam_01", "cam_02")):
        cm = CameraManager()
        for cid in camera_ids:
            cm.register_camera(CameraConfig(camera_id=cid, source="0"))
            cm._cameras[cid].running = True
        cm.set_main_camera(camera_ids[0])
        return cm

    def test_suspends_remote_cameras_and_keeps_others(self, monkeypatch):
        cm = self._manager()
        monkeypatch.setattr(main_multi, "camera_manager", cm)
        monkeypatch.setattr(main_multi, "remote_detector", _FakeRemoteDetector({"cam_02"}))

        with patch("time.sleep"):
            main_multi._reconcile_local_decode()

        assert cm.is_local_decode_active("cam_01") is True
        assert cm.is_local_decode_active("cam_02") is False

    def test_resumes_when_camera_becomes_selected(self, monkeypatch):
        cm = self._manager()
        monkeypatch.setattr(main_multi, "camera_manager", cm)
        monkeypatch.setattr(main_multi, "remote_detector", _FakeRemoteDetector({"cam_02"}))
        with patch("time.sleep"):
            main_multi._reconcile_local_decode()
        assert cm.is_local_decode_active("cam_02") is False

        cm.set_main_camera("cam_02")
        with patch.object(cm, "start_camera", return_value=True) as start, patch("time.sleep"):
            main_multi._reconcile_local_decode()

        start.assert_called_once_with("cam_02")
        assert cm._cameras["cam_02"].local_decode_suspended is False

    def test_disabled_camera_left_alone(self, monkeypatch):
        cm = self._manager()
        cm._cameras["cam_02"].config.enabled = False
        cm._cameras["cam_02"].running = False
        monkeypatch.setattr(main_multi, "camera_manager", cm)
        monkeypatch.setattr(main_multi, "remote_detector", _FakeRemoteDetector({"cam_02"}))

        with patch.object(cm, "set_local_decode") as setter:
            main_multi._reconcile_local_decode()

        assert all(call.args[0] != "cam_02" for call in setter.call_args_list)