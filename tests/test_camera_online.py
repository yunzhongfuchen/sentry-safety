"""相机真实在线判定（online / last_frame_ago）单元测试。

相机侧用例不依赖 torch；远端 RemoteManager 用例在缺 torch 的环境自动跳过。
"""

import time

import pytest

from backend import camera_manager as cm_mod
from backend.camera_manager import CameraConfig, CameraManager


def _make_cm(camera_id="cam_01"):
    cm = CameraManager()
    cm.register_camera(CameraConfig(camera_id=camera_id, source="0"))
    return cm


def _clear_provider():
    cm_mod.set_remote_health_provider(None)


def test_local_camera_online_when_recent_frame():
    cm = _make_cm()
    st = cm._cameras["cam_01"]
    st.running = True
    st.last_frame_time = time.time()
    s = cm.get_camera_status("cam_01")
    assert s["online"] is True
    assert s["last_frame_ago"] is not None and s["last_frame_ago"] < 1.0


def test_local_camera_offline_when_stale():
    cm = _make_cm()
    st = cm._cameras["cam_01"]
    st.running = True
    st.last_frame_time = time.time() - 60
    assert cm.get_camera_status("cam_01")["online"] is False


def test_local_camera_offline_when_never_got_frame():
    cm = _make_cm()
    st = cm._cameras["cam_01"]
    st.running = True
    st.last_frame_time = 0
    s = cm.get_camera_status("cam_01")
    assert s["online"] is False
    assert s["last_frame_ago"] is None


def test_local_camera_offline_when_stopped():
    cm = _make_cm()
    st = cm._cameras["cam_01"]
    st.running = False
    st.last_frame_time = time.time()
    assert cm.get_camera_status("cam_01")["online"] is False


def test_remote_camera_online_via_provider():
    cm = _make_cm()
    cm._cameras["cam_01"].local_decode_suspended = True
    cm_mod.set_remote_health_provider(lambda cid: {"connected": True, "frame_age_s": 0.3})
    try:
        s = cm.get_camera_status("cam_01")
        assert s["online"] is True
        assert s["status"] == "connected"  # 展示状态仍为 connected，但 online 才是真信号
        assert s["last_frame_ago"] == 0.3
    finally:
        _clear_provider()


def test_remote_camera_offline_without_provider():
    cm = _make_cm()
    cm._cameras["cam_01"].local_decode_suspended = True
    cm_mod.set_remote_health_provider(None)
    assert cm.get_camera_status("cam_01")["online"] is False


def test_remote_camera_offline_variants():
    cm = _make_cm()
    cm._cameras["cam_01"].local_decode_suspended = True
    for payload in (None, {"connected": True, "frame_age_s": None},
                    {"connected": False, "frame_age_s": None},
                    {"connected": True, "frame_age_s": 999}):
        cm_mod.set_remote_health_provider(lambda cid, p=payload: p)
        try:
            assert cm.get_camera_status("cam_01")["online"] is False, payload
        finally:
            _clear_provider()


def _remote_manager():
    try:
        import backend.remote.remote_manager as mod
    except Exception as e:  # torch DLL 被系统策略拦截等环境问题
        pytest.skip(f"remote_manager unavailable: {e}")
    return mod.RemoteManager({"enabled": True, "nodes": []})


def test_remote_manager_camera_health_lookup():
    rm = _remote_manager()
    rm._camera_to_node = {"c1": "n1"}
    rm._health = {"n1": {"ts": time.time(),
                         "cameras": {"c1": {"connected": True, "frame_seq": 5, "frame_age_s": 0.2}}}}
    assert rm.camera_health("c1")["frame_age_s"] == 0.2
    assert rm.camera_health("unknown") is None
    rm._camera_to_node = {}
    assert rm.camera_health("c1") is None


def test_remote_manager_poll_health_parses():
    rm = _remote_manager()

    class _FakeClient:
        def fetch_health(self):
            return {"cameras": [
                {"camera_id": "c1", "connected": True, "frame_seq": 3, "frame_age_s": 0.1},
                {"connected": True},  # 无 camera_id，应被忽略
            ]}

    rm._clients = {"n1": _FakeClient()}
    rm._camera_to_node = {"c1": "n1"}
    rm._poll_health_once()
    assert rm.camera_health("c1") == {"connected": True, "frame_seq": 3, "frame_age_s": 0.1}


def test_remote_manager_poll_health_node_down():
    rm = _remote_manager()

    class _DownClient:
        def fetch_health(self):
            return None

    rm._clients = {"n1": _DownClient()}
    rm._camera_to_node = {"c1": "n1"}
    rm._poll_health_once()
    assert rm.camera_health("c1") is None
    assert rm.node_health_ts("n1") is not None  # 仍记录采集时间（节点不可达）