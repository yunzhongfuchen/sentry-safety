"""远端托管相机（本地解码挂起）的补流策略单测。"""
from backend.stream_recover import StreamRecoverMonitor

from test_stream_recover import Clock, FakeCM, FakeSession, _settings

def test_remote_camera_uses_longer_stale_threshold():
    """远端托管相机（local_decode=False）判定阈值默认 90s，本地是 60s。"""
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None,
                  "local_decode": False}])
    sess = FakeSession(payload={"code": 0})
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    mon.tick()                        # 宽限期起点
    clock.t += 61
    mon.tick()                        # 61s < 90s：远端还不算卡流
    assert sess.calls == []
    clock.t += 30
    mon.tick()                        # 累计 91s：触发
    assert len(sess.calls) == 1


def test_remote_camera_not_restarted():
    """远端相机没有本地 reader，平台受理后也不应 stop/start。"""
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None,
                  "local_decode": False}])
    sess = FakeSession(payload={"code": 0})
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    mon.tick()
    clock.t += 91
    mon.tick()
    assert len(sess.calls) == 1
    assert cm.stopped == []
    assert cm.started == []


def test_remote_camera_play_cooldown():
    """远端补流冷却默认 300s，期间不重复调接口。"""
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None,
                  "local_decode": False}])
    sess = FakeSession(payload={"code": 0})
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    mon.tick()
    clock.t += 91
    mon.tick()
    assert len(sess.calls) == 1
    clock.t += 200
    mon.tick()
    assert len(sess.calls) == 1        # 300s 冷却内
    clock.t += 101
    mon.tick()
    assert len(sess.calls) == 2


def test_remote_cooldown_configurable():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None,
                  "local_decode": False}])
    sess = FakeSession(payload={"code": 0})
    settings = _settings(stream_recover_remote_stale_s=30,
                         stream_recover_remote_cooldown_s=45)
    mon = StreamRecoverMonitor(cm, lambda: settings, session=sess, now_fn=clock)
    mon.tick()
    clock.t += 31
    mon.tick()
    assert len(sess.calls) == 1
    clock.t += 46
    mon.tick()
    assert len(sess.calls) == 2


def test_local_camera_still_uses_short_threshold():
    """local_decode 为 True 的相机不受远端阈值影响。"""
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None,
                  "local_decode": True}])
    sess = FakeSession(payload={"code": 0})
    mon = StreamRecoverMonitor(cm, lambda: _settings(stream_recover_timeout_s=60),
                               session=sess, now_fn=clock)
    mon.tick()
    clock.t += 61
    mon.tick()
    assert len(sess.calls) == 1


class FakeDetector:
    def __init__(self, accepted=True):
        self.accepted = accepted
        self.forced = []

    def force_remote_probe(self, camera_id):
        self.forced.append(camera_id)
        return self.accepted


def test_remote_camera_forces_probe_after_play():
    """平台受理后立刻补一次探测，抢在上游停推（5~15s）之前取帧。"""
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None,
                  "local_decode": False}])
    sess = FakeSession(payload={"code": 0})
    det = FakeDetector()
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock,
                               detector=det)
    mon.tick()
    clock.t += 91
    mon.tick()
    assert len(sess.calls) == 1
    assert det.forced == ["cam1"]


def test_no_probe_when_platform_rejects():
    """平台业务码非 0（没起来播）就不要去捅探测，白占一次连接窗口。"""
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None,
                  "local_decode": False}])
    sess = FakeSession(payload={"code": 500})
    det = FakeDetector()
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock,
                               detector=det)
    mon.tick()
    clock.t += 91
    mon.tick()
    assert len(sess.calls) == 1
    assert det.forced == []


def test_local_camera_restarts_reader_instead_of_probe():
    """本地解码相机走重连 reader 老路，不补探测。"""
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None,
                  "local_decode": True}])
    sess = FakeSession(payload={"code": 0})
    det = FakeDetector()
    mon = StreamRecoverMonitor(cm, lambda: _settings(stream_recover_timeout_s=60),
                               session=sess, now_fn=clock, detector=det)
    mon.tick()
    clock.t += 61
    mon.tick()
    assert det.forced == []
    assert cm.started == ["cam1"]

