"""卡流自愈监控单测：长时间无帧时调用平台播放接口，恢复后清零、按重试间隔重复触发。"""
from backend.stream_recover import StreamRecoverMonitor


class FakeCM:
    def __init__(self, statuses):
        self.statuses = statuses
        self.stopped = []
        self.started = []

    def get_all_status(self):
        return self.statuses

    def stop_camera(self, camera_id):
        self.stopped.append(camera_id)
        return True

    def start_camera(self, camera_id):
        self.started.append(camera_id)
        return True


class FakeResp:
    status_code = 200

    def __init__(self, payload=None):
        self._payload = payload

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    def __init__(self, payload=None):
        self.calls = []
        self.headers = []
        self._payload = payload

    def get(self, url, timeout=None, headers=None):
        self.calls.append(url)
        self.headers.append(headers)
        return FakeResp(self._payload)


def _settings(**kw):
    base = {
        "stream_recover_enabled": True,
        "stream_recover_url": "http://plat:5004",
        "stream_recover_timeout_s": 90,
        "stream_recover_retry_s": 60,
    }
    base.update(kw)
    return base


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def test_triggers_after_threshold_grace():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession()
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    mon.tick()                       # 首次见到：进入宽限期
    assert sess.calls == []
    clock.t += 91
    mon.tick()                       # 超过阈值且宽限期已过 -> 触发
    assert sess.calls == ["http://plat:5004/v1/camera/play/cam1"]


def test_no_trigger_when_fresh():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": 1.0}])
    sess = FakeSession()
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    clock.t += 500
    mon.tick()
    assert sess.calls == []


def test_retry_interval_respected():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession()
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    mon.tick()                        # 宽限期起点
    clock.t += 91
    mon.tick()
    assert len(sess.calls) == 1
    clock.t += 30
    mon.tick()
    assert len(sess.calls) == 1        # 重试间隔内不重复
    clock.t += 31
    mon.tick()
    assert len(sess.calls) == 2


def test_disabled_does_nothing():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession()
    mon = StreamRecoverMonitor(cm, lambda: _settings(stream_recover_enabled=False),
                              session=sess, now_fn=clock)
    clock.t += 500
    mon.tick()
    assert sess.calls == []


def test_recovery_resets_timer():
    clock = Clock()
    st = {"camera_id": "cam1", "enabled": True, "last_frame_ago": None}
    cm = FakeCM([st])
    sess = FakeSession()
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    mon.tick()                        # 宽限期起点
    clock.t += 91
    mon.tick()
    assert len(sess.calls) == 1
    st["last_frame_ago"] = 0.5          # 恢复取帧
    clock.t += 5
    mon.tick()
    st["last_frame_ago"] = None         # 再次卡流
    clock.t += 91
    mon.tick()
    assert len(sess.calls) == 2


def test_disabled_camera_skipped():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": False, "last_frame_ago": None}])
    sess = FakeSession()
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    clock.t += 500
    mon.tick()
    assert sess.calls == []


def test_exponential_backoff_after_threshold():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession()
    settings = _settings(stream_recover_fail_threshold=3, stream_recover_max_backoff_s=100000)
    mon = StreamRecoverMonitor(cm, lambda: settings, session=sess, now_fn=clock)
    mon.tick()                       # 宽限期起点
    clock.t += 91
    mon.tick()                       # 第 1 次触发 (fails=0 -> retry 60)
    assert len(sess.calls) == 1
    for _ in range(2):               # 第 2、3 次仍按 retry_s=60
        clock.t += 61
        mon.tick()
    assert len(sess.calls) == 3
    clock.t += 61                    # fails=3 达阈值 -> 需 120s，60s 不够
    mon.tick()
    assert len(sess.calls) == 3
    clock.t += 60
    mon.tick()
    assert len(sess.calls) == 4
    clock.t += 121                   # fails=4 -> 需 240s，120s 不够
    mon.tick()
    assert len(sess.calls) == 4
    clock.t += 120
    mon.tick()
    assert len(sess.calls) == 5


def test_backoff_capped():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession()
    settings = _settings(stream_recover_fail_threshold=1, stream_recover_max_backoff_s=120)
    mon = StreamRecoverMonitor(cm, lambda: settings, session=sess, now_fn=clock)
    mon.tick()
    clock.t += 91
    mon.tick()                       # 第 1 次触发
    assert len(sess.calls) == 1
    clock.t += 61                    # fails=1 -> 退避 min(60*2,120)=120，61s 不够
    mon.tick()
    assert len(sess.calls) == 1
    clock.t += 60
    mon.tick()
    assert len(sess.calls) == 2
    clock.t += 121                   # fails=2 -> min(60*4,120)=120（封顶）
    mon.tick()
    assert len(sess.calls) == 3


def test_backoff_resets_after_recovery():
    clock = Clock()
    st = {"camera_id": "cam1", "enabled": True, "last_frame_ago": None}
    cm = FakeCM([st])
    sess = FakeSession()
    settings = _settings(stream_recover_fail_threshold=3)
    mon = StreamRecoverMonitor(cm, lambda: settings, session=sess, now_fn=clock)
    mon.tick()
    clock.t += 91
    mon.tick()
    clock.t += 61
    mon.tick()
    assert mon._fail_count.get("cam1") == 2
    st["last_frame_ago"] = 0.5          # 恢复取帧 -> 失败计数清零
    clock.t += 5
    mon.tick()
    assert "cam1" not in mon._fail_count
    st["last_frame_ago"] = None         # 再次卡流，从 0 重新累计
    clock.t += 91
    mon.tick()
    assert mon._fail_count.get("cam1") == 1


def test_sends_authorization_token():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession(payload={"code": 0, "ok": True})
    mon = StreamRecoverMonitor(cm, lambda: _settings(stream_recover_token="JWT123"),
                               session=sess, now_fn=clock)
    mon.tick()
    clock.t += 91
    mon.tick()
    assert sess.headers == [{"Authorization": "JWT123"}]


def test_no_header_without_token():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession(payload={"code": 0})
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    mon.tick()
    clock.t += 91
    mon.tick()
    assert sess.headers == [None]


def test_restarts_reader_after_platform_accepts():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession(payload={"code": 0, "msg": "操作成功", "ok": True})
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    mon.tick()
    clock.t += 91
    mon.tick()
    assert cm.stopped == ["cam1"]
    assert cm.started == ["cam1"]


def test_no_restart_when_platform_rejects():
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession(payload={"code": 401, "msg": "令牌不能为空", "ok": False})
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock)
    mon.tick()
    clock.t += 91
    mon.tick()
    assert len(sess.calls) == 1
    assert cm.stopped == []
    assert cm.started == []


def test_restart_cooldown_limits_churn():
    """平台一直受理但还没出帧时，重连 reader 要按冷却间隔，不能每轮都打断。"""
    clock = Clock()
    cm = FakeCM([{"camera_id": "cam1", "enabled": True, "last_frame_ago": None}])
    sess = FakeSession(payload={"code": 0})
    mon = StreamRecoverMonitor(cm, lambda: _settings(), session=sess, now_fn=clock,
                               restart_cooldown_s=120)
    mon.tick()
    clock.t += 91
    mon.tick()                        # 第 1 次：重连
    assert cm.started == ["cam1"]
    clock.t += 61
    mon.tick()                        # 冷却期内：只重新调接口，不重连
    assert len(sess.calls) == 2
    assert cm.started == ["cam1"]
    clock.t += 61
    mon.tick()                        # 冷却期满：允许重连
    assert cm.started == ["cam1", "cam1"]
