"""相机采集线程单测（用假 cv2 模块，不需要真实视频源）。"""
import time


class FakeCapture:
    def __init__(self, source, plan, state):
        self.source = source
        self.plan = plan
        self.state = state
        self.reads = 0
        self.released = False
        state["opens"] += 1

    def set(self, *a):
        return True

    def isOpened(self):
        return True

    def read(self):
        import numpy as np
        self.reads += 1
        fails = self.plan.get(self.state["opens"], 0)
        if fails and self.reads > fails:
            return False, None
        return True, np.full((4, 4, 3), self.state["opens"], dtype=np.uint8)

    def release(self):
        self.released = True


class FakeCV2:
    CAP_PROP_BUFFERSIZE = 38

    def __init__(self, plan):
        self.plan = plan
        self.state = {"opens": 0}

    def VideoCapture(self, source):
        return FakeCapture(source, self.plan, self.state)


def _wait(pred, timeout=5.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_latest_is_none_before_frames():
    from worker.capture import CameraCapture
    cap = CameraCapture("c1", "fake.mp4", cv2_module=FakeCV2({}))
    assert cap.latest() == (None, 0)
    assert cap.is_connected() is False
    cap.stop()


def test_seq_increases_and_latest_tracks_frames():
    from worker.capture import CameraCapture
    fake = FakeCV2({})
    cap = CameraCapture("c1", "fake.mp4", cv2_module=fake, reconnect_min=0.05, reconnect_max=0.05)
    cap.start()
    try:
        assert _wait(lambda: cap.latest()[1] >= 3), "采集线程没有推进 seq"
        frame, seq = cap.latest()
        assert seq >= 3 and frame is not None and frame.shape == (4, 4, 3)
        assert cap.is_connected() is True
    finally:
        cap.stop()


def test_reconnects_after_stream_failure():
    from worker.capture import CameraCapture
    fake = FakeCV2({1: 2, 2: 2, 3: 2})       # 每次连接读 2 帧后中断
    cap = CameraCapture("c1", "fake.mp4", cv2_module=fake, reconnect_min=0.02, reconnect_max=0.04)
    cap.start()
    try:
        assert _wait(lambda: fake.state["opens"] >= 3, timeout=6.0), fake.state
        assert cap.latest()[1] > 0
    finally:
        cap.stop()
    assert cap.is_connected() is False


class _BlockingCapture:
    """read() 一直阻塞到 release() 才返回 —— 模拟上游停推后卡死的连接。"""

    def __init__(self):
        import threading
        self._released = threading.Event()
        self.release_calls = 0

    def set(self, *a):
        return True

    def isOpened(self):
        return True

    def read(self):
        self._released.wait()
        return False, None

    def release(self):
        self.release_calls += 1
        self._released.set()


class _BlockThenOkCV2:
    """第 1 次连接给出会卡死的 cap，之后给出正常出帧的 cap。"""

    CAP_PROP_BUFFERSIZE = 38
    CAP_PROP_OPEN_TIMEOUT_MSEC = 53
    CAP_PROP_READ_TIMEOUT_MSEC = 54

    def __init__(self):
        self.state = {"opens": 0}
        self.blocked = None

    def VideoCapture(self, source):
        self.state["opens"] += 1
        if self.state["opens"] == 1:
            self.blocked = _BlockingCapture()
            return self.blocked
        return FakeCapture(source, {}, self.state)


def test_watchdog_recovers_from_blocking_read():
    """流停推时 read() 永不返回：看门狗必须释放连接，让采集线程重连并恢复出帧。"""
    from worker.capture import CameraCapture
    fake = _BlockThenOkCV2()
    cap = CameraCapture("c1", "fake.mp4", cv2_module=fake,
                        reconnect_min=0.05, reconnect_max=0.1, read_stale_s=1.0)
    cap.start()
    try:
        assert _wait(lambda: fake.state["opens"] >= 2, timeout=8.0), fake.state
        assert fake.blocked.release_calls >= 1
        assert _wait(lambda: cap.latest()[1] >= 1, timeout=3.0), "重连后没有出帧"
    finally:
        cap.stop()


def test_watchdog_keeps_healthy_stream():
    """正常出帧时不误伤：不释放、不重连。"""
    from worker.capture import CameraCapture
    fake = FakeCV2({})
    cap = CameraCapture("c1", "fake.mp4", cv2_module=fake,
                        reconnect_min=0.05, reconnect_max=0.1, read_stale_s=1.0)
    cap.start()
    try:
        assert _wait(lambda: cap.latest()[1] >= 5, timeout=3.0)
        assert fake.state["opens"] == 1
    finally:
        cap.stop()


class _CountingCV2:
    """统计 read() 次数的假 cv2：用于验证按需采集不会在空闲时满速空读。"""

    CAP_PROP_BUFFERSIZE = 38

    def __init__(self):
        self.reads = 0
        self.opens = 0

    def VideoCapture(self, source):
        outer = self

        class _Cap:
            def set(self, *a):
                return True

            def isOpened(self):
                return True

            def read(self):
                import numpy as np
                outer.reads += 1
                return True, np.zeros((4, 4, 3), dtype=np.uint8)

            def release(self):
                pass

        outer.opens += 1
        return _Cap()


def test_ondemand_reads_only_requested_frames():
    """空闲时不满速空读：刷新节奏由 read_interval 控制，突发请求复用同一帧。"""
    from worker.capture import OnDemandCapture
    fake = _CountingCV2()
    cap = OnDemandCapture("c1", "fake.mp4", cv2_module=fake, idle_close_s=2.0)
    cap.start()
    try:
        seqs = []
        for _ in range(3):
            frame, seq = cap.acquire(timeout=1.0)
            assert frame is not None
            seqs.append(seq)
        time.sleep(0.4)
        # 只请求了 3 帧：解码次数应接近 1，而不是按帧率持续空读；
        # 1 秒窗口内的连续请求直接复用同一帧，不重复解码。
        assert fake.reads <= 6, fake.reads
        assert seqs[-1] == 1, seqs
        # 超过 read_interval 后采集线程按 1 帧/秒刷新（保活 + 取新帧）
        assert _wait(lambda: cap.latest()[1] >= 2, timeout=3.0), cap.latest()[1]
        assert fake.reads <= 8, fake.reads
    finally:
        cap.stop()


def test_ondemand_closes_when_idle():
    from worker.capture import OnDemandCapture
    fake = _CountingCV2()
    cap = OnDemandCapture("c1", "fake.mp4", cv2_module=fake, idle_close_s=0.3)
    cap.start()
    try:
        frame, _ = cap.acquire(timeout=1.0)
        assert frame is not None
        assert _wait(lambda: cap.is_connected() is False, timeout=3.0)
    finally:
        cap.stop()
