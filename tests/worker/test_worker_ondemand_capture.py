"""按需采集 OnDemandCapture 单测：连接只在 acquire 窗口内建立，空闲自动断开。"""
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
        time.sleep(0.005)
        return True, np.full((4, 4, 3), self.state["opens"], dtype=np.uint8)

    def release(self):
        self.released = True


class FakeCV2:
    CAP_PROP_BUFFERSIZE = 38

    def __init__(self):
        self.state = {"opens": 0}

    def VideoCapture(self, source):
        return FakeCapture(source, {}, self.state)


class ClosedCap:
    def set(self, *a):
        return True

    def isOpened(self):
        return False

    def read(self):
        return False, None

    def release(self):
        pass


class ClosedCV2:
    CAP_PROP_BUFFERSIZE = 38

    def VideoCapture(self, source):
        return ClosedCap()


def _wait(pred, timeout=3.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


def test_acquire_connects_and_returns_frame():
    from worker.capture import OnDemandCapture
    fake = FakeCV2()
    cap = OnDemandCapture("c1", "rtsp://x/y", cv2_module=fake, idle_close_s=0.3, reconnect_min=0.02)
    assert cap.is_connected() is False
    cap.start()
    try:
        frame, seq = cap.acquire(timeout=2.0)
        assert frame is not None and seq >= 1
        assert cap.is_connected() is True
    finally:
        cap.stop()
    assert cap.is_connected() is False


def test_connection_reused_within_idle_window():
    from worker.capture import OnDemandCapture
    fake = FakeCV2()
    cap = OnDemandCapture("c1", "rtsp://x/y", cv2_module=fake, idle_close_s=1.0, reconnect_min=0.02)
    cap.start()
    try:
        cap.acquire(timeout=2.0)
        opens = fake.state["opens"]
        cap.acquire(timeout=2.0)
        assert fake.state["opens"] == opens, "same window must reuse one connection"
    finally:
        cap.stop()


def test_disconnects_after_idle():
    from worker.capture import OnDemandCapture
    fake = FakeCV2()
    cap = OnDemandCapture("c1", "rtsp://x/y", cv2_module=fake, idle_close_s=0.15, reconnect_min=0.02)
    cap.start()
    try:
        cap.acquire(timeout=2.0)
        assert _wait(lambda: cap.is_connected() is False, timeout=2.0), "idle must close the stream"
    finally:
        cap.stop()


def test_acquire_times_out_when_source_unavailable():
    from worker.capture import OnDemandCapture
    cap = OnDemandCapture("c1", "rtsp://x/y", cv2_module=ClosedCV2(),
                          idle_close_s=0.2, reconnect_min=0.02)
    cap.start()
    try:
        frame, seq = cap.acquire(timeout=0.4)
        assert frame is None and seq == 0
    finally:
        cap.stop()


def test_unavailable_source_fails_fast_without_holding_slot():
    """源连不上时必须快速返回（不空等整个 timeout），否则一路坏源会占死节点在途槽。"""
    import time as _t
    from worker.capture import OnDemandCapture
    cap = OnDemandCapture("c1", "rtsp://x/y", cv2_module=ClosedCV2(),
                          idle_close_s=0.2, reconnect_min=0.3)
    cap.start()
    try:
        cap.acquire(timeout=1.0)  # 首次触发连接失败并进入退避
        t0 = _t.time()
        frame, seq = cap.acquire(timeout=4.0)
        dt = _t.time() - t0
        assert frame is None and seq == 0
        assert dt < 0.5, f"dead source must fail fast, took {dt:.2f}s (timeout=4.0)"
    finally:
        cap.stop()
