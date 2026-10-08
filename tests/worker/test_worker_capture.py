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


def test_last_frame_age_s_none_then_value():
    from worker.capture import CameraCapture
    cap = CameraCapture("c1", "fake.mp4", cv2_module=FakeCV2({}))
    assert cap.last_frame_age_s() is None
    cap.start()
    try:
        assert _wait(lambda: cap.latest()[1] >= 1)
        age = cap.last_frame_age_s()
        assert age is not None and 0.0 <= age < 5.0
    finally:
        cap.stop()
