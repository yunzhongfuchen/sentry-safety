"""主机侧远程采样网格单测：同刻到期类型合并成一次请求，网格门控防止频繁发起。"""
import threading
import time
from collections import defaultdict
from unittest.mock import Mock

from backend.safety_detection.detector_core import MultiDetector, TypeSchedule


class FakeRemote:
    def __init__(self):
        self.submitted = []
        self.busy = set()

    def is_remote(self, camera_id):
        return True

    def is_busy(self, camera_id, dtype):
        return (camera_id, dtype) in self.busy

    def submit_detect(self, camera_id, dtypes):
        self.submitted.append((camera_id, list(dtypes)))


def _schedule(dtype, interval=10.0, verification=1.0, sampling=False, cooldown=0.0):
    return TypeSchedule(
        dtype=dtype, enabled=True, interval=interval, threshold=0.5,
        cooldown=cooldown, verification_frame_interval=verification,
        sampling_active=sampling,
    )


def _detector(schedules, remote):
    det = MultiDetector.__new__(MultiDetector)
    det._lock = threading.RLock()
    det._schedules = {"cam1": schedules}
    det._alert_states = defaultdict(dict)
    det._cooldowns = defaultdict(dict)
    det._remote_grid = {}
    det.remote_detector = remote
    det.camera_manager = Mock()
    return det


def test_merges_all_due_types_into_single_request():
    remote = FakeRemote()
    det = _detector({"fire": _schedule("fire"), "smoke": _schedule("smoke"),
                     "mask": _schedule("mask")}, remote)
    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 1
    cam, dtypes = remote.submitted[0]
    assert cam == "cam1"
    assert sorted(dtypes) == ["fire", "mask", "smoke"]


def test_grid_gates_repeat_calls_within_step():
    remote = FakeRemote()
    det = _detector({"fire": _schedule("fire", interval=10.0)}, remote)
    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 1
    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 1  # 网格未到期，第二次不发起
    assert det._remote_grid["cam1"] > time.time()


def test_grid_step_picks_min_interval_across_types():
    schedules = {"slow": _schedule("slow", interval=10.0),
                 "fast": _schedule("fast", interval=2.0)}
    assert MultiDetector._remote_grid_step(schedules) == 2.0


def test_grid_step_uses_verification_interval_when_sampling():
    schedules = {"fire": _schedule("fire", interval=10.0, verification=1.0, sampling=True)}
    assert MultiDetector._remote_grid_step(schedules) == 1.0


def test_grid_step_ignores_externally_managed_types():
    managed = _schedule("gpu", interval=0.2)
    managed.externally_managed = True
    schedules = {"gpu": managed, "fire": _schedule("fire", interval=10.0)}
    assert MultiDetector._remote_grid_step(schedules) == 10.0


def test_grid_step_defaults_when_no_schedules():
    assert MultiDetector._remote_grid_step({}) == 0.5


def test_cooldown_and_busy_types_are_excluded():
    remote = FakeRemote()
    remote.busy.add(("cam1", "smoke"))
    det = _detector({"fire": _schedule("fire", cooldown=60.0),
                     "smoke": _schedule("smoke", cooldown=60.0)}, remote)
    det._cooldowns["cam1"]["fire"] = time.time()
    det._process_remote_camera("cam1")
    assert remote.submitted == []


def test_no_due_types_does_not_submit():
    remote = FakeRemote()
    schedule = _schedule("fire", interval=10.0)
    schedule.last_run = time.time()
    det = _detector({"fire": schedule}, remote)
    det._process_remote_camera("cam1")
    assert remote.submitted == []


def test_sampling_start_rearms_grid(monkeypatch):
    """命中开始新一轮采样时应解除本路网格门闩，使复核帧按 verification_frame_interval
    及时补抽，而不是被拖到 interval 到期（回归：两帧实际相隔约 10s）。"""
    import numpy as np
    import backend.safety_detection.detector_core as dc

    clock = {"t": 100.0}
    monkeypatch.setattr(dc.time, "time", lambda: clock["t"])

    remote = FakeRemote()
    sched = _schedule("fire", interval=10.0, verification=1.0)
    sched.verification_frame_count = 2
    sched.consecutive_required = 1
    det = _detector({"fire": sched}, remote)
    det.trigger_callback = None
    det.vlm_queue = None
    det._latest_results = {}

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 1

    hit = {"detected": True, "max_confidence": 0.9,
           "boxes": [[1, 1, 10, 10]], "scores": [0.9]}
    det._handle_standard_detection("cam1", "fire", frame, hit, sched, now=clock["t"])
    assert sched.sampling_active is True

    clock["t"] = 101.0
    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 2


class _FakeCameraManager:
    def __init__(self, online=True):
        self.online = online

    def get_camera_status(self, camera_id):
        return {"camera_id": camera_id, "online": self.online}


def test_offline_remote_camera_backs_off(monkeypatch):
    """离线的远端相机按指数退避探测，避免占满 worker 并发拖垮同节点活相机。"""
    import backend.safety_detection.detector_core as dc

    clock = {"t": 1000.0}
    monkeypatch.setattr(dc.time, "time", lambda: clock["t"])

    remote = FakeRemote()
    det = _detector({"fire": _schedule("fire", interval=10.0)}, remote)
    det.camera_manager = _FakeCameraManager(online=False)
    det._remote_offline_fails = {}
    det._remote_offline_probe_base_s = 15.0
    det._remote_offline_probe_max_s = 300.0

    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 1          # first probe

    clock["t"] = 1005.0
    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 1          # inside backoff, no dispatch

    clock["t"] = 1016.0
    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 2          # past 15s backoff -> probe again
    assert det._remote_offline_fails["cam1"] == 2


def test_online_remote_camera_not_throttled(monkeypatch):
    """在线相机不受退避影响，按 interval 正常派发。"""
    import backend.safety_detection.detector_core as dc

    clock = {"t": 1000.0}
    monkeypatch.setattr(dc.time, "time", lambda: clock["t"])

    remote = FakeRemote()
    det = _detector({"fire": _schedule("fire", interval=10.0)}, remote)
    det.camera_manager = _FakeCameraManager(online=True)
    det._remote_offline_fails = {}

    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 1
    clock["t"] = 1005.0
    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 1          # before interval
    clock["t"] = 1011.0
    det._process_remote_camera("cam1")
    assert len(remote.submitted) == 2          # interval reached
    assert det._remote_offline_fails == {}


def test_force_remote_probe_bypasses_grid(monkeypatch):
    """补流成功后立刻捅一次探测：不受采样网格门闩限制。"""
    import backend.safety_detection.detector_core as dc

    clock = {"t": 1000.0}
    monkeypatch.setattr(dc.time, "time", lambda: clock["t"])

    remote = FakeRemote()
    det = _detector({"fire": _schedule("fire", interval=10.0)}, remote)
    det._remote_grid["cam1"] = 9999.0          # 网格门闩还远未到期

    assert det.force_remote_probe("cam1") is True
    assert len(remote.submitted) == 1
    assert det._remote_grid["cam1"] == 9999.0  # 不改网格


def test_force_remote_probe_skips_busy_types(monkeypatch):
    """同类型已有请求在飞时不再重复发。"""
    import backend.safety_detection.detector_core as dc

    monkeypatch.setattr(dc.time, "time", lambda: 1000.0)
    remote = FakeRemote()
    remote.busy.add(("cam1", "fire"))
    det = _detector({"fire": _schedule("fire")}, remote)

    assert det.force_remote_probe("cam1") is False
    assert remote.submitted == []


def test_force_remote_probe_ignores_local_camera():
    """本地解码相机没有远端适配器，不能补探测。"""
    remote = FakeRemote()
    det = _detector({"fire": _schedule("fire")}, remote)
    det.remote_detector = None

    assert det.force_remote_probe("cam1") is False
    assert remote.submitted == []
