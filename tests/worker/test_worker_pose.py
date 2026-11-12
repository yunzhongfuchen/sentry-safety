"""worker 侧 pose 解码 / 睡姿判定测试（不需要 TPU，也不走 ultralytics 推理）。

覆盖：
- analyze_sleep 移植与主机实现逐值一致（差分）；
- decode_yolo_pose 的通道拆分 / 缩放 / conf_floor / 通道不匹配；
- WorkerDetector 对 yolo_pose 类型回传 pose_subjects。
"""
import numpy as np
import pytest

from worker.detect import BModelCache, WorkerDetector
from worker.pose import analyze_sleep, decode_yolo_pose, subjects_payload


# ---------------------------------------------------------------------------
# analyze_sleep 移植一致性
# ---------------------------------------------------------------------------

def test_analyze_sleep_matches_host_impl():
    from safety_detection.sleep_detect import analyze_sleep as host_analyze
    rng = np.random.default_rng(0)
    for _ in range(200):
        kp = np.zeros((17, 3))
        kp[:, 0] = rng.uniform(0, 200, 17)
        kp[:, 1] = rng.uniform(0, 200, 17)
        kp[:, 2] = rng.uniform(0, 1, 17)
        x1, y1, w, h = rng.uniform(0, 50), rng.uniform(0, 50), rng.uniform(20, 200), rng.uniform(20, 200)
        bbox = [x1, y1, x1 + w, y1 + h]
        a = analyze_sleep(kp, bbox)
        b = host_analyze(kp, bbox)
        for key in ("is_sleeping", "posture", "posture_label", "sleep_reason"):
            assert a[key] == b[key]
        for key in ("sleep_confidence", "aspect_ratio", "head_drop", "shoulder_sym", "hip_sym"):
            assert float(a[key]) == float(b[key])


# ---------------------------------------------------------------------------
# decode_yolo_pose
# ---------------------------------------------------------------------------

def _pose_out(num_kpts=17, kpt_dim=3, anchors=6):
    return np.zeros((1, 4 + 1 + num_kpts * kpt_dim, anchors), dtype=np.float32)


def test_decode_pose_scales_box_and_keypoints():
    out = _pose_out()
    out[0, 0, 0] = 320.0   # cx
    out[0, 1, 0] = 320.0   # cy
    out[0, 2, 0] = 200.0   # w  -> AR 2.0
    out[0, 3, 0] = 100.0   # h
    out[0, 4, 0] = 0.9     # person conf
    # 关键点 0 (nose) 放在输入空间 (320, 320)，应缩放到原帧 (320, 240)
    out[0, 5 + 0, 0] = 320.0
    out[0, 5 + 1, 0] = 320.0
    out[0, 5 + 2, 0] = 0.8

    subjects = decode_yolo_pose([out], (480, 640), conf_floor=0.25, input_size=640)
    assert len(subjects) == 1
    s = subjects[0]
    # 只有 1 个可见关键点（且是头部），不再仅凭 bbox 宽高比判睡
    assert s["sleeping"] is False
    assert s["sleep_reason"] == "insufficient_keypoints"
    # y 方向按 orig_h/input = 480/640 = 0.75 缩放：cy=320->240, h=100->75
    assert s["box"] == [220, 202, 420, 277]
    kp = s["keypoints"]
    assert kp.shape == (17, 3)
    assert kp[0][0] == pytest.approx(320.0) and kp[0][1] == pytest.approx(240.0)


def test_decode_pose_lying_with_torso_keypoints():
    """双肩+双髋可见且躯干轴接近水平 → 判躺姿（证据充足才下结论）"""
    out = _pose_out()
    out[0, 0, 0] = 200.0   # cx（原帧 80..320）
    out[0, 1, 0] = 240.0   # cy（原帧 80..280，y 缩放 0.75）
    out[0, 2, 0] = 240.0   # w -> AR 1.2
    out[0, 3, 0] = 266.667
    out[0, 4, 0] = 0.9
    kpts = {
        0: (120.0, 106.667),    # nose，原帧 (120, 80)
        5: (100.0, 133.333),    # 左肩，原帧 (100, 100)
        6: (160.0, 160.0),      # 右肩，原帧 (160, 120)
        11: (230.0, 140.0),     # 左髋，原帧 (230, 105)
        12: (290.0, 166.667),   # 右髋，原帧 (290, 125)
    }
    for idx, (x, y) in kpts.items():
        out[0, 5 + idx * 3 + 0, 0] = x
        out[0, 5 + idx * 3 + 1, 0] = y
        out[0, 5 + idx * 3 + 2, 0] = 0.9

    subjects = decode_yolo_pose([out], (480, 640), conf_floor=0.25, input_size=640)
    assert len(subjects) == 1
    s = subjects[0]
    assert s["sleeping"] is True
    assert s["sleep_reason"] == "lying (torso)"


def test_decode_pose_conf_floor_filters():
    out = _pose_out()
    out[0, 4, 0] = 0.1  # 低于 conf_floor
    assert decode_yolo_pose([out], (480, 640), conf_floor=0.25) == []


def test_decode_pose_channel_mismatch_returns_empty():
    small = np.zeros((1, 10, 5), dtype=np.float32)
    assert decode_yolo_pose([small], (480, 640), num_kpts=17) == []


def test_decode_pose_accepts_2d_output():
    out3 = _pose_out()
    out2 = out3[0]
    out2[0, 0] = 320.0
    out2[1, 0] = 320.0
    out2[2, 0] = 200.0
    out2[3, 0] = 100.0
    out2[4, 0] = 0.9
    subjects = decode_yolo_pose([out2], (480, 640), conf_floor=0.25)
    assert len(subjects) == 1


def test_subjects_payload_is_json_safe():
    out = _pose_out()
    out[0, 4, 0] = 0.9
    subjects = decode_yolo_pose([out], (480, 640), conf_floor=0.25)
    import json
    payload = subjects_payload(subjects)
    json.dumps(payload)  # 不抛异常即证明无 numpy 类型
    assert isinstance(payload[0]["keypoints"][0][0], float)
    assert payload[0]["posture"] in ("仰卧", "俯卧", "侧卧", "站立/坐姿", "未睡眠")


# ---------------------------------------------------------------------------
# WorkerDetector：yolo_pose 分支回传 pose_subjects
# ---------------------------------------------------------------------------

class FakePoseRunner:
    def __init__(self, path):
        self.path = path
        self.net_name = "pose0"
        self.input_shapes = [[1, 3, 64, 64]]
        self.input_dtypes = [0]
        self.input_scales = [1.0]
        self.input_zero_points = [0]
        self.calls = 0
        self._out = np.zeros((1, 56, 6), dtype=np.float32)
        self._out[0, 0, 0] = 32.0
        self._out[0, 1, 0] = 32.0
        self._out[0, 2, 0] = 16.0
        self._out[0, 3, 0] = 8.0
        self._out[0, 4, 0] = 0.9

    def infer(self, inputs):
        self.calls += 1
        return [self._out.copy()]

    def close(self):
        pass


def _pose_spec():
    return {
        "camera_id": "cam1",
        "source": "rtsp://x",
        "types": {
            "sleep": {
                "post_process": "yolo_pose",
                "models": [{"model_key": "yolov8s-pose", "bmodel": "pose.bmodel",
                            "conf_floor": 0.25, "classes": [], "pixel_scale": 0.00392156862745098}],
            }
        },
    }


def test_worker_detect_pose_emits_pose_subjects():
    detector = WorkerDetector(model_cache=BModelCache(factory=FakePoseRunner), encode_jpeg=False)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    payload = detector.run("cam1", _pose_spec(), ["sleep"], frame)
    subjects = payload["types"]["sleep"]["pose_subjects"]
    assert len(subjects) == 1
    assert len(subjects[0]["keypoints"]) == 17
    assert "box" in subjects[0] and "sleeping" in subjects[0]
    assert "raw_by_model" not in payload["types"]["sleep"]


def test_worker_detect_skips_pose_when_type_not_in_spec():
    detector = WorkerDetector(model_cache=BModelCache(factory=FakePoseRunner), encode_jpeg=False)
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    payload = detector.run("cam1", _pose_spec(), ["fire"], frame)
    assert payload["types"] == {}
