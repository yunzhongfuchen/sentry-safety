"""睡岗"真有人"门控测试：人体置信度下限 + 与人框重合度。

覆盖主机侧 process_frame 与 worker 侧 decode_yolo_pose 两条路径，
保证空场景幽灵人体不再被判睡岗、真人躺姿不受影响。
"""
import numpy as np
import pytest

from backend.safety_detection.sleep_detect import (
    PERSON_IOU_MIN,
    PERSON_MIN_SCORE,
    person_gate,
    person_overlap_ok,
    process_frame,
)
from worker.pose import decode_yolo_pose, person_gate as worker_person_gate

# 原帧（480x640）里一个横卧的人：头 1 + 双肩 + 双髋，躯干轴接近水平
LYING_BOX = [80, 80, 320, 280]
LYING_KPTS = {
    0: (120.0, 80.0),    # nose
    5: (100.0, 100.0),   # 左肩
    6: (160.0, 120.0),   # 右肩
    11: (230.0, 105.0),  # 左髋
    12: (290.0, 125.0),  # 右髋
}


def _lying_keypoints():
    kp = np.zeros((17, 3), dtype=np.float64)
    for idx, (x, y) in LYING_KPTS.items():
        kp[idx] = (x, y, 0.9)
    return kp


# ---------- 纯函数 ----------

def test_person_gate_rejects_low_score_without_person_boxes():
    ok, why = person_gate(PERSON_MIN_SCORE - 0.1, LYING_BOX)
    assert ok is False and why == 'low_person_score'


def test_person_gate_accepts_high_score_without_person_boxes():
    ok, why = person_gate(PERSON_MIN_SCORE + 0.1, LYING_BOX)
    assert ok is True and why == ''


def test_person_gate_rejects_empty_person_boxes():
    ok, why = person_gate(0.9, LYING_BOX, person_boxes=[])
    assert ok is False and why == 'no_person'


def test_person_gate_requires_overlap_with_person_boxes():
    far = [[0, 0, 40, 40]]
    assert person_overlap_ok(LYING_BOX, far) is False
    ok, why = person_gate(0.9, LYING_BOX, person_boxes=far)
    assert ok is False and why == 'no_person_overlap'

    near = [[70, 70, 330, 290]]
    assert person_overlap_ok(LYING_BOX, near) is True
    ok, why = person_gate(0.9, LYING_BOX, person_boxes=near)
    assert ok is True and why == ''


def test_person_gate_accepts_box_inside_person_even_with_low_iou():
    """人蜷缩时姿态框偏移，中心点落在人框内也应放行。"""
    big = [[0, 0, 600, 470]]
    assert person_overlap_ok(LYING_BOX, big) is True


def test_worker_person_gate_matches_host():
    for score in (0.1, 0.44, 0.45, 0.9):
        for boxes in (None, [], [[0, 0, 40, 40]], [[70, 70, 330, 290]]):
            assert worker_person_gate(score, LYING_BOX, boxes) == \
                person_gate(score, LYING_BOX, boxes)


# ---------- 主机侧 process_frame ----------

class _Tensor:
    def __init__(self, arr):
        self._arr = arr

    def cpu(self):
        return self

    def numpy(self):
        return self._arr

    def __float__(self):
        return float(self._arr)


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = [_Tensor(np.asarray(b, dtype=np.float32)) for b in xyxy]
        self.conf = [_Tensor(np.float32(c)) for c in conf]

    def __len__(self):
        return len(self.conf)


class _Keypoints:
    def __init__(self, data):
        self.data = [_Tensor(np.asarray(k, dtype=np.float32)) for k in data]


class _Result:
    def __init__(self, boxes, keypoints):
        self.boxes = boxes
        self.keypoints = keypoints


class _FakePoseModel:
    def __init__(self, result):
        self._result = result

    def predict(self, frame, **kwargs):
        return [self._result]


def _fake_model(score):
    return _FakePoseModel(_Result(
        _Boxes([LYING_BOX], [score]),
        _Keypoints([_lying_keypoints()]),
    ))


def test_process_frame_keeps_real_person():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    out = process_frame(_fake_model(0.9), frame)
    assert len(out) == 1 and out[0]['sleeping'] is True


def test_process_frame_drops_ghost_person_in_empty_scene():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert process_frame(_fake_model(0.2), frame) == []


def test_process_frame_drops_pose_without_matching_person_box():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert process_frame(_fake_model(0.9), frame, person_boxes=[]) == []
    assert process_frame(_fake_model(0.9), frame,
                         person_boxes=[[0, 0, 40, 40]]) == []
    kept = process_frame(_fake_model(0.9), frame,
                          person_boxes=[[70, 70, 330, 290]])
    assert len(kept) == 1 and kept[0]['sleeping'] is True


def test_process_frame_threshold_is_configurable():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    assert process_frame(_fake_model(0.2), frame, person_min_score=0.1) != []


# ---------- worker 侧 decode_yolo_pose ----------

def _pose_out(num_kpts=17, kpt_dim=3, anchors=2):
    return np.zeros((1, 4 + 1 + num_kpts * kpt_dim, anchors), dtype=np.float32)


def _lying_pose_out(score=0.9):
    out = _pose_out()
    out[0, 0, 0] = 200.0   # cx -> 原帧中心 200
    out[0, 1, 0] = 240.0   # cy
    out[0, 2, 0] = 240.0   # w（AR 1.2）
    out[0, 3, 0] = 266.667
    out[0, 4, 0] = score
    # 输入空间 640 -> 原帧 640x480：x 不缩放，y * 0.75
    for idx, (x, y) in LYING_KPTS.items():
        out[0, 5 + idx * 3 + 0, 0] = x
        out[0, 5 + idx * 3 + 1, 0] = y / 0.75
        out[0, 5 + idx * 3 + 2, 0] = 0.9
    return out


def test_decode_pose_keeps_high_score_lying_person():
    subjects = decode_yolo_pose([_lying_pose_out(0.9)], (480, 640))
    assert len(subjects) == 1 and subjects[0]['sleeping'] is True


def test_decode_pose_ghost_is_not_sleeping():
    # conf_floor 放到 0.1，让 0.2 分的幽灵人体先通过解码，再由人体门控否决睡岗
    subjects = decode_yolo_pose([_lying_pose_out(0.2)], (480, 640), conf_floor=0.1)
    assert len(subjects) == 1
    assert subjects[0]['sleeping'] is False
    assert subjects[0]['sleep_reason'] == 'rejected_low_person_score'


def test_decode_pose_requires_overlap_when_person_boxes_given():
    out = _lying_pose_out(0.9)
    far = decode_yolo_pose([out], (480, 640), person_boxes=[[0, 0, 20, 20]])
    assert len(far) == 1 and far[0]['sleeping'] is False
    assert far[0]['sleep_reason'] == 'rejected_no_person_overlap'

    empty = decode_yolo_pose([out], (480, 640), person_boxes=[])
    assert empty[0]['sleep_reason'] == 'rejected_no_person'

    near = decode_yolo_pose([out], (480, 640), person_boxes=[[70, 70, 330, 290]])
    assert near[0]['sleeping'] is True


def test_decode_pose_person_min_score_param_overrides_default():
    out = _lying_pose_out(0.2)
    subjects = decode_yolo_pose([out], (480, 640), conf_floor=0.1,
                               person_min_score=0.1)
    assert subjects[0]['sleeping'] is True
