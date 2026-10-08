"""精度门比较逻辑单测（纯 numpy/pytest，不依赖 onnxruntime/cv2）。"""
from tools.precision_gate import compare, evaluate_gate, iou_xyxy, match_frame


def _box(cls, conf, xyxy):
    return {"class_id": cls, "confidence": conf, "xyxy": list(xyxy)}


def test_iou_basic():
    assert iou_xyxy([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert iou_xyxy([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert 0.3 < iou_xyxy([0, 0, 10, 10], [5, 0, 15, 10]) < 0.4


def test_match_frame_class_aware_and_greedy():
    ref = [_box(2, 0.9, [0, 0, 10, 10]), _box(3, 0.8, [0, 0, 10, 10])]
    cand = [_box(2, 0.88, [1, 1, 11, 11]), _box(2, 0.5, [100, 100, 110, 110])]
    pairs, misses, extras = match_frame(ref, cand, 0.5)
    assert len(pairs) == 1 and pairs[0][1]["class_id"] == 2
    assert len(misses) == 1 and misses[0]["class_id"] == 3     # 类别不同不算匹配
    assert len(extras) == 1 and extras[0]["xyxy"][0] == 100


def _run(ref_frames, cand_frames, **kw):
    report = compare({"frames": ref_frames}, {"frames": cand_frames})
    return report, evaluate_gate(report, **kw)


def test_gate_passes_on_identical_frames():
    frames = [{"image": "a.jpg", "boxes": [_box(2, 0.9, [0, 0, 10, 10])]},
              {"image": "b.jpg", "boxes": []}]
    report, (passed, reasons) = _run(frames, frames)
    assert passed, reasons
    assert report["recall"] == 1.0 and report["precision"] == 1.0
    assert report["mean_score_dev"] == 0.0


def test_gate_fails_on_missed_box():
    ref = [{"image": "a.jpg", "boxes": [_box(2, 0.9, [0, 0, 10, 10])]}]
    cand = [{"image": "a.jpg", "boxes": [_box(2, 0.9, [200, 200, 210, 210])]}]
    report, (passed, reasons) = _run(ref, cand)
    assert not passed
    assert report["recall"] == 0.0 and report["frames_with_miss"] == 1
    assert any("漏检" in r for r in reasons)


def test_gate_fails_on_score_drift():
    ref = [{"image": "a.jpg", "boxes": [_box(2, 0.9, [0, 0, 10, 10])]}]
    cand = [{"image": "a.jpg", "boxes": [_box(2, 0.5, [0, 0, 10, 10])]}]
    report, (passed, reasons) = _run(ref, cand)
    assert not passed and report["mean_score_dev"] == 0.4
    assert any("score" in r for r in reasons)


def test_gate_flags_missing_frames_on_candidate():
    ref = [{"image": "a.jpg", "boxes": []}, {"image": "b.jpg", "boxes": []}]
    cand = [{"image": "a.jpg", "boxes": []}]
    report, (passed, reasons) = _run(ref, cand)
    assert not passed and report["frames_missing_on_candidate"] == ["b.jpg"]


def test_negative_frames_do_not_fail_gate():
    frames = [{"image": "a.jpg", "boxes": []}, {"image": "b.jpg", "boxes": []}]
    report, (passed, _) = _run(frames, frames)
    assert passed and report["ref_boxes"] == 0
