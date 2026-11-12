"""worker 侧姿态（yolo_pose）解码 + 睡姿判定。

与主机本地路径（backend/safety_detection/sleep_detect.py 的 analyze_sleep /
dedupe_subjects）保持一致，但**不依赖 ultralytics**：节点上只有 libbmrt，
姿态模型输出是 tensor，这里做纯 numpy 解码。

输出 `pose_subjects`（回传给主机，由 backend/remote/result.pose_result_from_subjects
包装成标准 result）：
    {"box": [x1,y1,x2,y2], "score": float, "sleeping": bool,
     "sleep_confidence": float, "posture": str, "keypoints": [[x,y,c], ...]}

bmodel 输出契约（与主机 detect 头一致，tpu-mlir 导出 ultralytics 图）：
    (1, 4+nc+17*3, anchors)，通道布局 [cx,cy,w,h, cls..., k0x,k0y,k0c, ...]
    - 框与关键点 x/y 均在模型输入像素空间（640），需按 orig/input 缩放
    - 关键点 conf 已在导出图内做过 sigmoid，直接是 0-1
"""
from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

import numpy as np

# 关键点置信度阈值（与主机 sleep_detect 保持一致）
KPT_CONF_THRESHOLD = 0.4

POSTURE_LABELS = {
    "face_up": "仰卧",
    "face_down": "俯卧",
    "side": "侧卧",
    "standing/sitting": "站立/坐姿",
    "not sleeping": "未睡眠",
}

# ===== 可见关键点证据门槛（与主机 backend/safety_detection/sleep_detect.py 一致）=====
# COCO-17 关键点语义分组。判定睡姿前必须先"看清人"：关键点不够就不下结论，
# 宁可不判（insufficient_keypoints）也不拿残缺骨架猜。
KP_NAMES = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)
HEAD_KPTS = (0, 1, 2, 3, 4)
SHOULDER_KPTS = (5, 6)
HIP_KPTS = (11, 12)
TORSO_KPTS = (5, 6, 11, 12)      # 躯干四锚点：判定躺姿的唯一可靠依据
ARM_KPTS = (7, 8, 9, 10)         # 肘/腕：趴睡压臂的旁证，不作必需
LEG_KPTS = (13, 14, 15, 16)      # 膝/踝：旁证，不作必需

MIN_VISIBLE_KPTS = 6             # 一般判睡结论的最少可见关键点数
MIN_VISIBLE_KPTS_TORSO_ONLY = 4  # 头被遮挡时，允许「双肩+双髋」共 4 点独立成立
MIN_VISIBLE_KPTS_SLUMPED = 5     # 俯视趴伏：头 1 + 躯干 4
TORSO_HORIZONTAL_MAX_DEG = 30.0  # 肩中点→髋中点 与水平线夹角 ≤ 30° 判为横卧

# ===== 人体框交叉校验（与主机 backend/safety_detection/sleep_detect.py 一致）=====
# 空场景里姿态模型会给出低分的"幽灵人体"，拼出像躺的骨架直接误报睡岗。
# 判睡之前必须先确认画面里真有一个人：人体置信度达标，或独立的行人框与姿态框重合。
PERSON_MIN_SCORE = 0.45          # 人体（pose 自带 person）置信度下限
PERSON_IOU_MIN = 0.30            # 人体框与姿态框重合度下限


def keypoint_evidence(keypoints, thr=KPT_CONF_THRESHOLD):
    """统计可见关键点证据，供睡姿判定做「证据是否充分」的门控。"""
    kp = np.asarray(keypoints)
    count = lambda idxs: sum(1 for i in idxs if float(kp[i, 2]) > thr)  # noqa: E731
    visible = [i for i in range(len(kp)) if float(kp[i, 2]) > thr]

    shoulder_n, hip_n = count(SHOULDER_KPTS), count(HIP_KPTS)
    torso_ok = shoulder_n >= 1 and hip_n >= 1

    torso_angle = None
    if torso_ok:
        s_pts = np.array([kp[i, :2] for i in SHOULDER_KPTS if float(kp[i, 2]) > thr],
                         dtype=float)
        h_pts = np.array([kp[i, :2] for i in HIP_KPTS if float(kp[i, 2]) > thr],
                         dtype=float)
        vec = h_pts.mean(axis=0) - s_pts.mean(axis=0)
        if float(np.hypot(vec[0], vec[1])) > 1e-3:
            torso_angle = float(np.degrees(np.arctan2(abs(vec[1]), abs(vec[0]))))

    missing = []
    if shoulder_n == 0:
        missing.append("shoulder")
    if hip_n == 0:
        missing.append("hip")

    return {
        "visible": visible,
        "visible_n": len(visible),
        "visible_names": [KP_NAMES[i] for i in visible if i < len(KP_NAMES)],
        "head_n": count(HEAD_KPTS),
        "shoulder_n": shoulder_n,
        "hip_n": hip_n,
        "torso_n": count(TORSO_KPTS),
        "arm_n": count(ARM_KPTS),
        "leg_n": count(LEG_KPTS),
        "torso_ok": torso_ok,
        "torso_angle": torso_angle,
        "torso_horizontal": (torso_angle is not None
                             and torso_angle <= TORSO_HORIZONTAL_MAX_DEG),
        "enough": len(visible) >= MIN_VISIBLE_KPTS,
        "missing": missing,
    }


def analyze_sleep(keypoints, bbox):
    """根据 YOLOv8-pose 关键点分析睡姿（主机 sleep_detect.analyze_sleep 的移植，逐值一致）。"""
    x1, y1, x2, y2 = bbox
    bbox_w = x2 - x1
    bbox_h = y2 - y1
    aspect_ratio = bbox_w / max(bbox_h, 1)

    if aspect_ratio > 1.5:
        lying_score = min(aspect_ratio / 2.0, 1.0)
    elif aspect_ratio > 1.2:
        lying_score = 0.6
    else:
        lying_score = max(0, aspect_ratio / 1.2) * 0.3

    face_kpts = keypoints[0:5, 2]
    head_conf = float(np.mean(face_kpts))

    face_vis = float(np.mean(keypoints[[0, 1, 2], 2]))
    eye_vis = float(np.mean(keypoints[[1, 2], 2]))

    l_s, r_s = float(keypoints[5, 2]), float(keypoints[6, 2])
    l_h, r_h = float(keypoints[11, 2]), float(keypoints[12, 2])

    sh_y_vals, sh_x_vals = [], []
    if l_s > KPT_CONF_THRESHOLD:
        sh_y_vals.append(float(keypoints[5, 1]))
        sh_x_vals.append(float(keypoints[5, 0]))
    if r_s > KPT_CONF_THRESHOLD:
        sh_y_vals.append(float(keypoints[6, 1]))
        sh_x_vals.append(float(keypoints[6, 0]))

    hp_y_vals, hp_x_vals = [], []
    if l_h > KPT_CONF_THRESHOLD:
        hp_y_vals.append(float(keypoints[11, 1]))
        hp_x_vals.append(float(keypoints[11, 0]))
    if r_h > KPT_CONF_THRESHOLD:
        hp_y_vals.append(float(keypoints[12, 1]))
        hp_x_vals.append(float(keypoints[12, 0]))

    shoulder_level = 0.5
    shoulder_sym = 0.5
    hip_sym = 0.5

    if len(sh_y_vals) == 2:
        shoulder_y_diff = abs(sh_y_vals[0] - sh_y_vals[1]) / max(bbox_w, 1)
        shoulder_level = 1.0 - min(shoulder_y_diff, 1.0)
    if len(sh_x_vals) == 2:
        shoulder_sym = 1.0 - abs(sh_x_vals[0] - sh_x_vals[1]) / max(bbox_w, 1)
    if len(hp_x_vals) == 2:
        hip_sym = 1.0 - abs(hp_x_vals[0] - hp_x_vals[1]) / max(bbox_w, 1)

    head_kpt_indices = [0, 1, 2, 3, 4]
    head_below_shoulder = False
    head_drop = 0.0
    head_visible_count = 0
    head_kpt_low_conf = 0

    if len(sh_y_vals) > 0:
        avg_sh_y = np.mean(sh_y_vals)
        min_sh_y = min(sh_y_vals)
        drops = []
        for idx in head_kpt_indices:
            conf = float(keypoints[idx, 2])
            if conf > KPT_CONF_THRESHOLD:
                head_visible_count += 1
                drop = (float(keypoints[idx, 1]) - avg_sh_y) / max(bbox_h, 1)
                drop_min = (float(keypoints[idx, 1]) - min_sh_y) / max(bbox_h, 1)
                drops.append(drop)
                drops.append(drop_min)
            elif conf > 0.15:
                drop = (float(keypoints[idx, 1]) - avg_sh_y) / max(bbox_h, 1)
                drop_min = (float(keypoints[idx, 1]) - min_sh_y) / max(bbox_h, 1)
                if drop > 0:
                    head_kpt_low_conf += 1
                if drop_min > 0:
                    drops.append(drop)
                    drops.append(drop_min)
        if drops:
            head_drop = max(drops)
            head_below_shoulder = head_drop > 0.0

    head_hidden = head_visible_count == 0 and len(sh_y_vals) > 0

    head_shoulder_disp = 0.0
    head_shoulder_dy = 0.0
    if head_visible_count > 0 and len(sh_y_vals) > 0:
        head_pts_2d = np.array([keypoints[i, :2] for i in head_kpt_indices
                                if keypoints[i, 2] > KPT_CONF_THRESHOLD])
        head_c = head_pts_2d.mean(axis=0)
        sh_c = np.array([np.mean(sh_x_vals), np.mean(sh_y_vals)])
        head_shoulder_disp = float(np.linalg.norm(head_c - sh_c) / max(bbox_h, 1))
        head_shoulder_dy = float((head_c[1] - sh_c[1]) / max(bbox_h, 1))

    head_drop_ratio = head_drop if head_below_shoulder else 0.0

    # ===== 证据门槛 =====
    # 关键点不全时，bbox 宽高比和残缺点位都会给出误导性结论（侧身站立、抱箱子、
    # 背影都可能 AR>1.5；缺髋则无从判断躯干朝向），因此每个分支都要先过证据关。
    ev = keypoint_evidence(keypoints)
    torso_angle = ev["torso_angle"]

    torso_vertical = torso_angle is not None and torso_angle >= 60.0
    lying_by_torso = (ev["torso_ok"] and ev["torso_horizontal"] and aspect_ratio > 1.0
                      and ev["visible_n"] >= MIN_VISIBLE_KPTS_TORSO_ONLY)
    lying_by_ar = (aspect_ratio > 1.5 and ev["torso_ok"] and not torso_vertical
                   and ev["visible_n"] >= MIN_VISIBLE_KPTS)
    head_on_desk_ok = (head_visible_count >= 1 and ev["shoulder_n"] >= 1
                       and ev["visible_n"] >= MIN_VISIBLE_KPTS)
    head_hidden_ok = (ev["shoulder_n"] == 2 and ev["hip_n"] >= 1
                      and ev["visible_n"] >= MIN_VISIBLE_KPTS_TORSO_ONLY)
    head_side_ok = (head_visible_count == 1 and ev["shoulder_n"] == 2
                    and ev["visible_n"] >= MIN_VISIBLE_KPTS_TORSO_ONLY)
    slumped_ok = (1 <= head_visible_count <= 3 and ev["shoulder_n"] >= 1
                  and ev["visible_n"] >= MIN_VISIBLE_KPTS_SLUMPED)

    if lying_by_torso and head_drop <= 0.1:
        horiz = 1.0 - torso_angle / 90.0 if torso_angle is not None else 0.5
        sleep_score = min(0.55 + 0.35 * horiz, 1.0)
        is_sleeping = True
        sleep_reason = "lying"
    elif lying_by_ar and head_drop <= 0.1:
        sleep_score = min(aspect_ratio / 2.0, 1.0)
        is_sleeping = True
        sleep_reason = "lying"
    elif head_drop_ratio > 0.08 and aspect_ratio > 0.7:
        if head_on_desk_ok:
            sleep_score = min(0.5 + head_drop_ratio, 1.0)
            is_sleeping = True
            sleep_reason = "head_on_desk"
        else:
            sleep_score, is_sleeping, sleep_reason = 0.0, False, "insufficient_keypoints"
    elif head_hidden and aspect_ratio > 0.7:
        if head_hidden_ok:
            sleep_score, is_sleeping, sleep_reason = 0.5, True, "head_hidden"
        else:
            sleep_score, is_sleeping, sleep_reason = 0.0, False, "insufficient_keypoints"
    elif (head_visible_count == 1 and len(sh_y_vals) > 0
          and head_drop > -0.05 and aspect_ratio > 0.7):
        if head_side_ok:
            sleep_score, is_sleeping, sleep_reason = 0.5, True, "head_side"
        else:
            sleep_score, is_sleeping, sleep_reason = 0.0, False, "insufficient_keypoints"
    elif (1 <= head_visible_count <= 3 and len(sh_y_vals) > 0
          and aspect_ratio > 0.7
          and head_shoulder_disp >= 0.13 and head_shoulder_dy >= -0.14):
        if slumped_ok:
            sleep_score, is_sleeping, sleep_reason = 0.5, True, "slumped"
        else:
            sleep_score, is_sleeping, sleep_reason = 0.0, False, "insufficient_keypoints"
    else:
        sleep_score = 0.0
        is_sleeping = False
        sleep_reason = "none"
        # 可见点不足时，"不判睡"的根因是看不清人，而不是"看清了确实没睡"
        if ev["visible_n"] < MIN_VISIBLE_KPTS:
            sleep_reason = "insufficient_keypoints"

    if is_sleeping:
        face_down_s = (1.0 - face_vis) * 0.5 + (1.0 - eye_vis) * 0.5
        face_up_s = face_vis * 0.4 + shoulder_sym * 0.3 + shoulder_level * 0.3
        side_s = (1.0 - shoulder_sym) * 0.4 + (1.0 - hip_sym) * 0.3 + (1.0 - shoulder_level) * 0.3
        total = face_down_s + face_up_s + side_s
        if total > 0:
            face_down_s /= total
            face_up_s /= total
            side_s /= total
        scores = {'face_down': face_down_s, 'face_up': face_up_s, 'side': side_s}
        posture = max(scores, key=scores.get)
        posture_conf = scores[posture]
    else:
        posture = 'standing/sitting' if aspect_ratio < 0.8 else 'not sleeping'
        posture_conf = max(1.0 - sleep_score, 0.1)
        scores = {}

    if sleep_reason == "lying":
        sleep_reason = "lying (AR)" if lying_by_ar else "lying (torso)"
    elif sleep_reason == "head_on_desk":
        sleep_reason = "head_drop"

    evidence_ok = sleep_reason != "insufficient_keypoints"

    return {
        "is_sleeping": is_sleeping,
        "sleep_confidence": min(sleep_score, 1.0),
        "posture": posture,
        "posture_label": POSTURE_LABELS.get(posture, posture),
        "posture_confidence": posture_conf,
        "posture_scores": scores,
        "aspect_ratio": aspect_ratio,
        "head_conf": head_conf,
        "head_below_shoulder": head_below_shoulder,
        "head_hidden": head_hidden,
        "head_drop": head_drop,
        "sleep_reason": sleep_reason,
        "shoulder_sym": shoulder_sym,
        "hip_sym": hip_sym,
        # ---- 证据门槛诊断字段（主机日志/前端排查用）----
        "evidence_ok": evidence_ok,
        "visible_kpts": ev["visible_n"],
        "visible_kpt_names": ev["visible_names"],
        "torso_ok": ev["torso_ok"],
        "torso_angle": torso_angle,
        "missing_anchors": ev["missing"],
    }


def _upper_body_quality(kp):
    """上半身关键点质量：头(0-4)+肩(5,6) 置信度之和"""
    return float(np.sum(kp[:7, 2]))


def _inter_area(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _box_iou(a, b):
    inter = _inter_area(a, b)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-6)


def _center_inside(box, outer) -> bool:
    """box 的中心点是否落在 outer 内（人蜷缩时框有偏移，靠中心点兜住）。"""
    cx = (float(box[0]) + float(box[2])) / 2.0
    cy = (float(box[1]) + float(box[3])) / 2.0
    return (
        float(outer[0]) <= cx <= float(outer[2])
        and float(outer[1]) <= cy <= float(outer[3])
    )


def person_overlap_ok(pose_box, person_boxes, iou_thr=PERSON_IOU_MIN) -> bool:
    """姿态框与任一人体框是否重合：IoU ≥ 阈值 或 姿态框中心落在人体框内。"""
    for pbox in person_boxes or []:
        if _box_iou(pose_box, pbox) >= iou_thr or _center_inside(pose_box, pbox):
            return True
    return False


def person_gate(score, pose_box, person_boxes=None,
                min_score=PERSON_MIN_SCORE, iou_thr=PERSON_IOU_MIN):
    """判睡前的人体校验，返回 (是否放行, 否决原因)。

    - 有独立行人框：人框为空 → 否决(no_person)；无重合 → 否决(no_person_overlap)
    - 无独立行人框：只按姿态模型自带的人体置信度把关(low_person_score)
    """
    if person_boxes is not None:
        if not person_boxes:
            return False, 'no_person'
        if not person_overlap_ok(pose_box, person_boxes, iou_thr):
            return False, 'no_person_overlap'
        return True, ''
    if float(score) < float(min_score):
        return False, 'low_person_score'
    return True, ''


def dedupe_subjects(subjects, iou_thr=0.5, contain_thr=0.7):
    """同一人重复框去重：IoU 高或一方被包含时，保留上半身关键点质量更高的框。"""
    keep = []
    ordered = sorted(subjects, key=lambda s: _upper_body_quality(s['keypoints']), reverse=True)
    for s in ordered:
        dup = False
        for k in keep:
            inter = _inter_area(s['box'], k['box'])
            if inter <= 0:
                continue
            area_s = (s['box'][2] - s['box'][0]) * (s['box'][3] - s['box'][1])
            area_k = (k['box'][2] - k['box'][0]) * (k['box'][3] - k['box'][1])
            iou = inter / (area_s + area_k - inter + 1e-6)
            containment = inter / (min(area_s, area_k) + 1e-6)
            if iou >= iou_thr or containment >= contain_thr:
                dup = True
                break
        if not dup:
            keep.append(s)
    return keep


def _nms(subjects: List[dict], threshold: float) -> List[dict]:
    """按置信度贪心的跨类 NMS（只按 box/score，向量化）。"""
    if len(subjects) <= 1:
        return subjects
    coords = np.asarray([s['box'] for s in subjects], dtype=np.float64)
    scores = np.asarray([s['score'] for s in subjects], dtype=np.float64)
    areas = (coords[:, 2] - coords[:, 0]) * (coords[:, 3] - coords[:, 1])
    order = np.argsort(-scores, kind='stable')
    keep: List[int] = []
    while order.size:
        best = int(order[0])
        keep.append(best)
        rest = order[1:]
        if rest.size == 0:
            break
        b = coords[best]
        x1 = np.maximum(b[0], coords[rest, 0])
        y1 = np.maximum(b[1], coords[rest, 1])
        x2 = np.minimum(b[2], coords[rest, 2])
        y2 = np.minimum(b[3], coords[rest, 3])
        inter = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
        union = areas[best] + areas[rest] - inter
        iou = np.zeros_like(inter)
        nz = union > 0
        iou[nz] = inter[nz] / union[nz]
        order = rest[iou < threshold]
    return [subjects[i] for i in keep]


def decode_yolo_pose(outputs: Iterable[np.ndarray], orig_shape,
                     conf_floor: float = 0.25, input_size: int = 640,
                     num_kpts: int = 17, kpt_dim: int = 3,
                     nms_threshold: float = 0.5,
                     person_boxes: Optional[Sequence[Sequence[float]]] = None,
                     person_min_score: float = PERSON_MIN_SCORE) -> List[dict]:
    """解码 YOLOv8-pose 输出 -> subject 列表（box / score / keypoints / sleeping...）。

    outputs[0] 形如 (1, 4+nc+num_kpts*kpt_dim, anchors) 或 (…, anchors)。
    orig_shape = (h, w)。返回的 box 与 keypoints 均已缩放到原帧像素空间。

    person_boxes / person_min_score：判睡前的"真有人"校验——低分的幽灵人体和不与
    人框重合的假姿态都不再判睡岗（只影响 sleeping，不剔除展示框）。
    """
    outputs = list(outputs)
    if not outputs or outputs[0] is None:
        return []
    preds = np.asarray(outputs[0])
    if preds.ndim == 3:
        preds = preds[0]
    elif preds.ndim != 2:
        return []
    preds = np.transpose(preds, (1, 0))  # (anchors, 4+nc+nk)
    nk = int(num_kpts) * int(kpt_dim)
    if preds.shape[0] == 0 or preds.shape[1] < 4 + 1 + nk:
        return []
    ncls = preds.shape[1] - 4 - nk
    if ncls < 1:
        return []

    scores = preds[:, 4:4 + ncls]
    conf = scores.max(axis=1)
    mask = conf >= conf_floor
    if not mask.any():
        return []
    sel = np.nonzero(mask)[0]

    h, w = orig_shape[0], orig_shape[1]
    xy = preds[sel, :4].astype(np.float64)
    cx, cy, bw, bh = xy[:, 0], xy[:, 1], xy[:, 2], xy[:, 3]
    boxes = np.stack([
        (cx - bw / 2) / input_size * w,
        (cy - bh / 2) / input_size * h,
        (cx + bw / 2) / input_size * w,
        (cy + bh / 2) / input_size * h,
    ], axis=1).astype(np.int64)

    kpts = preds[sel, 4 + ncls:].reshape(len(sel), int(num_kpts), int(kpt_dim)).astype(np.float64)
    kpts[:, :, 0] = kpts[:, :, 0] / input_size * w
    kpts[:, :, 1] = kpts[:, :, 1] / input_size * h

    subjects: List[dict] = []
    for i in range(len(sel)):
        box = [int(v) for v in boxes[i]]
        kp = kpts[i]
        info = analyze_sleep(kp, box)
        sleeping = bool(info['is_sleeping'])
        if sleeping:
            ok, why = person_gate(
                float(conf[sel[i]]), box, person_boxes, person_min_score)
            if not ok:
                # 空场景幽灵人体或与人框不重合的假姿态：不判睡岗，但保留展示框
                sleeping = False
                info = dict(info, is_sleeping=False, sleep_confidence=0.0,
                            sleep_reason='rejected_' + why)
        subjects.append({
            'box': box,
            'score': float(conf[sel[i]]),
            'keypoints': kp,
            'sleeping': sleeping,
            'sleep_confidence': float(info['sleep_confidence']),
            'posture_label': info['posture_label'],
            'posture': info['posture'],
            'sleep_reason': info['sleep_reason'],
        })

    subjects = _nms(subjects, nms_threshold)
    return dedupe_subjects(subjects)


def subjects_payload(subjects: Sequence[dict]) -> List[dict]:
    """subject 列表 -> JSON 可序列化（keypoints numpy -> 嵌套 list）。"""
    out = []
    for s in subjects or []:
        kp = s.get('keypoints')
        if kp is not None:
            kp = [[float(v) for v in row] for row in np.asarray(kp).tolist()]
        out.append({
            'box': [int(v) for v in s['box']],
            'score': float(s.get('score', 0.0)),
            'sleeping': bool(s.get('sleeping', False)),
            'sleep_confidence': float(s.get('sleep_confidence', 0.0)),
            'posture': str(s.get('posture_label') or s.get('posture', '')),
            'keypoints': kp,
        })
    return out
