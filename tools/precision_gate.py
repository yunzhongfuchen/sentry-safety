"""精度门（Plan 3 Task 3）：证明 BM1684X bmodel 与参考模型输出等价。

为什么参考用 **ONNX** 而不是 `.pt`：worker 的预处理是 `cv2.resize` 拉伸 + `/255`
（与主机 `SafetyDetector._preprocess` 一致，spec D5），而 ultralytics 跑 `.pt` 用 letterbox；
两者在 16:9 画面上坐标体系不同，当参考会引入与「转换/量化」无关的偏差。因此精度门用
**同一套预处理** 的 onnxruntime 作参考，专门度量 onnx→bmodel 的转换/量化损失。

用法：
    python tools/precision_gate.py frames --source a.mp4 b.mp4 --out gate_frames --count 40
    python tools/precision_gate.py reference --frames gate_frames --onnx yolo11s_v5_std.onnx \
        --conf 0.3 --out ref.json
    # 节点侧出候选框：scripts/node_bmodel_probe.py <bmodel> <图片...> --json-out cand.json --conf 0.3
    python tools/precision_gate.py compare ref.json cand.json --report gate.md

判定：参考框召回 ≥ 95%、候选框精确率 ≥ 95%（IoU≥0.5，同类别）、匹配对平均 score 偏差 ≤ 0.05、
正样本帧零漏检。阈值可用参数调整。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def iou_xyxy(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def match_frame(ref_boxes, cand_boxes, iou_thr: float = 0.5):
    """按类别贪心匹配（每个候选框最多用一次）。返回 (pairs, misses, extras)。"""
    used = [False] * len(cand_boxes)
    pairs, misses = [], []
    for rb in ref_boxes:
        best_i, best_iou = -1, 0.0
        for i, cb in enumerate(cand_boxes):
            if used[i] or int(cb["class_id"]) != int(rb["class_id"]):
                continue
            v = iou_xyxy(rb["xyxy"], cb["xyxy"])
            if v > best_iou:
                best_i, best_iou = i, v
        if best_i >= 0 and best_iou >= iou_thr:
            used[best_i] = True
            pairs.append((rb, cand_boxes[best_i], best_iou))
        else:
            misses.append(rb)
    extras = [cb for i, cb in enumerate(cand_boxes) if not used[i]]
    return pairs, misses, extras


def compare(ref: dict, cand: dict, iou_thr: float = 0.5) -> dict:
    """ref/cand 都是 {"frames": [{"image", "boxes"}]}；按图片名对齐。"""
    ref_by_name = {os.path.basename(f["image"]): f for f in ref.get("frames", [])}
    cand_by_name = {os.path.basename(f["image"]): f for f in cand.get("frames", [])}
    common = [n for n in ref_by_name if n in cand_by_name]
    missing_on_cand = sorted(set(ref_by_name) - set(cand_by_name))

    frames, total_ref, total_cand, total_pairs = [], 0, 0, 0
    score_devs, per_class = [], {}
    for name in common:
        rf, cf = ref_by_name[name], cand_by_name[name]
        pairs, misses, extras = match_frame(rf.get("boxes", []), cf.get("boxes", []), iou_thr)
        if misses:
            frames.append({"image": name, "missed": misses, "extras": extras})
        total_ref += len(rf.get("boxes", []))
        total_cand += len(cf.get("boxes", []))
        total_pairs += len(pairs)
        for rb, cb, _ in pairs:
            score_devs.append(abs(float(rb["confidence"]) - float(cb["confidence"])))
            per_class[str(int(rb["class_id"]))] = per_class.get(str(int(rb["class_id"])), 0) + 1
        for m in misses:
            per_class.setdefault(str(int(m["class_id"])), 0)

    recall = total_pairs / total_ref if total_ref else 1.0
    precision = total_pairs / total_cand if total_cand else 1.0
    return {
        "frames_compared": len(common),
        "frames_missing_on_candidate": missing_on_cand,
        "ref_boxes": total_ref,
        "cand_boxes": total_cand,
        "matched": total_pairs,
        "recall": round(recall, 4),
        "precision": round(precision, 4),
        "mean_score_dev": round(sum(score_devs) / len(score_devs), 4) if score_devs else 0.0,
        "max_score_dev": round(max(score_devs), 4) if score_devs else 0.0,
        "frames_with_miss": len(frames),
        "miss_details": frames[:20],
        "matched_per_class": per_class,
    }


def evaluate_gate(report: dict, min_rate: float = 0.95, score_tol: float = 0.05,
                  allow_miss_frames: int = 0):
    """返回 (passed, [原因...])。"""
    reasons = []
    if report["frames_missing_on_candidate"]:
        reasons.append(f"候选侧缺 {len(report['frames_missing_on_candidate'])} 帧")
    if report["recall"] < min_rate:
        reasons.append(f"参考框召回 {report['recall']} < {min_rate}")
    if report["precision"] < min_rate:
        reasons.append(f"候选框精确率 {report['precision']} < {min_rate}")
    if report["mean_score_dev"] > score_tol:
        reasons.append(f"平均 score 偏差 {report['mean_score_dev']} > {score_tol}")
    if report["frames_with_miss"] > allow_miss_frames:
        reasons.append(f"{report['frames_with_miss']} 帧存在漏检（正样本要求零漏检）")
    return (not reasons), reasons


def cmd_frames(args) -> int:
    import cv2
    os.makedirs(args.out, exist_ok=True)
    per_video = max(1, args.count // max(1, len(args.source)))
    written = 0
    for path in args.source:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or per_video * 4
        step = max(1, total // per_video)
        idx, got = 0, 0
        while got < per_video:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                name = f"{os.path.splitext(os.path.basename(path))[0]}_{idx:05d}.jpg".replace(" ", "_")
                cv2.imwrite(os.path.join(args.out, name), frame)
                got += 1
                written += 1
            idx += 1
        cap.release()
        print(f"[frames] {path}: {got} 帧")
    print(f"[frames] 共 {written} 帧 → {args.out}")
    return 0


def cmd_reference(args) -> int:
    import cv2
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    size = int(sess.get_inputs()[0].shape[-1])

    files = sorted(f for f in os.listdir(args.frames)
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    frames = []
    for name in files:
        img = cv2.imread(os.path.join(args.frames, name))
        if img is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(img, (size, size)), cv2.COLOR_BGR2RGB)
        x = (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = sess.run(None, {input_name: x})[0]
        from worker.postprocess import decode_yolo
        boxes = decode_yolo([out], img.shape[:2], conf_floor=args.conf, input_size=size)
        frames.append({"image": name, "frame": list(img.shape[:2]), "boxes": boxes})
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"source": args.onnx, "conf_floor": args.conf, "frames": frames},
                  fh, ensure_ascii=False, indent=1)
    print(f"[reference] {len(frames)} 帧 → {args.out}")
    return 0


def cmd_compare(args) -> int:
    with open(args.ref, encoding="utf-8") as fh:
        ref = json.load(fh)
    with open(args.cand, encoding="utf-8") as fh:
        cand = json.load(fh)
    report = compare(ref, cand, args.iou)
    passed, reasons = evaluate_gate(report, args.min_rate, args.score_tol, args.allow_miss_frames)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    print("\n[gate]", "PASSED" if passed else "FAILED", "；".join(reasons) if reasons else "")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(f"# 精度门报告\n\n结论：**{'PASSED' if passed else 'FAILED'}**\n\n")
            if reasons:
                fh.write("未通过原因：\n" + "".join(f"- {r}\n" for r in reasons) + "\n")
            fh.write(f"参考：`{ref.get('source')}`（conf_floor={ref.get('conf_floor')}）\n\n")
            fh.write("```json\n" + text + "\n```\n")
        print(f"[gate] 报告 → {args.report}")
    return 0 if passed else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="bmodel 精度门")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("frames", help="从视频确定性抽帧")
    p1.add_argument("--source", nargs="+", required=True)
    p1.add_argument("--out", required=True)
    p1.add_argument("--count", type=int, default=40)
    p1.set_defaults(func=cmd_frames)

    p2 = sub.add_parser("reference", help="用 onnxruntime 出参考框")
    p2.add_argument("--frames", required=True)
    p2.add_argument("--onnx", required=True)
    p2.add_argument("--conf", type=float, default=0.3)
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_reference)

    p3 = sub.add_parser("compare", help="比较参考框与候选框并判定")
    p3.add_argument("ref")
    p3.add_argument("cand")
    p3.add_argument("--iou", type=float, default=0.5)
    p3.add_argument("--min-rate", type=float, default=0.95)
    p3.add_argument("--score-tol", type=float, default=0.05)
    p3.add_argument("--allow-miss-frames", type=int, default=0)
    p3.add_argument("--report")
    p3.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
