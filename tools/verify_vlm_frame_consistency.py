"""校验「VLM 复核帧 == 检测证据帧」。

读取回显服务落盘的 vlm_XXXX.jpg 与主机保存的 {record}_frame_XXX.jpg，
对最近 tail 个 VLM 请求逐帧比对灰度像素（MAE），并给出错位负对照。

用法（主机侧，需 cv2/numpy）：
    ~/opt/sentry-venv/bin/python tools/verify_vlm_frame_consistency.py \
        --echo-dir /home/se8/vlm_echo --frames-dir /home/se8/sentry/data/frames \
        --camera e2e-fire --dtype fire
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

# 与 backend/safety_detection/detector_core.MAX_VLM_REVIEW_FRAMES 保持一致
MAX_VLM_REVIEW_FRAMES = 5


def _load_gray(path):
    return cv2.imread(path, cv2.IMREAD_GRAYSCALE)


def _mae(a, b):
    if a is None or b is None:
        return 255.0
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]))
    return float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))


def _read_echo_batches(echo_dir):
    """按 echo_log.jsonl 还原每个 VLM 请求的帧列表；无日志时退化为目录扫描。"""
    log_path = os.path.join(echo_dir, "echo_log.jsonl")
    batches = []
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                except ValueError:
                    continue
                saved = [p for p in entry.get("saved", []) if os.path.exists(p)]
                if saved:
                    batches.append(saved)
    if not batches:
        files = sorted(glob.glob(os.path.join(echo_dir, "vlm_*.jpg")))
        if files:
            batches.append(files)
    return batches


def _record_frames(frames_dir, camera, dtype):
    """取最近写入的一条告警记录及其按序证据帧。"""
    pattern = os.path.join(frames_dir, "%s_%s_*_frame_*.jpg" % (camera, dtype))
    by_record = {}
    for path in glob.glob(pattern):
        record_id = os.path.basename(path).rsplit("_frame_", 1)[0]
        by_record.setdefault(record_id, []).append(path)
    if not by_record:
        return None, []
    record_id = max(by_record, key=lambda rid: os.path.getmtime(by_record[rid][0]))
    return record_id, sorted(by_record[record_id])


def verify(echo_dir, frames_dir, camera, dtype, tail=3, mae_tol=6.0):
    batches = _read_echo_batches(echo_dir)
    if not batches:
        print("FAIL: 回显目录没有任何 VLM 帧: %s" % echo_dir)
        return 1
    report = []
    ok = True
    for batch in batches[-tail:]:
        record_id, evidence = _record_frames(frames_dir, camera, dtype)
        if not evidence:
            report.append({"record": None, "pass": False, "error": "no evidence frames"})
            ok = False
            continue
        expected_k = min(MAX_VLM_REVIEW_FRAMES, len(evidence))
        batch_ok = len(batch) == expected_k
        checks = []
        for i, path in enumerate(batch):
            idx = len(evidence) - expected_k + i
            if idx < 0 or idx >= len(evidence):
                checks.append({"i": i, "mae": None, "pass": False})
                batch_ok = False
                continue
            mae = _mae(_load_gray(path), _load_gray(evidence[idx]))
            hit = mae <= mae_tol
            checks.append({"i": i, "evidence": os.path.basename(evidence[idx]),
                           "mae": round(mae, 3), "pass": hit})
            batch_ok = batch_ok and hit
        # 负对照：仅当 VLM 只取尾部子集时，首帧应与证据序列首帧明显不同
        control = None
        if expected_k < len(evidence):
            control = round(_mae(_load_gray(batch[0]), _load_gray(evidence[0])), 3)
        report.append({"record": record_id, "n_vlm": len(batch),
                       "n_evidence": len(evidence), "expected_k": expected_k,
                       "checks": checks, "control_mae": control, "pass": batch_ok})
        ok = ok and batch_ok
    print(json.dumps(report, ensure_ascii=False, indent=1))
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--echo-dir", required=True)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--dtype", default="fire")
    parser.add_argument("--tail", type=int, default=3)
    parser.add_argument("--mae-tol", type=float, default=6.0)
    args = parser.parse_args(argv)
    return verify(args.echo_dir, args.frames_dir, args.camera, args.dtype,
                  tail=args.tail, mae_tol=args.mae_tol)


if __name__ == "__main__":
    raise SystemExit(main())
