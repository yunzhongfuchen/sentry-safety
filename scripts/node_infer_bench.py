"""单节点推理上限压测（在 BM1684X 节点上运行）。

有意绕开 HTTP 层：worker 的 /detect 有 max_inflight 准入（默认 8），用 HTTP 压测量到的
是准入上限而不是推理上限。本脚本直接驱动真实推理路径分层测：

  1) infer_only   —— 只有 TPU 段，单 runner 串行 → 单个设备句柄的 TPU 上限
  2) full_request —— 完整每请求成本（preprocess → infer → decode_yolo → JPEG 编码）
                     按 --concurrency / --runners 组合，找单节点服务上限

用法（节点）：
  PYTHONPATH=/opt/sentry-worker:/opt/sophon/sophon-opencv_0.12.0/opencv-python \
    python3 scripts/node_infer_bench.py \
      --bmodel /opt/sentry-worker/models/yolo11s_v5_std_f16.bmodel \
      --source http://172.16.140.200:8090/stream.mjpg \
      --iters 400 --concurrency 8 --runners 1 --label "C=8 K=1"

Windows/非节点上会打印「libbmrt 不可用」并返回 0。
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:  # 节点上用 sophon-opencv；Windows 上若无 cv2 也应安全退出而不是抛栈
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

from worker.bmrt_runner import BmrtRunner, available  # noqa: E402
from worker.postprocess import decode_yolo  # noqa: E402
from worker.preprocess import preprocess  # noqa: E402


def grab_frame(source):
    """优先从真实流抓一帧（与生产同源），失败则给 1280x720 合成帧。"""
    if source:
        cap = cv2.VideoCapture(source)
        try:
            ok, frame = cap.read()
        finally:
            cap.release()
        if ok and frame is not None and frame.size:
            return frame
    return np.random.randint(0, 256, (720, 1280, 3), dtype=np.uint8)


def _pct(values, q):
    return float(np.percentile(values, q)) if values else float("nan")


def one_request(runner, frame, args, stats):
    t0 = time.perf_counter()
    inp = preprocess(frame, runner.input_shapes[0], runner.input_dtypes[0],
                     scale=runner.input_scales[0], zero_point=runner.input_zero_points[0],
                     pixel_scale=args.pixel_scale)
    t1 = time.perf_counter()
    outs = runner.infer([inp])
    t2 = time.perf_counter()
    decode_yolo(outs, frame.shape[:2], conf_floor=args.conf,
                input_size=int(runner.input_shapes[0][-1]))
    t3 = time.perf_counter()
    if not args.no_encode:
        cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality])
    t4 = time.perf_counter()
    if stats is not None:
        with stats["lock"]:
            stats["pre"].append((t1 - t0) * 1e3)
            stats["infer"].append((t2 - t1) * 1e3)
            stats["post"].append((t3 - t2) * 1e3)
            stats["jpeg"].append((t4 - t3) * 1e3)


def run_full(runners, frame, args):
    """C 线程 × K 个 runner，跑完整每请求路径。"""
    stats = {"lock": threading.Lock(), "pre": [], "infer": [], "post": [], "jpeg": []}
    errors = []
    per = max(1, args.iters // args.concurrency)

    def body(k):
        runner = runners[k % len(runners)]
        for _ in range(per):
            try:
                one_request(runner, frame, args, stats)
            except Exception as exc:  # pragma: no cover - 仅用于记录
                errors.append(repr(exc))

    t0 = time.perf_counter()
    threads = [threading.Thread(target=body, args=(k,)) for k in range(args.concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    done = per * args.concurrency
    print("[bench] %-12s req/s=%-7.1f wall=%.2fs n=%d | p50ms pre=%.1f infer=%.1f post=%.1f jpeg=%.1f | errors=%d"
          % (args.label, done / wall, wall, done,
             _pct(stats["pre"], 50), _pct(stats["infer"], 50),
             _pct(stats["post"], 50), _pct(stats["jpeg"], 50), len(errors)))
    return done / wall


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--bmodel", required=True)
    ap.add_argument("--source", help="抓帧用的流地址；不给则用 1280x720 合成帧")
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--runners", type=int, default=1)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--pixel-scale", type=float, default=1.0 / 255.0)
    ap.add_argument("--jpeg-quality", type=int, default=85)
    ap.add_argument("--no-encode", action="store_true")
    ap.add_argument("--cv2-threads", type=int, default=None,
                    help="cv2.setNumThreads(N)；不设则用 cv2 默认")
    ap.add_argument("--skip-infer-only", action="store_true")
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    if not args.label:
        args.label = "C=%d K=%d" % (args.concurrency, args.runners)

    if not available():
        print("[bench] libbmrt 不可用（非节点环境），跳过")
        return 0
    if cv2 is None:
        print("[bench] 缺少 cv2（节点请设置 PYTHONPATH 指向 sophon-opencv），跳过")
        return 0

    if args.cv2_threads is not None:
        was = cv2.getNumThreads()
        cv2.setNumThreads(int(args.cv2_threads))
        print("[bench] cv2.setNumThreads(%d)（原为 %d）" % (args.cv2_threads, was))

    frame = grab_frame(args.source)
    runners = [BmrtRunner(args.bmodel) for _ in range(max(1, args.runners))]
    r0 = runners[0]
    print("[bench] frame=%s net=%s runners=%d concurrency=%d iters=%d"
          % (frame.shape, r0.net_name, len(runners), args.concurrency, args.iters))

    if not args.skip_infer_only:
        inp = preprocess(frame, r0.input_shapes[0], r0.input_dtypes[0],
                         scale=r0.input_scales[0], zero_point=r0.input_zero_points[0],
                         pixel_scale=args.pixel_scale)
        n = max(20, args.iters // 2)
        t0 = time.perf_counter()
        for _ in range(n):
            r0.infer([inp])
        dt = time.perf_counter() - t0
        print("[bench] %-12s infer_only=%.1f/s (%.2f ms/infer, n=%d)"
              % (args.label, n / dt, dt / n * 1e3, n))

    run_full(runners, frame, args)

    for r in runners:
        r.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
