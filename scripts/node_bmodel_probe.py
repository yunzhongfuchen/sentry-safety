"""节点侧 bmodel 探针：直接喂图片跑 worker 的 preprocess→bmrt→postprocess，打印框。

用法（节点）：
    python3 scripts/node_bmodel_probe.py <bmodel> <img1.jpg> [...] [--conf 0.25] [--scale auto|1|0.00392157]

用途：Plan 3 精度门的第一步——先确认 bmodel 在真机上「喂法对、能出框」，
再与 .pt 的框做逐帧比对（tools/precision_gate.py）。
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from worker.bmrt_runner import BmrtRunner, available
from worker.postprocess import decode_yolo
from worker.preprocess import preprocess


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("bmodel")
    parser.add_argument("images", nargs="+")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--scale", default="auto", help="auto 用 bmrt 元信息；也可强制 1 / 0.00392157")
    parser.add_argument("--pixel-scale", type=float, default=1.0,
                        help="像素→模型输入域（YOLO /255 模型取 0.00392156862745098）")
    parser.add_argument("--dump-raw", default=None, help="把原始输出存成 .npy（诊断用）")
    parser.add_argument("--json-out", default=None,
                        help="把每张图的框写成精度门候选文件（tools/precision_gate.py compare）")
    args = parser.parse_args(argv)

    if not available():
        print("[probe] libbmrt 不可用（非节点环境）")
        return 0

    import cv2

    runner = BmrtRunner(args.bmodel)
    print(f"[probe] bmodel={args.bmodel} net={runner.net_name}")
    print(f"[probe] input shapes={runner.input_shapes} dtypes={runner.input_dtypes} "
          f"scales={runner.input_scales} zp={runner.input_zero_points}")
    print(f"[probe] output shapes={runner.output_shapes} dtypes={runner.output_dtypes} "
          f"scales={runner.output_scales}")

    collected = []
    for img_path in args.images:
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"[probe] 读不到 {img_path}")
            continue
        scale = runner.input_scales[0] if args.scale == "auto" else float(args.scale)
        inp = preprocess(frame, runner.input_shapes[0], runner.input_dtypes[0],
                         scale=scale, zero_point=runner.input_zero_points[0],
                         pixel_scale=args.pixel_scale)
        outs = runner.infer([inp])
        raw = np.asarray(outs[0], dtype=np.float32)
        nan = int(np.isnan(raw).sum())
        if args.dump_raw:
            np.save(args.dump_raw, raw)
        summary = {
            "image": os.path.basename(img_path),
            "frame": list(frame.shape[:2]),
            "in_scale": scale,
            "pixel_scale": args.pixel_scale,
            "raw_shape": list(raw.shape),
            "nan_count": nan,
            "raw_min": float(np.nanmin(raw)) if raw.size else None,
            "raw_max": float(np.nanmax(raw)) if raw.size else None,
        }
        if nan:
            finite = raw[~np.isnan(raw)]
            print(json.dumps({**summary, "finite_max": float(finite.max()) if finite.size else None,
                              "nan_frac": round(nan / raw.size, 4)}, ensure_ascii=False))
            continue
        flat = raw.reshape(raw.shape[0], -1) if raw.ndim == 3 else raw.reshape(-1, raw.shape[-1]).T
        cls = flat[4:, :].max(axis=1)
        boxes = decode_yolo(outs, frame.shape[:2], conf_floor=args.conf,
                            input_size=int(runner.input_shapes[0][-1]))
        collected.append({"image": os.path.basename(img_path), "frame": list(frame.shape[:2]),
                          "boxes": boxes})
        summary["max_score_per_class"] = [round(float(v), 4) for v in cls]
        summary["boxes"] = boxes
        print(json.dumps(summary, ensure_ascii=False))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"source": args.bmodel, "conf_floor": args.conf, "pixel_scale": args.pixel_scale,
                       "frames": collected}, fh, ensure_ascii=False, indent=1)
        print(f"[probe] 候选框 → {args.json_out}（{len(collected)} 帧）")


if __name__ == "__main__":
    raise SystemExit(main())
