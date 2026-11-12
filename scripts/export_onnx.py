"""pt → onnx 导出（Windows 侧执行，Plan 3 Task 1）。

tpu-mlir 只吃 onnx，节点也只会加载 bmodel，因此中间产物 onnx 在这里生成。
导出后立刻用 onnx.checker 校验，并把「输入/输出名、shape、opset、依赖版本、
类别名」写成同名 `<out>.meta.json`，供主机侧转换与精度门比对。

用法（Windows，仓库根）：
    python scripts/export_onnx.py
    python scripts/export_onnx.py --weights weights/xxx.pt --out weights/xxx.onnx
产物（`.gitignore` 已忽略 *.onnx / *.pt，不会入库）：
    weights/yolo11s_v5_std.onnx
    weights/yolo11s_v5_std.onnx.meta.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

DEFAULT_WEIGHTS = os.path.join("weights", "yolo11s_v5_std.pt")


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_meta(onnx_path: str) -> dict:
    """读取 onnx 产物元数据（不依赖 torch/ultralytics）。"""
    import onnx

    model = onnx.load(onnx_path)
    onnx.checker.check_model(model)

    def _shape(vi):
        dims = []
        for d in vi.type.tensor_type.shape.dim:
            dims.append(d.dim_value if d.HasField("dim_value") else (d.dim_param or "?"))
        return dims

    inputs = [
        {"name": vi.name, "shape": _shape(vi), "dtype": vi.type.tensor_type.elem_type}
        for vi in model.graph.input
    ]
    outputs = [
        {"name": vi.name, "shape": _shape(vi), "dtype": vi.type.tensor_type.elem_type}
        for vi in model.graph.output
    ]
    opset = sorted({op.version for op in model.opset_import})
    return {
        "file": os.path.basename(onnx_path),
        "size_bytes": os.path.getsize(onnx_path),
        "inputs": inputs,
        "outputs": outputs,
        "opset": opset,
        "ir_version": model.ir_version,
        "producer": f"{model.producer_name} {model.producer_version}".strip(),
        "input_names": [i["name"] for i in inputs],
        "output_names": [o["name"] for o in outputs],
    }


def export(weights: str, out: str, imgsz: int, opset: int, dynamic: bool, simplify: bool) -> str:
    from ultralytics import YOLO

    model = YOLO(weights)
    names = getattr(model, "names", None) or {}
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=opset,
        simplify=simplify,
        dynamic=dynamic,
        half=False,
    )
    exported = str(exported)
    if os.path.abspath(exported) != os.path.abspath(out):
        # ultralytics 把 onnx 写在权重同目录；权重跨盘（如桌面 C:）时 os.replace 会失败
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        shutil.move(exported, out)
    return json.dumps({str(k): str(v) for k, v in dict(names).items()}, ensure_ascii=False)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="导出 YOLO pt → onnx（Windows 侧）")
    parser.add_argument("--repo", default=_repo_root())
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--out", default=None, help="默认 weights/<同名>.onnx")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--opset", type=int, default=12)
    parser.add_argument("--dynamic", action="store_true", help="默认静态 batch=1")
    parser.add_argument("--no-simplify", dest="simplify", action="store_false")
    parser.set_defaults(simplify=True)
    args = parser.parse_args(argv)

    weights = args.weights if os.path.isabs(args.weights) else os.path.join(args.repo, args.weights)
    if not os.path.isfile(weights):
        print(f"[export] 找不到权重: {weights}", file=sys.stderr)
        return 2
    out = args.out
    if out is None:
        out = os.path.splitext(weights)[0] + ".onnx"
    elif not os.path.isabs(out):
        out = os.path.join(args.repo, out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)

    print(f"[export] {weights} → {out} (imgsz={args.imgsz} opset={args.opset} "
          f"dynamic={args.dynamic} simplify={args.simplify})")
    names_json = export(weights, out, args.imgsz, args.opset, args.dynamic, args.simplify)

    import onnx
    import torch
    import ultralytics

    meta = read_meta(out)
    meta.update({
        "source_weights": os.path.basename(weights),
        "imgsz": args.imgsz,
        "dynamic": bool(args.dynamic),
        "simplify": bool(args.simplify),
        "class_names": json.loads(names_json),
        "num_classes": len(json.loads(names_json)),
        "versions": {
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "onnx": onnx.__version__,
        },
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    meta_path = out + ".meta.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)

    print(f"[export] 输入 {meta['input_names']} {meta['inputs'][0]['shape']}")
    print(f"[export] 输出 {meta['output_names']} {meta['outputs'][0]['shape']}")
    print(f"[export] 类别数 {meta['num_classes']}  opset {meta['opset']}")
    print(f"[export] 元数据 → {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
