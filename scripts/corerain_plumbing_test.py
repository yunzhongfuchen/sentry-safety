"""鲲云 N460H 链路连通性测试（不依赖 RBO 模型）。

验证四件事：
  1. libsentr_rb.so 能被 ctypes 加载；
  2. graph JSON 能被 RBStreamer 加载并启动；
  3. memoryinput 推帧 → preprocess 归一化/转置/扩维 → memoryoutput 取回；
  4. 数据内容与预期一致（pixel/255，形状 1x3xHxW）。

在服务器上运行：
    python3 scripts/corerain_plumbing_test.py --lib backend/corerain/rb_shim/libsentr_rb.so
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.corerain.graph_builder import build_graph, dump_graph  # noqa: E402
from backend.corerain.rb_client import RbPipeline  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", default=None, help="libsentr_rb.so 路径")
    ap.add_argument("--workdir", default="/root/corerain_work/build")
    ap.add_argument("--height", type=int, default=64)
    ap.add_argument("--width", type=int, default=64)
    args = ap.parse_args()

    os.makedirs(args.workdir, exist_ok=True)
    graph_path = os.path.join(args.workdir, "graph_plumbing.json")
    dump_graph(build_graph(model_path=None), graph_path)
    print(f"[1] 图配置已生成: {graph_path}")

    with RbPipeline(graph_path, lib_path=args.lib) as pipe:
        print(f"[2] 图加载并启动成功, 桥接库版本: {pipe.version}")

        frame = np.random.randint(0, 256, (args.height, args.width, 3), dtype=np.uint8)
        tensors = pipe.infer(frame)
        print(f"[3] 推理完成, 输出张量 {len(tensors)} 个")

        if not tensors:
            print("FAIL: 没有取到输出张量")
            return 1

        t = tensors[0]
        expected_shape = (1, 3, args.height, args.width)
        print(f"    形状 {t.shape} (期望 {expected_shape}), dtype={t.data.dtype}")
        if tuple(t.shape) != expected_shape:
            print("FAIL: 形状不符合预期")
            return 1

        # 验证数值：RGB 顺序 + 归一化到 0..1
        got = np.transpose(t.data[0], (1, 2, 0))  # CHW -> HWC
        want = frame.astype(np.float32) / 255.0
        diff = float(np.abs(got - want).max())
        print(f"[4] 数值最大误差 {diff:.6f}")
        if diff > 1e-4:
            print("FAIL: 数据内容不符（可能是通道顺序或归一化参数问题）")
            return 1

    print("PASS: 链路连通")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
