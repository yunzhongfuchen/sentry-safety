"""节点侧自检：worker/bmrt_runner.py 能否真正在 BM1684X 上推理。

用法（节点）：python3 scripts/node_bmrt_selftest.py /path/to/x.bmodel [net_name]
Windows 上运行会打印「不可用」并退出码 0（便于 CI 里跳过）。
"""
import os
import sys
import time

# 让 `worker` 包可导入：本脚本位于 <root>/scripts/ 下
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import numpy as np
except ImportError:  # pragma: no cover
    print("numpy 缺失")
    raise

from worker.bmrt_runner import BmrtRunner, BmrtUnavailable, available


def main(argv):
    if not available():
        print("[selftest] libbmrt 不可用（非节点环境），跳过")
        return 0
    if len(argv) < 2:
        print("用法: node_bmrt_selftest.py <bmodel> [net_name]")
        return 2
    path = argv[1]
    net = argv[2] if len(argv) > 2 else None
    runner = BmrtRunner(path, net_name=net)
    print("[selftest] net=%s in=%s(%s) out=%s(%s)" % (
        runner.net_name, runner.input_shapes, [runner.dtype_name(d) for d in runner.input_dtypes],
        runner.output_shapes, [runner.dtype_name(d) for d in runner.output_dtypes]))
    inputs = []
    for shape, dtype in zip(runner.input_shapes, runner.input_dtypes):
        if dtype == 0:
            inputs.append(np.ones(shape, dtype=np.float32))
        elif dtype == 3:
            inputs.append(np.zeros(shape, dtype=np.uint8))
        else:
            inputs.append(np.zeros(shape, dtype=np.float32))
    t0 = time.perf_counter()
    outputs = runner.infer(inputs)
    dt = (time.perf_counter() - t0) * 1000
    print("[selftest] 推理耗时 %.1f ms" % dt)
    for i, out in enumerate(outputs):
        flat = out.reshape(-1)
        print("[selftest] out%d shape=%s dtype=%s head=%s" % (
            i, list(out.shape), out.dtype, np.array2string(flat[:8], precision=4)))
    runner.close()
    print("[selftest] OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
