"""生成 RBStreamer 的图配置 JSON。

图结构（推理模式）：
    memoryinput("input") -> preprocess("pre") -> inference("infer") -> memoryoutput("output")

前处理顺序有约束：`Transpose` 之后只能接 `ExpandDims`，`ExpandDims` 之后不能再有任何前处理，
所以顺序固定为 UINT2F32 -> MeanStd -> Transpose -> ExpandDims。

参考：/opt/rb/rbstreamer-host-1.0.0/doc/运行时RBStreamer配置文件指导手册.md
"""
from __future__ import annotations

import json
from typing import Optional, Sequence

INPUT_NODE = "input"
PRE_NODE = "pre"
INFER_NODE = "infer"
OUTPUT_NODE = "output"


def build_graph(
    *,
    model_path: Optional[str] = None,
    dev_id: int = 0,
    mean: Sequence[float] = (0.0, 0.0, 0.0),
    std: Sequence[float] = (1.0, 1.0, 1.0),
    scale: float = 255.0,
    normalize: bool = True,
    to_nchw: bool = True,
) -> dict:
    """构造图配置。

    model_path 为空时生成"无推理"的连通性测试图：
        input -> pre -> output
    用于在没有 RBO 模型时验证桥接层与图配置是否正确。
    """
    input_node = {
        "name": INPUT_NODE,
        "type": "memoryinput",
        "input_number": 0,
        "output_number": 1,
        "next_nodes": [{PRE_NODE: {"0": ["0"]}}],
        "attr": {},
    }

    func_list: list = []
    if normalize:
        func_list.append({"UINT2F32": {}})
        func_list.append(
            {
                "MeanStd": {
                    "mean": list(mean),
                    "std": list(std),
                    "scale": scale,
                }
            }
        )
    if to_nchw:
        func_list.append({"Transpose": {"trans_index": [2, 0, 1]}})
        func_list.append({"ExpandDims": {"axis": 0}})

    pre_node = {
        "name": PRE_NODE,
        "type": "preprocess",
        "input_number": 1,
        "output_number": 1,
        "next_nodes": [],
        "attr": {"dev_id": dev_id, "func_list": func_list},
    }

    nodes = [input_node, pre_node]

    if model_path:
        pre_node["next_nodes"] = [{INFER_NODE: {"0": ["0"]}}]
        nodes.append(
            {
                "name": INFER_NODE,
                "type": "inference",
                "input_number": 1,
                "output_number": 1,
                "next_nodes": [{OUTPUT_NODE: {"0": ["0"]}}],
                "attr": {"dev_id": dev_id, "model": model_path},
            }
        )
    else:
        pre_node["next_nodes"] = [{OUTPUT_NODE: {"0": ["0"]}}]

    nodes.append(
        {
            "name": OUTPUT_NODE,
            "type": "memoryoutput",
            "input_number": 1,
            "output_number": 0,
            "next_nodes": [],
            "attr": {},
        }
    )

    return {"name": "sentry_corerain", "nodes": nodes}


def dump_graph(graph: dict, path: str) -> str:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(graph, f, ensure_ascii=False, indent=2)
    return path


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="RBO 模型路径；不给则生成连通性测试图")
    ap.add_argument("--out", default="/root/corerain_work/build/graph.json")
    args = ap.parse_args()
    dump_graph(build_graph(model_path=args.model), args.out)
    print("written:", args.out)
