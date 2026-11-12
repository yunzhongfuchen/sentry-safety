"""新增模型的 onnx 导出产物校验（best / yolov8s-pose）。

与 test_export_onnx_meta.py 同风格：产物是本地生成物（.gitignore 忽略 *.onnx），
不存在时整文件 skip；存在时断言输入/输出 contract 与 worker 预处理/后处理约定一致。
"""
import json
import os
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
BEST = REPO / "weights" / "best.onnx"
POSE = REPO / "weights" / "yolov8s-pose.onnx"


def _meta(path):
    from scripts.export_onnx import read_meta

    return read_meta(str(path))


@pytest.mark.skipif(not BEST.is_file(), reason="best.onnx 未生成")
def test_best_onnx_contract():
    meta = _meta(BEST)
    assert meta["input_names"] == ["images"]
    assert meta["inputs"][0]["shape"] == [1, 3, 640, 640]
    assert meta["output_names"] == ["output0"]
    shape = meta["outputs"][0]["shape"]
    assert shape[0] == 1 and shape[2] == 8400
    assert shape[1] == 9, "4 框坐标 + 5 类（face_mask/face/fire/smoke/cigarette）"

    sidecar = json.loads((BEST.parent / "best.onnx.meta.json").read_text(encoding="utf-8"))
    assert sidecar["num_classes"] == 5
    # 与 algorithms.json 的 fire=class2 / smoke=class3 必须一致
    assert sidecar["class_names"]["2"] == "fire"
    assert sidecar["class_names"]["3"] == "smoke"
    assert sidecar["size_bytes"] == os.path.getsize(BEST)


@pytest.mark.skipif(not POSE.is_file(), reason="yolov8s-pose.onnx 未生成")
def test_pose_onnx_contract():
    meta = _meta(POSE)
    assert meta["input_names"] == ["images"]
    assert meta["inputs"][0]["shape"] == [1, 3, 640, 640]
    assert meta["output_names"] == ["output0"]
    shape = meta["outputs"][0]["shape"]
    # 4 框 + 1 类置信 + 17 关键点 * 3
    assert shape == [1, 56, 8400]

    sidecar = json.loads((POSE.parent / "yolov8s-pose.onnx.meta.json").read_text(encoding="utf-8"))
    assert sidecar["num_classes"] == 1
    assert sidecar["class_names"]["0"] == "person"
