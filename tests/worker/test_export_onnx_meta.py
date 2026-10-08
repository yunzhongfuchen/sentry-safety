"""onnx 导出产物元数据校验（Plan 3 Task 1）。

产物是本地生成物（`.gitignore` 忽略 *.onnx），因此产物不存在时整文件 skip；
存在时才断言「输入/输出名与 shape 与 worker 预处理/后处理约定一致」。
"""
import json
import os
import pathlib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
ONNX = REPO / "weights" / "yolo11s_v5_std.onnx"
META = REPO / "weights" / "yolo11s_v5_std.onnx.meta.json"

pytestmark = pytest.mark.skipif(
    not ONNX.is_file(), reason="onnx 产物未生成（在 Windows 跑 scripts/export_onnx.py）"
)


def _meta():
    from scripts.export_onnx import read_meta

    return read_meta(str(ONNX))


def test_input_is_static_640_batch1():
    meta = _meta()
    assert meta["input_names"] == ["images"]
    assert meta["inputs"][0]["shape"] == [1, 3, 640, 640]


def test_output_is_raw_yolo_head():
    meta = _meta()
    assert meta["output_names"] == ["output0"]
    shape = meta["outputs"][0]["shape"]
    assert shape[0] == 1 and shape[2] == 8400
    assert shape[1] == 8, "4 框坐标 + 4 类（helmet/no_helmet/fire/smoke）"


def test_meta_json_matches_artifact():
    assert META.is_file()
    data = json.loads(META.read_text(encoding="utf-8"))
    assert data["input_names"] == ["images"]
    assert data["num_classes"] == 4
    assert data["class_names"]["2"] == "fire"
    assert data["class_names"]["3"] == "smoke"
    assert data["size_bytes"] == os.path.getsize(ONNX)
    assert set(data["versions"]) == {"ultralytics", "torch", "onnx"}
