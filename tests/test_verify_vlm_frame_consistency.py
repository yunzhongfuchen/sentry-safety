"""tools/verify_vlm_frame_consistency.py 的比对逻辑测试（含错位负对照）。"""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

_TOOL = Path(__file__).resolve().parent.parent / "tools" / "verify_vlm_frame_consistency.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("verify_vlm_frame_consistency", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_jpg(path, value):
    img = np.full((40, 60, 3), value, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    assert ok
    path.write_bytes(buf.tobytes())


@pytest.fixture()
def layout(tmp_path):
    frames_dir = tmp_path / "frames"
    echo_dir = tmp_path / "echo"
    frames_dir.mkdir()
    echo_dir.mkdir()
    record = "cam1_fire_123"
    evidence = []
    for i in range(6):
        path = frames_dir / ("%s_frame_%03d.jpg" % (record, i))
        _write_jpg(path, i * 40)
        evidence.append(path)
    return echo_dir, frames_dir, evidence


def _write_echo_log(echo_dir, paths):
    with open(echo_dir / "echo_log.jsonl", "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ts": 1.0, "saved": [str(p) for p in paths], "model": "echo"}) + "\n")


def test_tail_batch_passes_and_controls_differ(layout):
    module = _load_tool()
    echo_dir, frames_dir, evidence = layout
    _write_echo_log(echo_dir, evidence[-5:])

    rc = module.verify(str(echo_dir), str(frames_dir), "cam1", "fire", tail=1, mae_tol=6.0)

    assert rc == 0


def test_head_batch_fails_alignment(layout):
    """VLM 若错拿了序列头部（而非尾部），比对必须判 FAIL。"""
    module = _load_tool()
    echo_dir, frames_dir, evidence = layout
    _write_echo_log(echo_dir, evidence[:5])

    rc = module.verify(str(echo_dir), str(frames_dir), "cam1", "fire", tail=1, mae_tol=6.0)

    assert rc == 1


def test_no_echo_frames_fails(layout):
    module = _load_tool()
    echo_dir, frames_dir, _ = layout

    assert module.verify(str(echo_dir), str(frames_dir), "cam1", "fire") == 1
