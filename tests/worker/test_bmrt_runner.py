"""bmrt_runner 的离线（Windows）单测：布局自检、形状/类型映射、不可用路径。

节点侧真正跑推理由 scripts/node_bmrt_selftest.py 验证（节点无 pytest）。
"""
import ctypes

import numpy as np
import pytest

from worker import bmrt_runner as br


def test_struct_layout_matches_node_measured_sizes():
    """布局必须与节点 gcc 实测一致（否则静默读错内存）"""
    assert ctypes.sizeof(br.BmDeviceMem) == 24
    assert ctypes.sizeof(br.BmShape) == 36
    assert ctypes.sizeof(br.BmTensor) == 72
    br._check_layout()  # 不应抛异常
    assert br.BmShape.dims.size // ctypes.sizeof(ctypes.c_int) == 8


def test_shape_helpers():
    s = br.BmShape.from_dims([1, 3, 640, 640])
    assert s.num_dims == 4
    assert s.to_list() == [1, 3, 640, 640]
    assert br.BmShape.from_dims([2, 2]).to_list() == [2, 2]  # to_list 只返回 num_dims 个维度
    with pytest.raises(ValueError):
        br.BmShape.from_dims([1] * 9)


def test_dtype_name_and_np_dtype_tables():
    assert br.BmrtRunner.dtype_name(br.BM_FLOAT32) == "float32"
    assert br.BmrtRunner.dtype_name(br.BM_INT8) == "int8"
    assert br.BmrtRunner.dtype_name(br.BM_UINT8) == "uint8"
    assert br.BmrtRunner.dtype_name(999).startswith("unknown")
    assert br._NP_DTYPE[br.BM_FLOAT32] is np.float32
    assert br._NP_DTYPE[br.BM_UINT8] is np.uint8


def test_unavailable_on_non_node():
    """Windows 上：available() False，构造 runner 抛 BmrtUnavailable（而不是 OSError/ImportError）"""
    if br.available():
        pytest.skip("当前环境有 libbmrt（节点），跳过不可用路径")
    with pytest.raises(br.BmrtUnavailable):
        br.BmrtRunner("whatever.bmodel")
