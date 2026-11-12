"""ctypes 绑定 libsentr_rb.so —— 鲲云 N460H 推理桥接的 Python 侧。

用法：
    pipe = RbPipeline("/path/to/graph.json")
    tensors = pipe.infer(frame_rgb_uint8_hwc)
    pipe.close()

frame 必须是 C 连续内存的 uint8 数组，形状 (H, W, 3)，RGB 顺序。
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

MAX_TENSOR = 8
MAX_DIM = 8

# pepper::DataType 枚举 → numpy dtype
_DTYPE_MAP = {
    1: np.bool_,
    2: np.int8,
    3: np.int16,
    4: np.int32,
    5: np.int64,
    6: np.uint8,
    7: np.uint16,
    8: np.uint32,
    9: np.uint64,
    10: np.float16,
    11: np.float32,
    12: np.float64,
}

DEFAULT_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rb_shim", "libsentr_rb.so")


class _CTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("dtype", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("shape", ctypes.c_longlong * MAX_DIM),
        ("nbytes", ctypes.c_size_t),
    ]


@dataclass
class Tensor:
    """从卡上取回的张量，data 为 numpy 视图（不拷贝，随下一次 infer 失效）。"""

    data: np.ndarray
    dtype: int

    @property
    def shape(self):
        return self.data.shape


class RbError(RuntimeError):
    pass


def _load_lib(lib_path: Optional[str] = None) -> ctypes.CDLL:
    path = lib_path or DEFAULT_LIB
    if not os.path.exists(path):
        raise RbError(f"找不到桥接库: {path}（先在服务器上 make 编译）")
    lib = ctypes.CDLL(path)
    lib.sentr_rb_open.restype = ctypes.c_void_p
    lib.sentr_rb_open.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
    lib.sentr_rb_infer.restype = ctypes.c_int
    lib.sentr_rb_infer.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_CTensor),
        ctypes.c_int,
    ]
    lib.sentr_rb_close.restype = None
    lib.sentr_rb_close.argtypes = [ctypes.c_void_p]
    lib.sentr_rb_last_error.restype = ctypes.c_char_p
    lib.sentr_rb_last_error.argtypes = [ctypes.c_void_p]
    lib.sentr_rb_version.restype = ctypes.c_char_p
    lib.sentr_rb_version.argtypes = []
    return lib


class RbPipeline:
    def __init__(self, graph_json: str, lib_path: Optional[str] = None):
        if not os.path.exists(graph_json):
            raise RbError(f"找不到图配置: {graph_json}")
        self._lib = _load_lib(lib_path)
        err = ctypes.c_int(0)
        self._ctx = self._lib.sentr_rb_open(graph_json.encode("utf-8"), ctypes.byref(err))
        if not self._ctx:
            raise RbError(f"加载图失败: err={err.value}")
        self._buf = (_CTensor * MAX_TENSOR)()

    @property
    def version(self) -> str:
        return self._lib.sentr_rb_version().decode()

    def infer(self, frame: np.ndarray) -> List[Tensor]:
        if frame.dtype != np.uint8:
            raise RbError(f"输入必须是 uint8，收到 {frame.dtype}")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise RbError(f"输入必须是 (H,W,3)，收到 {frame.shape}")
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)

        h, w, c = frame.shape
        n = self._lib.sentr_rb_infer(
            self._ctx,
            frame.ctypes.data_as(ctypes.c_void_p),
            h,
            w,
            c,
            self._buf,
            MAX_TENSOR,
        )
        if n < 0:
            msg = self._lib.sentr_rb_last_error(self._ctx).decode()
            raise RbError(f"推理失败: {msg} (code={-n})")

        out: List[Tensor] = []
        for i in range(n):
            t = self._buf[i]
            shape = tuple(int(t.shape[d]) for d in range(t.ndim))
            np_dtype = _DTYPE_MAP.get(t.dtype)
            if np_dtype is None:
                raise RbError(f"未知张量类型: {t.dtype}")
            arr = np.ctypeslib.as_array(
                ctypes.cast(t.data, ctypes.POINTER(ctypes.c_char * t.nbytes)),
            )
            out.append(Tensor(data=arr.view(np_dtype).reshape(shape), dtype=t.dtype))
        return out

    def close(self):
        if getattr(self, "_ctx", None):
            self._lib.sentr_rb_close(self._ctx)
            self._ctx = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
