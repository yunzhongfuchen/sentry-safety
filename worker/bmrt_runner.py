"""BM1684X 节点侧推理封装：ctypes 直连 libbmrt（不依赖 sophon-sail）

设计要点（见 docs/superpowers/notes/2026-10-08-bmrt-spike.md）：
- 节点无外网、sophon-sail 不可得，而 libsophon 0.5.1 已自带 libbmrt + 头文件；
- 结构体布局由节点 gcc 实测：bm_device_mem_t=24 / bm_tensor_t=72 / bm_shape_t=36 / bm_net_info_t=144；
  本模块在加载时用 ctypes.sizeof 自检，布局不符即报错（宁可失败也不要静默读错内存）；
- 推理走官方安全路径：bmrt_tensor() 申请输入/输出 device mem → bm_memcpy_s2d → bmrt_launch_tensor_ex
  → bm_memcpy_d2s。不用 bmrt_launch_data 的输出地址（实测其返回值不能直接构造 bm_device_mem_t）。
- **bmrt_tensor() 的 device mem 必须复用或 bm_free_device 归还**：它每次都新申请一段设备内存，
   若像早期实现那样每次 infer 重新申请、事后不释放，设备内存会随推理次数线性泄漏，最终
   `bmrt_tensor(in 0) 失败` / `bm_alloc_gmem failed`，整个 worker 无法推理（现场：node1 约 1.5h 后 100% 失败）。
   本模块按 (dtype, shape) 缓存并复用 tensor，close() 时统一 bm_free_device。
- **bmrt_launch_tensor_ex 是异步的**（头文件原文：CPU program will not be blocked，
  bm_thread_sync should be called to make sure inference finished）。实测不 sync 时
  d2s 会读到未写完的输出（同一帧同一输入重复跑会时对时错）→ 每次 launch 后必须 bm_thread_sync。

Windows 上 import 安全：只有真正构造 BmrtRunner 时才去找库。
"""
from __future__ import annotations

import ctypes
import logging
import threading
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# bm_data_type_e
BM_FLOAT32 = 0
BM_FLOAT16 = 1
BM_INT8 = 2
BM_UINT8 = 3
BM_INT16 = 4
BM_UINT16 = 5
BM_INT32 = 6
BM_UINT32 = 7
BM_BFLOAT16 = 8
BM_INT4 = 9
BM_UINT4 = 10

BM_MAX_DIMS_NUM = 8

_DTYPE_NAME = {
    BM_FLOAT32: "float32", BM_FLOAT16: "float16", BM_INT8: "int8", BM_UINT8: "uint8",
    BM_INT16: "int16", BM_UINT16: "uint16", BM_INT32: "int32", BM_UINT32: "uint32",
    BM_BFLOAT16: "bfloat16", BM_INT4: "int4", BM_UINT4: "uint4",
}

_NP_DTYPE = {
    BM_FLOAT32: np.float32, BM_FLOAT16: np.float16, BM_INT8: np.int8, BM_UINT8: np.uint8,
    BM_INT16: np.int16, BM_UINT16: np.uint16, BM_INT32: np.int32, BM_UINT32: np.uint32,
}

_LIB_CANDIDATES = (
    "/opt/sophon/libsophon-current/lib/libbmrt.so",
    "libbmrt.so.1.0",
    "libbmrt.so",
    "/opt/sophon/libsophon-current/lib/libbmlib.so",
    "libbmlib.so",
)

# 实测尺寸（节点 gcc 打印），用于布局自检
_EXPECTED_SIZES = {"BmDeviceMem": 24, "BmShape": 36, "BmTensor": 72}


class BmrtUnavailable(RuntimeError):
    """libbmrt 不可用（非 BM1684X 节点 / 库缺失）"""


class BmShape(ctypes.Structure):
    _fields_ = [("num_dims", ctypes.c_int), ("dims", ctypes.c_int * BM_MAX_DIMS_NUM)]

    @classmethod
    def from_dims(cls, dims: Sequence[int]) -> "BmShape":
        if len(dims) > BM_MAX_DIMS_NUM:
            raise ValueError(f"too many dims: {len(dims)}")
        shape = cls()
        shape.num_dims = len(dims)
        for i, d in enumerate(dims):
            shape.dims[i] = int(d)
        return shape

    def to_list(self) -> List[int]:
        return [int(self.dims[i]) for i in range(self.num_dims)]

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"BmShape{self.to_list()}"


class BmDeviceMem(ctypes.Structure):
    """不透明 24 字节（按 8 字节对齐）；本模块从不解引用其内部字段，只整体按值传递。"""
    _fields_ = [("raw", ctypes.c_uint64 * 3)]


class BmTensor(ctypes.Structure):
    _fields_ = [
        ("dtype", ctypes.c_int),
        ("shape", BmShape),
        ("device_mem", BmDeviceMem),
        ("st_mode", ctypes.c_int),
    ]


class BmStageInfo(ctypes.Structure):
    _fields_ = [
        ("input_shapes", ctypes.POINTER(BmShape)),
        ("output_shapes", ctypes.POINTER(BmShape)),
        ("input_mems", ctypes.POINTER(BmDeviceMem)),
        ("output_mems", ctypes.POINTER(BmDeviceMem)),
    ]


class BmNetInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("is_dynamic", ctypes.c_bool),
        ("input_num", ctypes.c_int),
        ("input_names", ctypes.POINTER(ctypes.c_char_p)),
        ("input_dtypes", ctypes.POINTER(ctypes.c_int)),
        ("input_scales", ctypes.POINTER(ctypes.c_float)),
        ("output_num", ctypes.c_int),
        ("output_names", ctypes.POINTER(ctypes.c_char_p)),
        ("output_dtypes", ctypes.POINTER(ctypes.c_int)),
        ("output_scales", ctypes.POINTER(ctypes.c_float)),
        ("stage_num", ctypes.c_int),
        ("stages", ctypes.POINTER(BmStageInfo)),
        ("max_input_bytes", ctypes.POINTER(ctypes.c_size_t)),
        ("max_output_bytes", ctypes.POINTER(ctypes.c_size_t)),
        ("input_zero_point", ctypes.POINTER(ctypes.c_int)),
        ("output_zero_point", ctypes.POINTER(ctypes.c_int)),
        ("input_loc_devices", ctypes.POINTER(ctypes.c_int)),
        ("output_loc_devices", ctypes.POINTER(ctypes.c_int)),
        ("core_num", ctypes.c_int),
        ("addr_mode", ctypes.c_int32),
    ]


_lib_lock = threading.Lock()
_libs: Optional[Tuple[ctypes.CDLL, ctypes.CDLL]] = None


def _check_layout() -> None:
    actual = {
        "BmDeviceMem": ctypes.sizeof(BmDeviceMem),
        "BmShape": ctypes.sizeof(BmShape),
        "BmTensor": ctypes.sizeof(BmTensor),
    }
    bad = {k: (actual[k], v) for k, v in _EXPECTED_SIZES.items() if actual[k] != v}
    if bad:
        raise BmrtUnavailable(f"ctypes 结构体布局与节点实测不符: {bad}（actual, expected）")


def _load_libs() -> Tuple[ctypes.CDLL, ctypes.CDLL]:
    """惰性加载 libbmrt/libbmlib 并声明签名；失败抛 BmrtUnavailable。"""
    global _libs
    with _lib_lock:
        if _libs is not None:
            return _libs
        _check_layout()
        bmrt = bmlib = None
        errors = []
        for path in _LIB_CANDIDATES:
            try:
                lib = ctypes.CDLL(path)
            except OSError as e:
                errors.append(f"{path}: {e}")
                continue
            if path.endswith("libbmlib.so") or "bmlib" in path.split("/")[-1]:
                bmlib = bmlib or lib
            else:
                bmrt = bmrt if bmrt and "bmlib" not in str(bmrt._name) else (bmrt or lib)
                if bmrt is not None and bmrt._name.endswith("libbmlib.so"):
                    bmrt = None
        # 直接按名字精确加载，避免上面的启发式出错
        for path in _LIB_CANDIDATES:
            try:
                if path.endswith("libbmlib.so") and bmlib is None:
                    bmlib = ctypes.CDLL(path)
                elif path.endswith("libbmrt.so") and bmrt is None:
                    bmrt = ctypes.CDLL(path)
            except OSError:
                continue
        if bmrt is None or bmlib is None:
            logger.debug("libbmrt/libbmlib 加载失败详情: %s", errors)
            raise BmrtUnavailable("未找到 libbmrt.so + libbmlib.so（仅 BM1684X 节点可用）")

        bmrt.bmrt_create.argtypes = [ctypes.c_void_p]
        bmrt.bmrt_create.restype = ctypes.c_void_p
        bmrt.bmrt_destroy.argtypes = [ctypes.c_void_p]
        bmrt.bmrt_destroy.restype = None
        bmrt.bmrt_load_bmodel.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        bmrt.bmrt_load_bmodel.restype = ctypes.c_bool
        bmrt.bmrt_get_network_number.argtypes = [ctypes.c_void_p]
        bmrt.bmrt_get_network_number.restype = ctypes.c_int
        bmrt.bmrt_get_network_names.argtypes = [ctypes.c_void_p,
                                                ctypes.POINTER(ctypes.POINTER(ctypes.c_char_p))]
        bmrt.bmrt_get_network_names.restype = None
        bmrt.bmrt_get_network_info.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        bmrt.bmrt_get_network_info.restype = ctypes.POINTER(BmNetInfo)
        bmrt.bmrt_tensor.argtypes = [ctypes.POINTER(BmTensor), ctypes.c_void_p, ctypes.c_int, BmShape]
        bmrt.bmrt_tensor.restype = ctypes.c_bool
        bmrt.bmrt_launch_tensor_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p,
            ctypes.POINTER(BmTensor), ctypes.c_int,
            ctypes.POINTER(BmTensor), ctypes.c_int,
            ctypes.c_bool, ctypes.c_bool,
        ]
        bmrt.bmrt_launch_tensor_ex.restype = ctypes.c_bool
        bmrt.bmrt_shape_count.argtypes = [ctypes.POINTER(BmShape)]
        bmrt.bmrt_shape_count.restype = ctypes.c_uint64
        bmrt.bmrt_data_type_size.argtypes = [ctypes.c_int]
        bmrt.bmrt_data_type_size.restype = ctypes.c_size_t

        bmlib.bm_dev_request.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        bmlib.bm_dev_request.restype = ctypes.c_int
        bmlib.bm_dev_free.argtypes = [ctypes.c_void_p]
        bmlib.bm_dev_free.restype = None
        bmlib.bm_memcpy_s2d.argtypes = [ctypes.c_void_p, BmDeviceMem, ctypes.c_void_p]
        bmlib.bm_memcpy_s2d.restype = ctypes.c_int
        bmlib.bm_memcpy_d2s.argtypes = [ctypes.c_void_p, ctypes.c_void_p, BmDeviceMem]
        bmlib.bm_memcpy_d2s.restype = ctypes.c_int
        bmlib.bm_thread_sync.argtypes = [ctypes.c_void_p]
        bmlib.bm_thread_sync.restype = ctypes.c_int
        bmlib.bm_free_device.argtypes = [ctypes.c_void_p, BmDeviceMem]
        bmlib.bm_free_device.restype = ctypes.c_int

        _libs = (bmrt, bmlib)
        logger.info("libbmrt 已加载: %s / %s", bmrt._name, bmlib._name)
        return _libs


def available() -> bool:
    """当前环境是否可做 BM1684X 推理（Windows 上返回 False）。"""
    try:
        _load_libs()
        return True
    except BmrtUnavailable:
        return False


class BmrtRunner:
    """一个 bmodel 的推理句柄。线程安全（内部一把锁串行 launch，与 TPU 排队语义一致）。"""

    def __init__(self, bmodel_path: str, dev_id: int = 0, net_name: Optional[str] = None):
        self.bmodel_path = str(bmodel_path)
        self._lock = threading.Lock()
        self._closed = False
        # (role, dtype, shape) -> BmTensor：复用设备内存，避免每次推理重复申请导致泄漏
        self._tensor_cache: Dict[Tuple[str, int, Tuple[int, ...]], BmTensor] = {}
        self.bmrt, self.bmlib = _load_libs()

        handle = ctypes.c_void_p()
        rc = self.bmlib.bm_dev_request(ctypes.byref(handle), int(dev_id))
        if rc != 0 or not handle:
            raise BmrtUnavailable(f"bm_dev_request 失败: rc={rc}")
        self._handle = handle
        self._p_bmrt = self.bmrt.bmrt_create(handle)
        if not self._p_bmrt:
            self.bmlib.bm_dev_free(handle)
            raise BmrtUnavailable("bmrt_create 失败")
        if not self.bmrt.bmrt_load_bmodel(self._p_bmrt, self.bmodel_path.encode("utf-8")):
            self.close()
            raise BmrtUnavailable(f"bmrt_load_bmodel 失败: {self.bmodel_path}")

        self.net_names = self._read_net_names()
        if not self.net_names:
            self.close()
            raise BmrtUnavailable(f"bmodel 内无网络: {self.bmodel_path}")
        self.net_name = net_name or self.net_names[0]
        if self.net_name not in self.net_names:
            self.close()
            raise BmrtUnavailable(f"net {self.net_name} 不在 {self.net_names}")
        self.net = self.bmrt.bmrt_get_network_info(self._p_bmrt, self.net_name.encode("utf-8"))
        if not self.net:
            self.close()
            raise BmrtUnavailable(f"bmrt_get_network_info 失败: {self.net_name}")

        info = self.net.contents
        self.is_dynamic = bool(info.is_dynamic)
        stage0 = info.stages[0]
        self.input_shapes: List[List[int]] = [stage0.input_shapes[i].to_list() for i in range(info.input_num)]
        self.output_shapes: List[List[int]] = [stage0.output_shapes[i].to_list() for i in range(info.output_num)]
        self.input_dtypes: List[int] = [int(info.input_dtypes[i]) for i in range(info.input_num)]
        self.output_dtypes: List[int] = [int(info.output_dtypes[i]) for i in range(info.output_num)]
        self.input_scales: List[float] = [float(info.input_scales[i]) for i in range(info.input_num)]
        self.output_scales: List[float] = [float(info.output_scales[i]) for i in range(info.output_num)]
        self.input_zero_points: List[int] = [
            int(info.input_zero_point[i]) if info.input_zero_point else 0 for i in range(info.input_num)]
        logger.info("bmodel 已加载 %s net=%s in=%s out=%s dtype=%s", self.bmodel_path, self.net_name,
                    self.input_shapes, self.output_shapes, [self.dtype_name(d) for d in self.input_dtypes])

    # -- 元信息 ---------------------------------------------------------
    @staticmethod
    def dtype_name(dtype: int) -> str:
        return _DTYPE_NAME.get(int(dtype), f"unknown({int(dtype)})")

    def _read_net_names(self) -> List[str]:
        names = ctypes.POINTER(ctypes.c_char_p)()
        self.bmrt.bmrt_get_network_names(self._p_bmrt, ctypes.byref(names))
        count = self.bmrt.bmrt_get_network_number(self._p_bmrt)
        out = []
        for i in range(count):
            raw = names[i]
            if raw:
                out.append(raw.decode("utf-8"))
        return out

    def _bytes(self, shape: Sequence[int], dtype: int) -> int:
        bm_shape = BmShape.from_dims(shape)
        return int(self.bmrt.bmrt_shape_count(ctypes.byref(bm_shape))) * int(self.bmrt.bmrt_data_type_size(dtype))

    def _acquire_tensor(self, role: str, dtype: int, shape: Sequence[int]) -> BmTensor:
        """取（必要时创建）某个输入/输出的 device tensor。

        bmrt_tensor() 每次调用都会新申请设备内存，因此必须缓存复用；否则每次推理都泄漏
        一段输入/输出内存，跑一段时间后设备内存耗尽、所有推理失败。

        key 里带 role：输入与输出即使 dtype+shape 完全相同也**不能共用**同一段设备内存，
        否则输入会被推理结果覆盖（结果错乱且难排查）。
        """
        key = (role, int(dtype), tuple(int(d) for d in shape))
        tensor = self._tensor_cache.get(key)
        if tensor is not None:
            return tensor
        tensor = BmTensor()
        if not self.bmrt.bmrt_tensor(ctypes.byref(tensor), self._p_bmrt, key[1],
                                     BmShape.from_dims(key[2])):
            raise BmrtUnavailable(
                f"bmrt_tensor 失败: {role} dtype={self.dtype_name(key[1])} shape={list(key[2])}"
            )
        # 必须持有 Python 引用：ctypes 结构被回收后 device_mem 句柄即失联
        self._tensor_cache[key] = tensor
        return tensor

    # -- 推理 -----------------------------------------------------------
    def infer(self, inputs: Sequence[np.ndarray]) -> List[np.ndarray]:
        """inputs 顺序与 bmodel 输入一致；返回按 output 顺序的 numpy 数组。"""
        if self._closed:
            raise BmrtUnavailable("runner 已关闭")
        info = self.net.contents
        if len(inputs) != info.input_num:
            raise ValueError(f"输入个数不符: 期望 {info.input_num}, 实际 {len(inputs)}")
        with self._lock:
            for i, arr in enumerate(inputs):
                shape = self.input_shapes[i]
                expect = _NP_DTYPE.get(self.input_dtypes[i])
                if expect is not None and arr.dtype != expect:
                    arr = arr.astype(expect, copy=False)
                if list(arr.shape) != list(shape):
                    raise ValueError(f"输入 {i} 形状不符: 期望 {shape}, 实际 {list(arr.shape)}")
                tensor = self._acquire_tensor("in", self.input_dtypes[i], shape)
                src = arr.ctypes.data_as(ctypes.c_void_p)
                if self.bmlib.bm_memcpy_s2d(self._handle, tensor.device_mem, src) != 0:
                    raise BmrtUnavailable(f"bm_memcpy_s2d(in {i}) 失败")
            # launch_* 需要连续的 tensor 数组；按值拷贝结构体是安全的（device_mem 句柄不变）
            in_tensors = (BmTensor * info.input_num)(
                *[self._acquire_tensor("in", self.input_dtypes[i], self.input_shapes[i])
                  for i in range(info.input_num)]
            )
            out_tensors = (BmTensor * info.output_num)(
                *[self._acquire_tensor("out", self.output_dtypes[i], self.output_shapes[i])
                  for i in range(info.output_num)]
            )
            ok = self.bmrt.bmrt_launch_tensor_ex(
                self._p_bmrt, self.net_name.encode("utf-8"),
                in_tensors, info.input_num, out_tensors, info.output_num, True, False)
            if not ok:
                raise BmrtUnavailable(f"bmrt_launch_tensor_ex 失败: {self.net_name}")
            # 该 API 异步返回，必须同步后才能 d2s，否则读到未完成的输出
            if self.bmlib.bm_thread_sync(self._handle) != 0:
                raise BmrtUnavailable(f"bm_thread_sync 失败: {self.net_name}")
            outputs = []
            for i in range(info.output_num):
                np_dtype = _NP_DTYPE.get(self.output_dtypes[i])
                if np_dtype is None:
                    raise BmrtUnavailable(f"输出 {i} dtype 不支持: {self.dtype_name(self.output_dtypes[i])}")
                buf = np.zeros(self.output_shapes[i], dtype=np_dtype)
                if self.bmlib.bm_memcpy_d2s(self._handle, buf.ctypes.data_as(ctypes.c_void_p),
                                            out_tensors[i].device_mem) != 0:
                    raise BmrtUnavailable(f"bm_memcpy_d2s(out {i}) 失败")
                outputs.append(buf)
            return outputs

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            # 先归还本 runner 申请的 device tensor（每个 key 只申请过一次），再销毁 bmrt
            if getattr(self, "_handle", None):
                for tensor in getattr(self, "_tensor_cache", {}).values():
                    try:
                        self.bmlib.bm_free_device(self._handle, tensor.device_mem)
                    except Exception:  # pragma: no cover - 释放失败不应阻断退出
                        logger.debug("bm_free_device 失败（忽略）", exc_info=True)
            self._tensor_cache = {}
            if getattr(self, "_p_bmrt", None):
                self.bmrt.bmrt_destroy(self._p_bmrt)
                self._p_bmrt = None
        finally:
            if getattr(self, "_handle", None):
                self.bmlib.bm_dev_free(self._handle)
                self._handle = None

    def __enter__(self) -> "BmrtRunner":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):  # pragma: no cover
        try:
            self.close()
        except Exception:
            pass
