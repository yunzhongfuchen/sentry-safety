"""device tensor 复用/释放的回归测试（Windows 离线，用假 lib 驱动真实代码路径）。

背景：bmrt_tensor() 每次调用都会新申请一段设备内存。早期实现每次 infer 都重新申请且从不
归还，设备内存随推理次数线性泄漏，最终 bm_alloc_gmem failed / bmrt_tensor(in 0) 失败，
整个 worker 停止出结果（现场：node1 约 1.5h 后 100% 失败，cam1/cam2 从此不再告警）。
"""
import ctypes
import threading

import numpy as np

from worker import bmrt_runner as br


class FakeBmrt:
    def __init__(self, input_shape=(1, 1, 2, 2), output_shape=(1, 1, 2, 2)):
        self.tensor_calls = []
        self.launch_calls = 0
        self.destroy_calls = 0
        self._keep = []
        self._input_shape = list(input_shape)
        self._output_shape = list(output_shape)

    def bmrt_get_network_info(self, p_bmrt, name):
        info = br.BmNetInfo()
        info.input_num = 1
        info.output_num = 1

        in_shapes = (br.BmShape * 1)(br.BmShape.from_dims(self._input_shape))
        out_shapes = (br.BmShape * 1)(br.BmShape.from_dims(self._output_shape))
        in_dtypes = (ctypes.c_int * 1)(br.BM_FLOAT32)
        out_dtypes = (ctypes.c_int * 1)(br.BM_FLOAT32)
        in_scales = (ctypes.c_float * 1)(1.0)
        out_scales = (ctypes.c_float * 1)(1.0)
        in_zp = (ctypes.c_int * 1)(0)
        out_zp = (ctypes.c_int * 1)(0)
        stages = (br.BmStageInfo * 1)()
        stages[0].input_shapes = ctypes.cast(in_shapes, ctypes.POINTER(br.BmShape))
        stages[0].output_shapes = ctypes.cast(out_shapes, ctypes.POINTER(br.BmShape))

        info.stages = ctypes.cast(stages, ctypes.POINTER(br.BmStageInfo))
        info.input_dtypes = ctypes.cast(in_dtypes, ctypes.POINTER(ctypes.c_int))
        info.output_dtypes = ctypes.cast(out_dtypes, ctypes.POINTER(ctypes.c_int))
        info.input_scales = ctypes.cast(in_scales, ctypes.POINTER(ctypes.c_float))
        info.output_scales = ctypes.cast(out_scales, ctypes.POINTER(ctypes.c_float))
        info.input_zero_point = ctypes.cast(in_zp, ctypes.POINTER(ctypes.c_int))
        info.output_zero_point = ctypes.cast(out_zp, ctypes.POINTER(ctypes.c_int))

        self._keep.extend([in_shapes, out_shapes, in_dtypes, out_dtypes,
                           in_scales, out_scales, in_zp, out_zp, stages, info])
        return ctypes.pointer(self._keep[-1])

    # -- 推理路径 -------------------------------------------------------
    def bmrt_tensor(self, tensor_ptr, p_bmrt, dtype, shape):
        self.tensor_calls.append((int(dtype), tuple(shape.to_list())))
        # 用一个自增地址模拟"新申请的一段设备内存"
        tensor_ptr._obj.device_mem.raw[0] = len(self.tensor_calls)
        return True

    def bmrt_launch_tensor_ex(self, *args):
        self.launch_calls += 1
        return True

    def bmrt_destroy(self, p_bmrt):
        self.destroy_calls += 1


class FakeBmlib:
    def __init__(self):
        self.freed = []

    def bm_dev_request(self, handle_ptr, dev_id):
        handle_ptr._obj.value = 0x2000
        return 0

    def bm_dev_free(self, handle):
        pass

    def bm_memcpy_s2d(self, handle, mem, src):
        return 0

    def bm_memcpy_d2s(self, handle, dst, mem):
        return 0

    def bm_thread_sync(self, handle):
        return 0

    def bm_free_device(self, handle, mem):
        self.freed.append(int(mem.raw[0]))
        return 0


def _install(monkeypatch, **kwargs):
    bmrt = FakeBmrt(**kwargs)
    bmlib = FakeBmlib()
    monkeypatch.setattr(br, "_libs", (bmrt, bmlib))
    return bmrt, bmlib


def _make_runner(monkeypatch, input_shape=(1, 1, 2, 2), output_shape=(1, 1, 2, 2)):
    """绕开需要真库的加载路径，直接构造 runner，以驱动真实的 infer()/close() 逻辑。"""
    bmrt, bmlib = _install(monkeypatch, input_shape=input_shape, output_shape=output_shape)
    runner = br.BmrtRunner.__new__(br.BmrtRunner)
    runner.bmodel_path = "fake.bmodel"
    runner._lock = threading.Lock()
    runner._closed = False
    runner._tensor_cache = {}
    runner.bmrt, runner.bmlib = bmrt, bmlib
    runner._handle = ctypes.c_void_p(0x2000)
    runner._p_bmrt = ctypes.c_void_p(0x1000)
    runner.net_name = "net"
    runner.net = bmrt.bmrt_get_network_info(None, b"net")
    runner.input_shapes = [list(input_shape)]
    runner.output_shapes = [list(output_shape)]
    runner.input_dtypes = [br.BM_FLOAT32]
    runner.output_dtypes = [br.BM_FLOAT32]
    return runner, bmrt, bmlib


def test_infer_allocates_tensors_once_and_reuses(monkeypatch):
    runner, bmrt, _ = _make_runner(monkeypatch)
    x = np.zeros((1, 1, 2, 2), dtype=np.float32)

    for _ in range(5):
        out = runner.infer([x])
    assert len(out) == 1

    # 1 个输入 + 1 个输出，只在首次申请；后续推理复用（这就是防泄漏的关键）
    assert len(bmrt.tensor_calls) == 2
    assert bmrt.launch_calls == 5


def test_close_frees_every_allocated_tensor_once(monkeypatch):
    runner, bmrt, bmlib = _make_runner(monkeypatch)
    x = np.zeros((1, 1, 2, 2), dtype=np.float32)
    for _ in range(3):
        runner.infer([x])

    runner.close()

    assert sorted(bmlib.freed) == [1, 2]        # 两个 device mem 各归还一次
    assert bmrt.destroy_calls == 1
    assert runner._tensor_cache == {}
    runner.close()                              # 幂等：再次 close 不应重复释放
    assert sorted(bmlib.freed) == [1, 2]


def test_shape_change_allocates_additional_tensor(monkeypatch):
    """动态形状时按 (dtype, shape) 建新缓存，而不是复用错尺寸的 tensor。"""
    runner, bmrt, _ = _make_runner(monkeypatch)

    runner.infer([np.zeros((1, 1, 2, 2), dtype=np.float32)])
    runner.input_shapes = [[1, 1, 4, 4]]        # 模拟动态 shape 变化
    runner.infer([np.zeros((1, 1, 4, 4), dtype=np.float32)])

    shapes = [call[1] for call in bmrt.tensor_calls]
    assert (1, 1, 2, 2) in shapes and (1, 1, 4, 4) in shapes
    assert len(bmrt.tensor_calls) == 3          # 输入 2 种形状 + 输出 1 种


def test_input_and_output_never_share_one_device_buffer(monkeypatch):
    """输入/输出 dtype+shape 相同时必须各占一段设备内存（共用会被输出覆盖）。"""
    runner, _, _ = _make_runner(monkeypatch)
    runner.infer([np.zeros((1, 1, 2, 2), dtype=np.float32)])

    addrs = {key: tensor.device_mem.raw[0] for key, tensor in runner._tensor_cache.items()}
    assert len(addrs) == 2
    assert sorted(addrs.values()) == [1, 2]      # 两段互相独立的设备内存
