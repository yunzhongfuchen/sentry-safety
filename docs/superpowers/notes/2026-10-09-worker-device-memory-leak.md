# 2026-10-09 现场故障：worker device memory 泄漏（cam1/cam2 停报）

## 现象
`cam1`（`e2e-fire`）与 `cam2`（`e2e-fire-2`）在 2026-10-09 凌晨 2 点后不再产生告警；
同期 `cam3-cam6`（node2/node3）仍正常。两个停报相机都落在 **node1**。

## 排查证据
```text
node1 /health
  cameras: e2e-fire   connected=false  frame_seq=47209  frame_age_s=23643   # 采集早于 02:40 断开
           e2e-fire-2 connected=true   frame_seq=228078 frame_age_s=0.09
  stats:   detect=6895  detect_error=5071  post_ok=1822
node1 journal
  [bmlib_memory][error] bm_alloc_gmem failed, dev_id = 0, size = 0x4b0000
  [BMRT][must_alloc_device_mem:2896] FATAL:device mem alloc failed ... desc=tensor
  ERROR worker-detect: 检测失败 cam=e2e-fire-2: bmrt_tensor(in 0) 失败
  ERROR worker-detect: 检测失败 cam=e2e-fire:   bmrt_tensor(in 0) 失败
  src/bmjpuapi_jpeg.c: could not allocate DMA buffer for bitstream buffer
  WARNING cap-e2e-fire: 采集异常(读失败: http://172.16.140.200:8090/stream.mjpg)
```
- 首次 `bm_alloc_gmem failed`：`2026-10-08 22:43:13`（node1 于 21:17 重启后约 1.5h）。
- 02:38-02:40 采集也开始报 `bm_opencv ... (u != 0 in create)` 并断开——**JPEG 解码与 bmodel
  推理共用同一块设备内存池**，推理泄漏把解码的 DMA 也吃掉了。
- node2/node3 同样在反复重启（node2 `NRestarts=4`），只是重启把泄漏清零、相机暂时恢复。

## 根因
`worker/bmrt_runner.py::infer()` 每次调用都用 `bmrt_tensor()` **重新申请**输入/输出 device mem，
事后**从不释放**。`bmrt_tensor()` 每次都会新分配一段设备内存，于是泄漏量随推理次数线性增长：
~1000 次推理后设备内存耗尽 → 所有推理 `bmrt_tensor(in 0) 失败` → 该节点相机全部停报（无帧回传即无告警）。

## 修复
- `infer()` 改为按 `(role, dtype, shape)` 缓存并**复用** tensor；`close()` 里逐个 `bm_free_device`
  归还（`bmrt_destroy` 之后再 `bm_dev_free`）。
- key 带 `role`：输入与输出即使 dtype+shape 相同也**不共用**同一段设备内存（否则输入会被输出覆盖）。
- 单测：`tests/worker/test_bmrt_runner_tensor_reuse.py`（复用次数、close 释放且幂等、形状变化新建缓存、
  输入输出不共用 buffer）。

## 验证（真机）
- 三节点重部署 `rev=8f6cf30` 后：`NRestarts=0`、`detect_error=0`。
- node1 定向压测：**1898 次推理 0 失败**，`bm_alloc_gmem failed` 计数 **0**
  （旧代码约 1000 次即失效，已跨过失效点）；`e2e-fire` 采集恢复 `connected=true`。
- cam1/cam2 恢复告警：2026-10-09 09:25 起持续产生 `fire`/`smoke` 记录与证据帧。

## 复现/压测方法
主机上直接打 worker 的 `/detect`（带 `X-Worker-Token`），保持 `max_inflight` 门限以内并发，
累计到 1500+ 次后看 `/health` 的 `detect_error` 与 journal 里的 `bm_alloc_gmem failed` 计数：
```python
# 目标 accepted 数达成即停；busy 说明超过 worker 在途上限，稍后重试即可
POST http://<node>:8700/detect  {"camera_id":"e2e-fire-2","types":["fire"],"request_id":"...","ts":<now>}
```
