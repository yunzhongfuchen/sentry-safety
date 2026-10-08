# 2026-10-08 性能与 90 路可行性（压测 + 优化）

**环境**：SE8 主机 `192.168.0.111`（16 核 / 64 GB，运行 `backend/main_multi.py`）+
节点 node1 `172.16.140.11`（BM1684X，`yolo11s_v5_std_f16.bmodel`，单模型 f16 640×640）。
相机 `e2e-fire` 源 `http://172.16.140.200:8090/stream.mjpg`，类型 fire+smoke（共享同一 bmodel）。

**方法**：主机侧 Python 脚本对 node1 `/detect` 发起 N 路并发请求，用 `/health` 的
`latency_ms.count`（推理完成后自增）作为完成计数，测「提交→全部完成」的吞吐。

## 一、单节点吞吐（真实压测）

| 并发 N | ack | 全部完成 | 吞吐 (inf/s) | p50 (ms) | p95 (ms) | max (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.003s | 0.141s | 7.12 | 120.9 | 398.6 | 433.9 |
| 2 | 0.008s | 0.255s | 7.84 | 121.3 | 398.6 | 433.9 |
| 4 | 0.019s | 0.483s | 8.28 | 121.8 | 398.7 | 433.9 |
| 8 | 0.027s | 0.860s | **9.30** | 131.5 | 398.7 | 433.9 |
| 16 | 1.091s | 1.875s | 8.53 | 186.2 | 401.9 | 437.0 |
| 32 | 1.330s | 98.758s | 0.32 | 191.0 | 408.5 | 437.0 |

（p95/max 偏高是因为 `latency_ms` 是 512 长度滑动窗口，仍含先前 24 路突发造成的离群；稳态 p50≈118 ms。）

### 结论
1. **单节点容量 ≈ 8–9 次推理/秒**（≈ 1/118ms），与单请求时延一致。
2. **并发不提升吞吐**：N 从 1 增到 16，吞吐始终 7–9/s 平台化。原因是
   `worker/bmrt_runner.py::BmrtRunner.infer` 用 `self._lock` 串行化——**每个 bmodel 在节点上
   只有一条推理线程 / 一个 bmrt handle**，即**目前只用到 BM1684X 的一个 TPU 核**。
   `worker/agent.py` 的 `max_concurrency=4` 只是 HTTP/executor 层并发，实际推理仍排队。
3. **突发连接无准入控制**：N=32 时客户端大量 `ConnectionResetError`，吞吐崩到 0.32/s。
   stdlib `ThreadingHTTPServer` 的 accept/backlog + 线程在突发下会拒连。

## 二、主机侧

- 主机 16 核、压测期 `%Cpu 11.5 us / 86 id`，`main_multi.py` 约 123% CPU（≈1.2 核）——**不是瓶颈**。
- `/system/mode` 响应 2 ms；`/api/worker/result` 入站极快。
- `backend/remote/remote_detector.py`：`ThreadPoolExecutor(max_workers=8)`、`request_timeout_ms=3000`。
  对 3 节点、~18 req/s 的 ack 派发（RTT≈120ms）绰绰有余。

## 三、90 路可行性粗估

需求按用户设定：**每路每 10 s 一次检测、每次抽 2 帧、每路 2–3 个模型**；模型按 `model_key`
同帧去重（fire+smoke 共享时 1 帧只需 1 次推理）。

| 场景 | 每帧推理次数 | 总需求 | 3 节点容量(~25/s) | 结论 |
| --- | --- | --- | --- | --- |
| A：同帧模型可去重（当前 fire+smoke） | 1 | 90×2/10 = **18/s** | 25/s | 72% 占用，**可跑但几乎无余量** |
| B：每帧需 2 个不同模型 | 2 | 90×2×2/10 = **36/s** | 25/s | 1.4×，**不足** |
| C：每帧需 3 个不同模型 | 3 | 90×2×3/10 = **54/s** | 25/s | 2.2×，**明显不足** |

> 注意：上表 **未** 计入多帧之间是否可复用（同一相机两帧内容不同，不可复用）；
> 也未计 VLM 侧开销（VLM 在主机，与本 worker 推理无关）。

### 结论
- 只要「一路的同帧检测能收敛到 1 次 bmodel 推理」（多类型共享 model_key，或合并模型头），
  90 路（18/s）在 3 节点上**可行**，但只有 ~28% 余量。
- 若一路确需 2–3 个**不同**模型，当前 3 节点**不够**，必须先做下面的多核优化。

## 四、优化建议（按收益排序）

1. **启用 BM1684X 多核并行（最高收益，~数倍）**：为同一 bmodel 建多个 `BmrtRunner`
   （多个 bmrt handle / 绑不同 TPU 核），去掉/加宽 `BmrtRunner.infer` 的全局锁，
   按核数并发。BM1684X 多核理论上可把单节点 8.5/s 提到 ~25–34/s，3 节点 ≈ 75–100/s，
   即覆盖场景 B/C。
2. **多类型合并推理**：把一路需要的多个模型合并成一次前向（多头 / 大 batch），或确保
   共享 `model_key`（fire/smoke 已如此）——直接降低「每帧推理次数」。
3. **worker 准入与背压**：给 `/detect` 加在途上限（≈ `max_concurrency`）+ 更大 listen backlog，
   超出返回 429/`busy` 而不是 reset；主机侧 `/detect` 每节点在途上限 = 节点 max_concurrency。
   解决 N=32 的拒连/崩溃式退化。
4. **int8 混合精度**：f16 单次 118ms；用 `--quantize_table` 把末端 Concat/Sigmoid 等
   敏感层抬回 f16、其余 int8，可降时延（此前纯 int8 末端不一致，故整体用 f16）。
5. **降采样/JPEG 调参**：worker 回传的 `frame_jpeg_b64` 按需降尺寸/质量（仅证据用），
   不影响推理输入 640×640；减少节点→主机带宽与主机解码压力。
6. **调度**：`assignment.py` 启动时按数量平均分一次已够用；若后续按负载动态再平衡，
   需以节点 `/health` 的 `latency_ms.p95` 为权重。

## 五、本轮已实施的优化（并验证）

**主机侧模型加载失败负缓存 / 告警去重**（`backend/inference_engine.py`）：
- 现象：主机无 ultralytics / 无本地 `.pt`，`main_multi.py` 的检测循环每轮都调用
  `ensure_models_loaded` → 每秒重复解析路径并打 `model not found` / `Model X not loaded`，
  多相机时是每秒多条日志 + 无谓文件系统探测。
- 修复：`_load_failed`（按 `(device, model_path)`）负缓存 + `_load_retry_interval=60s`
  节流；`_warned_missing` 使 `_run_model` 每模型只告警一次；加载成功后清除缓存。
- 验证（真机）：重启前 63 s 内 ~126 条 `not found`；修复后同样窗口**仅 2 条**
  （启动各一次），检测不受影响（fire/smoke 正常出结果，node1 `post_ok` 持续增长）。
- 单测：`tests/test_inference_engine_registry.py::TestModelLoadNegativeCache`（4 例）；
  全量 `python -m pytest -q` → **544 passed**。

## 六、未实施 / 待确认
- 多核 TPU 并行（建议 1）尚未实现——需先确认 BM1684X 上多 handle 的核绑定方式与稳定性。
- worker 准入/背压（建议 3）尚未实现。
- `worker/postprocess.iou` 的 `y2 = min(box_b[3], box_b[3])`（历史 host-parity，ledger F4）
  在主机端 RKNN/本地实例删除后 parity 已不成立，是否修正待用户确认。

## 复现命令
```bash
# 节点吞吐压测（在主机上跑，N 为并发数；用 latency_ms.count 计完成）
python3 - <<'PY'
import json,threading,time,urllib.request
B="http://172.16.140.11:8700"; TOK="se8-dev-token-0908"
# ...（见本轮脚本；核心：并发 POST /detect，轮询 /health 的 latency_ms.count）
PY
```
