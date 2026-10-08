# 2026-10-08 性能与 90 路可行性（定位 + 优化 + 压测）

**环境**：SE8 主机 `192.168.0.111`（16 核 / 64 GB，跑 `backend/main_multi.py`）+
节点 node1 `172.16.140.11`（BM1684X，`yolo11s_v5_std_f16.bmodel`）。
相机 `e2e-fire`（源 `http://172.16.140.200:8090/stream.mjpg`，类型 fire+smoke，同帧共享一个 bmodel）。
节点 python 为 `/usr/bin/python3`，`PYTHONPATH=/opt/sentry-worker:/opt/sophon/sophon-opencv_0.12.0/opencv-python`。

## 一、根因：瓶颈不是 TPU，而是 Python 后处理

在节点上用真实 bmodel + 1080p 帧逐段计时（重复 20 次取均值）：

| 阶段 | 修复前 | 修复后 |
| --- | --- | --- |
| 预处理 `preprocess`（1080p→640 f16 NHWC→NCHW） | 21.5 ms | 21.2 ms |
| 推理 `BmrtRunner.infer`（bmrt launch+sync） | 10.0 ms | 9.9 ms |
| 后处理 `decode_yolo`（解码 + NMS） | **86.3 ms** | **0.1 ms** |
| JPEG 编码（回传证据帧） | 16.4 ms | 16.5 ms |

4 线程并行时的单次耗时（看是否受 GIL 限制）：

| 阶段 | 修复前 4 线程 | 修复后 4 线程 |
| --- | --- | --- |
| `preprocess` | 12.1 ms（约 1.8× 加速，部分并行） | 11.6 ms |
| `infer` | 10.3 ms（无加速，`_lock` 串行） | 10.1 ms |
| `decode_yolo` | **86.7 ms（完全无加速 → GIL 绑定）** | 0.1 ms |

**结论**：修复前单请求 ~117 ms 中，**后处理占 ~74%**，而 TPU 只占 ~9%。
`decode_yolo` 对 8400 个 anchor 逐行做 Python 循环（每行 `pred[4:].max()` + `argmax()`），
且释放不了 GIL，所以「加线程 / 加 TPU 核」都不会提升吞吐——这也解释了为什么并发 1→16
吞吐始终平台在 8–9/s。

## 二、单节点吞吐（修复前/后，真机压测）

方法：主机侧脚本对 node1 `/detect` 发起 N 路并发，用 `/health` 的 `latency_ms.count`
（推理完成后自增）作为完成计数。

| 并发 N | 修复前 吞吐 | 修复后 吞吐 | 修复前 ack | 修复后 ack | 修复前连接错误 | 修复后连接错误 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 7.1/s | 17.6/s | 0.003s | 0.002s | 0 | 0 |
| 4 | 8.3/s | 30.3/s | 0.019s | 0.018s | 0 | 0 |
| 8 | 9.3/s | **37.7/s** | 0.027s | 0.043s | 0 | 0 |
| 16 | 8.5/s | — | **1.09s** | **0.07s** | 部分 | 0 |
| 32 | 0.32/s | — | 1.33s | 0.16s | **大量 reset** | 0 |
| 48 | — | — | — | 0.25s | — | 0 |

worker `/health` 单请求时延：**p50 118 ms → 31.9 ms**（avg 47.3 ms），检测结果不变。

> 说明：修复后 N≥16 的「吞吐」不再线性上升，是因为新增了在途上限（见下），超出的请求
> 会立刻返回 `busy` 而不是排队；这正是期望的背压行为。

## 三、多核 TPU 实验（结论：当前不需要）

单独测 `BmrtRunner`（纯 bmrt，不含前后处理）：`core_num=1`，每个 handle 约 10–22 ms；
用 K 个 handle 并行：

| K | 吞吐 |
| --- | --- |
| 2 | 83 inf/s |
| 4 | 163 inf/s |

即 libbmrt 的多 handle 确实能并行跑（多核），**但当前前后处理已不是瓶颈，且单节点
37/s 已远超 90 路需求（见下）**，所以本轮不做多核改造，仅在需要时作为后续杠杆保留。

## 四、本轮修复/优化（均已真机验证）

1. **`worker/postprocess.py::decode_yolo` 向量化**：8400 anchor 的 Python 循环改为 numpy
   掩码 + 批量坐标换算；解码 86.3 ms → 0.1 ms。输出与逐行参考实现逐值等价
   （`tests/worker/test_worker_preprocess_postprocess.py::test_decode_yolo_vectorized_matches_reference`，
   7 seed × 2 分辨率 × 3 置信度阈值）。
2. **修正 `iou()` 的 `y2` 历史 bug**：原为 `min(box_b[3], box_b[3])`（恒等于 `box_b[3]`，
   会高估 IoU、过度抑制）。原先是为了与主机 `backend.inference_engine._iou` 逐值 parity
   （ledger F4），而该主机 RKNN 实例已随 RK3588 移除，parity 约束消失，故修正为
   `min(box_a[3], box_b[3])`。`nms_boxes` 同步向量化，抑制顺序与原实现一致。
3. **worker listen backlog 调大**（`WorkerHTTPServer.request_queue_size = 128`）：stdlib
   默认只有 5，突发并发下 accept 队列满会触发 TCP SYN 重传（表现为 ack 延迟约 1s）
   甚至连接复位。修复后 N=16/32/48 的 ack 从 1.0–1.3s 降到 0.07–0.25s，连接错误归零。
4. **worker 在途上限与背压**（`max_inflight`，默认 `max_concurrency×2`）：超过上限立刻返回
   `200 {"status":"busy"}` 并计入 `stats.rejected_busy`，避免队列/内存无界增长。
   主机侧 `RemoteDetector` 对非结果响应按「本轮未命中」处理（租约超时 → `reset_missed`），
   语义安全。
5. **主机模型加载失败负缓存**（`backend/inference_engine.py`）：主机无 ultralytics / 无本地
   `.pt` 时，检测循环每轮都会重复解析路径并刷 `model not found`；改为 `(device, model_path)`
   负缓存 + 60s 重试节流 + 每模型只告警一次。真机 63s 窗口日志从 ~126 条降到 2 条。

## 五、验证：精度门重跑 PASSED

改完 `decode_yolo` 与 `iou` 后，重跑 Plan 3 的精度门（onnxruntime 参考 vs 节点 f16 bmodel）：

```
[frames] fire3.mp4 抽 40 帧 → /home/se8/work/sentry/gate_frames
[reference] onnxruntime(yolo11s_v5_std.onnx, conf 0.3) → ref.json
[probe] node1 实测 40 帧 → cand.json
[gate] PASSED
frames_compared 40 / ref_boxes 41 / cand_boxes 41 / matched 41
recall 1.0 / precision 1.0 / mean_score_dev 0.0031 / max_score_dev 0.0263
frames_with_miss 0   matched_per_class {3:27, 2:14}
```

即：向量化 + IoU 修正后，节点检测结果与 onnxruntime 参考**逐框一致**，无漏检、无误检。
（与修复前那次 PASSED 的 recall/precision 相同，score 偏差同量级。）

> 复现踩坑：`bmsec pf <local> <remote>` 是 `rsync src dst` 语义——`dst` 必须是**父目录**
> （否则会在 `dst` 下再套一层同名目录）；且不带 `--delete`，重复推送前要先清空目标目录，
> 否则新旧帧混在一起会让精度门误报「候选缺帧」。

### 稳定性复测（改完后，290 s / 30 样本）

| 节点 | detect | post_ok | detect_error | post_fail | rejected_busy | no_frame | stale | 相机 | p50 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| node1 | 38 | 38 | 0 | 0 | 0 | 0 | 0 | connected 全程 | 34.3 ms |
| node2 / node3 | 0（空闲，无相机分配） | 0 | 0 | 0 | 0 | 0 | 0 | — | — |

检测节奏仍为约 1 次 / 7.6 s（相机 interval=10 s，符合），全程零错误、零背压触发。

## 六、90 路可行性（更新后结论）

需求（用户设定）：每路每 10 s 检测一次、每次抽 2 帧、每路 2–3 个模型；同帧同 `model_key` 去重。

| 场景 | 每帧推理次数 | 总需求 | 3 节点容量（≈3×37 ≈ 110/s） | 占用 |
| --- | --- | --- | --- | --- |
| A：同帧可去重（当前 fire+smoke） | 1 | 18/s | 110/s | 16% |
| B：每帧 2 个不同模型 | 2 | 36/s | 110/s | 33% |
| C：每帧 3 个不同模型 | 3 | 54/s | 110/s | 49% |

**结论：90 路在三种场景下都可行且有充分余量**（修复前只有场景 A 勉强可行）。
主机 16 核、压测期 `%Cpu 11.5 us / 86 id`，主机侧不是瓶颈；
`RemoteDetector` 的 `ThreadPoolExecutor(max_workers=8)` 对 3 节点 ~18 req/s 的 ack 派发也绰绰有余。

## 七、待办 / 未决
- 多核 TPU 并行（第三节）暂不需要，作为后续大流量杠杆保留。
- `max_concurrency` 是否从 4 上调：当前 4 已能到 37/s；如需更高可压测 8。
- 主机告警推送旧地址 `192.168.4.16:5004`（每报警一次失败日志）是否清空。
- 主机服务 systemd vs nohup 是否落定。

## 复现命令
```bash
# 分层耗时（节点上；脚本 /home/se8/tpuprof.py 由本机生成后 bmsec pf 到节点）
timeout 300 bmsec run 1 'PYTHONPATH=/opt/sentry-worker:/opt/sophon/sophon-opencv_0.12.0/opencv-python python3 /tmp/tpuprof.py'

# 主机侧并发压测：并发 POST /detect，轮询 /health 的 latency_ms.count 作为完成计数
# 节点时延分布：GET http://172.16.140.11:8700/health 里的 latency_ms
```
