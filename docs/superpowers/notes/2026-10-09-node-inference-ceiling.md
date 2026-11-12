# BM1684X 单节点推理上限压测（2026-10-09）

## 目的
回答两个问题，为容量规划提供**实测**依据（不是外推）：
1. 单个 BM1684X 节点（AH0001-1/2/3）对当前烟雾/火灾模型的**推理上限**是多少；
2. 上限的瓶颈在哪（TPU / 预处理 / JPEG / 句柄数），以及多 bmrt 句柄（K）是否值得开。

## 为什么绕开 HTTP
worker 的 `/detect` 有 `max_inflight`（默认 8）准入，用它压测量到的是**准入上限**而不是推理上限。
新增 `scripts/node_infer_bench.py` 直接驱动真实推理路径分层测：

- `infer_only`：单 runner 串行，只测 TPU 段 → 单个设备句柄的硬上限；
- `full_request`：`preprocess → infer → decode_yolo → JPEG 编码`，按 `--concurrency C` × `--runners K` 组合扫描 →
  单节点服务上限与各阶段 p50。

因此脚本**不做 base64 与 HTTP 序列化**（那部分约亚 ms 级），其余与 `worker/detect.py` 的 `WorkerDetector.run` 逐行同构。

## 环境
- 节点：AH0001-3（172.16.140.13），BM1684X，8 核，6276 MB 内存；NPU 无 `bm-smi`，无法直接读 TPU 利用率。
- 模型：`/opt/sentry-worker/models/yolo11s_v5_std_f16.bmodel`（f16，输入 640×640，fire/smoke）。
- 帧：1280×720 BGR，取自**生产同源**的真实 MJPEG 流（`http://172.16.140.200:8090/stream.mjpg`）。
- 单请求参数：`pixel_scale=1/255`，`conf=0.3`，`jpeg_quality=85`。
- 压测期间生产 worker 服务照常在跑（空闲，约 0.4 req/s），即压测量与生产负载**共存**。

## 结果

### A) TPU 硬上限（infer_only，单句柄串行）
| 节点 | 吞吐 | 单次 |
|---|---|---|
| node1 | 105.8 /s | 9.45 ms |
| node2 | 105.0 /s | 9.52 ms |
| node3 | 105.2 /s | 9.51 ms |

三节点一致，**单设备句柄 ≈ 105 infer/s（≈9.5 ms/infer）**。

### B) 完整每请求吞吐（K=1，含 JPEG）
| C | req/s | p50 pre | p50 infer | p50 post | p50 jpeg |
|---|---|---|---|---|---|
| 1 | 26.2 | 21.7 | 9.7 | 0.3 | 6.3 |
| 2 | 45.3 | 24.7 | 10.5 | 1.4 | 7.3 |
| 4 | 65.1 | 35.1 | 14.6 | 0.6 | 9.7 |
| 8 | 66.2 | 45.2 | 59.0 | 2.2 | 11.0 |
| 16 | 66.7 | 51.4 | 166.7 | 2.5 | 11.4 |
| 32 | 65.3 | 52.8 | 397.6 | 3.1 | 12.0 |

**C=4 就进入平台，单节点服务上限 ≈ 66–67 req/s**（单位 ms）。

### C) 多 bmrt 句柄（K=2 / K=4）
| K | C=2 | C=4 | C=8 | C=16 | C=32 |
|---|---|---|---|---|---|
| 1 | 45.3 | 65.1 | 66.2 | 66.7 | 65.3 |
| 2 | 44.9 | 64.8 | 69.3 | 67.8 | 66.5 |
| 4 | 46.5 | 64.8 | 69.1 | 66.9 | 69.6 |

**K 基本无增益**（±3%，在噪声内）。原因见瓶颈分析：瓶颈在 CPU 侧，TPU 没被打满。

### D) JPEG 成本（--no-encode）
| C | 含 JPEG | 不含 JPEG |
|---|---|---|
| 1 | 26.2 | 32.0 |
| 8 | 66.2 | 72.5 |
| 16 | 66.7 | 73.5 |

JPEG 编码在高并发下只占约 **8–10%**；去掉后上限 ≈ 73/s。

### E) 持续负载（回归护栏）
`C=8 K=1`，**3000 次**推理单进程连跑：44.55 s → **67.3 req/s**，errors=0。
与 B 表 C=8 点（66.2）一致 → 上限稳定、无随时间的退化。

## 瓶颈分析
- **预处理是主瓶颈且最差扩展**：`cv2.resize(1280×720→640×640)` + BGR2RGB + dtype cast 的 p50
  从 C=1 的 21.7 ms 涨到 C=8 的 45.2 ms、C=32 的 52.8 ms —— 进程内并行度上去后它自己变慢了（CPU/缓存争用）。
- `infer` 的 p50 随 C 近似线性上涨（9.7 → 397.6 ms）**是排队时间**，不是真实 TPU 时间（真实 9.5 ms）；
  多个线程在单 runner 的锁上排队。
- 所以节点是 **CPU/GIL 受限，不是 TPU 受限**：跑到 66/s 时 TPU 只用了其 105/s 能力的 **≈63%**。

## 结论
1. **单节点服务上限 ≈ 66–68 req/s**（该模型 + 720p 帧 + JPEG 回传；不含 JPEG ≈ 73/s）。
2. 达到平台所需的并发 **C≈4** 就够；再往上只增延迟不增吞吐。
3. **多 bmrt 句柄（K>1）在本流水线无收益** → worker 每模型保持 K=1、调 `concurrency` 即可。
   之前"K=4 → 163 infer/s"是**纯 TPU 段**的结论，在完整流水线里被 CPU 段掩盖。
4. 三节点合计 ≈ **200 req/s**（含 JPEG）。

## 对 90 路容量的意义
- 90 路 × 每 10 s 一次检测 × 每次抽 2 帧 = **18 req/s**。
- 平均分摊到 3 节点 = **6 req/s/节点 ≈ 上限的 9%**；即使不平均（单节点扛 18/s）也只占 27%。
- TPU 侧：18 req/s × 2 模型（fire+smoke，同帧一次推理）= 36 infer/s，对三节点 315 infer/s 能力约 11%。
- 结论：**当前按 90 路规划的负载离单节点上限很远**，余量充足；真正需要关注的仍是每节点 CPU
  （预处理）而不是 TPU。

## 产物
- `scripts/node_infer_bench.py`（本地工作区，**未提交**）。
- 节点上已放 `/tmp/node_infer_bench.py`（可直接复跑）；`/tmp/sweep.sh` 为本次扫描脚本。
- 原始日志：节点 3 `/tmp/sweep.log`。

复跑方式（节点）：
```
PYTHONPATH=/opt/sentry-worker:/opt/sophon/sophon-opencv_0.12.0/opencv-python \
  python3 /tmp/node_infer_bench.py \
    --bmodel /opt/sentry-worker/models/yolo11s_v5_std_f16.bmodel \
    --source http://172.16.140.200:8090/stream.mjpg \
    --iters 400 --concurrency 8 --runners 1 --label C8_K1
```

## 回归护栏
压测后三节点 `sentry-worker` 均 `ActiveState=active`、`NRestarts=0`，
`journalctl | grep -c bm_alloc_gmem` = **0**（设备内存泄漏修复持续有效）。
生产侧 6 路相机全部在线、持续报警，未受压测影响。

---

# 追加：怎么加快（2026-10-09 当日实测）

## 1. 已实施——预处理优化：单帧 21ms → 9ms（逐值一致）
根因：`worker/preprocess.py` 的 NHWC→NCHW 是 `np.transpose + ascontiguousarray` 在
**float32** 上做的，要搬运 4.9 MB（占单帧预处理的一大半）；float 路径还有 3~4 次整块分配。
更关键的是 **numpy 逐元素运算持 GIL**，并发一上来就退化成串行 —— 这就是 B 表里
`preprocess` p50 从 21.7ms 涨到 52.8ms、吞吐卡在 66/s 的真正原因。

改法（逐值 bit-exact）：
- 转置拷贝改到 **uint8** 上做（待搬运字节只有 1/4）：实测 ~10ms → ~2.5ms；
- float32 路径改用 `np.multiply(..., dtype=float32)` 起手 + 就地 `-=` / `*=`，去掉多余临时数组。

效果（node3，1280×720 → 640×640 单帧）：

| 指标 | 优化前 | 优化后 |
|---|---|---|
| preprocess 单帧（串行） | 21.4 ms | 9.0 ms |
| preprocess 并发 C=8 | 82 req/s | 277 req/s |
| **单节点整链上限（C=8,K=1）** | **66.8 req/s** | **88.6 req/s** |
| p50 preprocess | 44.7 ms | 11.4 ms |

逐值一致性：14 组参数组合（float32/uint8/int8 × NCHW/NHWC × 各种 scale/zp/pixel_scale）
对「旧实现忠实转写」断言 `np.array_equal == True`；用例见
`tests/worker/test_worker_preprocess_postprocess.py`。

## 2. CPU 不再是瓶颈后，多句柄（K）才开始有意义
优化前 CPU 受限，K=2/4 完全没有增益（±3%）；优化后瓶颈回到 TPU/单句柄，K 立刻见效：

| K\C | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| 1 | 70.4 | 83.4 | 88.2 | 90.6 |
| 2 | 71.2 | 106.6 | 119.4 | 121.0 |
| 4 | 73.0 | 108.4 | **129.1** | 117.8 |

- 最佳吞吐 **C=8 K=4 → 129.1 req/s**（p50 总延迟 ≈57 ms）；
- 低延迟点 **C=4 K=2 → 106.6 req/s**（p50 ≈35 ms）；
- 相对原始 66.8 req/s，整链上限可达 **~1.9×**。

## 3. 还没做、留作后续
- **worker 每模型多句柄（runner pool）**：`BModelCache` 现在每模型只 1 个 runner，
  改成 K 个轮转即可吃到 88 → 129 req/s。属并发模型改动，未擅自实施。
- **bmcv 硬件预处理**：把 resize/色转下沉到 VPU（sophon-demo 的做法），可再省掉 ~9ms CPU/帧。
- **采集侧**：`cap.read()` 满速拉流，每相机 720p MJPEG 约 25 fps ⇒ ~4ms/帧 JPEG 解码，
  2 相机/节点约 0.2 核。换真实 RTSP 时直取子码流可同时省解码与 resize。

## 小结
- 只做「预处理优化」一项：单节点 **66.8 → 88.6 req/s**，零风险（逐值一致），已落地在
  `worker/preprocess.py`。
- 需要更高时再开 runner pool（→129 req/s）。
- 90 路场景每节点只需 ~6 req/s，优化前后都有 10 倍以上余量 ⇒ **性能不是当前瓶颈**。
