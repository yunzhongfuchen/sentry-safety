# 主码流按需采集（merged sampling grid + on-demand RTSP）

日期：2026-10-10　分支：`feat/detection-frames`

## 背景

主机（SE8 x86）+ 3×BM1684X worker。要让 90 路走 **H.264 主码流（8 Mbps/路）**，
但主码流常连 = 720 Mbps，网卡与交换机都吃不消。
目标：90 路控制在 ~180–220 Mbps，代价是接受抽帧多 1–2s 延迟。

## 设计

两个改动配合，缺一不可：

1. **主机侧合并采样网格**（`MultiDetector._process_remote_camera` + `_remote_grid_step`）
   - 之前：6 个类型各自独立定时器，互相错开，导致每路相机约每 2s 就发一次请求（0.46 req/s）。
   - 现在：每路相机维护一个采样网格，网格步长 = 该路启用类型中最小的「到期间隔」
     （`min(interval, verification_frame_interval if sampling_active else interval)`，下限 0.2s）。
     网格到点后，把**本刻所有到期类型合并进一次请求**。
   - 效果：一路相机近似「每 interval 秒一次请求，一次带全部类型」，而非每类型一次请求。

2. **worker 按需采集**（`worker/capture.py: OnDemandCapture`，由 `spec.decode.mode` 选择）
   - `continuous`：常连（默认，Win / 本地路径不变）。
   - `ondemand`：只在 `acquire()` 请求时连接源，取到「调用之后的新帧」后空闲 `idle_close_s`
     再断开；空闲线程负责关闭/重连。

`decode.mode` 由 `config/workers.json` 的 `capture_mode` 决定，经
`build_task_spec(..., capture_mode=, capture_idle_close_s=)` 下发到每个 TaskSpec。
开关是**显式 opt-in**：不改配置即维持 continuous，Win 行为零变化。

## 落地记录（主机 192.168.0.111，API 8111）

- 部署：`worker/*`（含新增 `worker/pose.py`）+ `backend/remote/task_spec.py`、
  `backend/remote/remote_manager.py`、`backend/safety_detection/detector_core.py`、
  `scripts/pack_worker_bundle.py`。
- 打包清单修复：`pack_worker_bundle.py` 的 `MEMBERS` 之前漏了 `worker/pose.py`，
  而 `worker/detect.py` 顶部**无条件**导入它 → 缺它会直接导致节点 worker 起不来。已补上。
- `scripts/deploy_worker.py --bundle /tmp/sentry-worker.tar.gz --node 1 --node 2 --node 3` 三节点 OK。
- `config/workers.json` 增加 `"capture_mode": "ondemand"`、`"capture_idle_close_s": 3.0`，重启主机。
- 90 路任务均分 30/30/30，TaskSpec 的 `decode` 已带 `mode=ondemand`。

## 实测（90 路模拟源，480px/q50）

| 指标 | 之前 | 之后 |
| --- | --- | --- |
| 主机 enp4s0f1 RX | ~60 MB/s | **15.3 MB/s** |
| 每路请求频率 | ~0.43/s | ~0.096/s（≈10.4s 一次） |
| node 任务数 | 不等 | 30/30/30 |
| 空闲连接 | 常连 | 快照时 0/30 连接（按需断开） |
| `rejected_busy` | 105/30s | 3/60s |
| `detect_error` / `post_fail` | — | 0 |

按此占空比外推主码流：90 × 8 Mbps × ~26% ≈ **187 Mbps**，落在预算内。

## 踩坑

- **单个类型的 `interval` 会支配整路网格步长。** 运行期新增的算法「明火2」默认
  `interval=1`，把整路拉成 1s 轮询；而 1s < `idle_close_s=3s`，连接永不空闲关闭，
  按需采集退化成常连（带宽仍 ~60 MB/s）。已把该算法 `defaults.interval` 改为 10。
  结论：要走按需省带宽，**所有类型的 `interval` 必须明显大于 `idle_close_s`**。
- 节点 `TaskStore` 会累积历史相机任务（主机删除相机后残留），实测有 63 个陈旧任务常连。
  已移到 `/var/lib/sentry-worker/tasks-stale-<ts>/`（可逆），保留 30/30/30。
- 节点运行 **Python 3.8.2**（`/usr/bin/python3`），新 worker 代码需保持 3.8 兼容
  （`typing.List/Dict`，不用 `list[...]` 运行时求值 / `X | Y` / `removeprefix`）。

## 兼容与回滚

- Win/本地：不设 `capture_mode`（或设 `continuous`）即完全不受影响。
- 回滚：`config/workers.json` 去掉 `capture_mode`（或设 `continuous`）→ 重启主机。
- 90 路模拟：`DELETE /cameras/sim-v{N}-{K}`。

## 待办 / 可选

- HTTP 抓拍优先级（Hikvision `ISAPI/Streaming/channels/101/picture`、Dahua
  `cgi-bin/snapshot.cgi?channel=1`）作为 on-demand RTSP 之外的更省带宽路径，需先确认相机型号。
- `capture_idle_close_s` 若下调到 ~1s，占空比可再降一半（代价：重连次数增加）。