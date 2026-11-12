# 真机 RTSP 加固（TCP 传输 + I 帧等待）

日期：2026-10-10　分支：`feat/detection-frames`

## 背景

按需采集（`OnDemandCapture`）在 MJPEG 模拟器上验证通过，但真机是 H.264 RTSP 拉流，机制不同：
连接后必须等到下一个 I 帧才能解码，且建连本身有开销。暴露三个问题：

1. 节点侧 RTSP 默认走 **UDP**，丢包会导致 H.264 解码失败 / 反复重连。
2. `acquire_timeout_s` 默认 **3s**，若相机 I 帧间隔 > 3s，按需连接会超时拿不到新帧。
3. `capture_idle_close_s` 是否需要调整未评估。

## 改动

- `deploy/sentry-worker.service`：新增
  `Environment=OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp`（与主机侧 `backend/camera_manager.py` 一致）。
- `worker/capture.py`：模块顶部 `os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")`
  作双保险（脱离 systemd 直接跑也生效）。
- `worker/agent.py`：`acquire_timeout_s` 默认 3.0 → **6.0**。
- `worker/worker.example.json`：补 `"acquire_timeout_s": 6.0`。

## 未采纳：调大 capture_idle_close_s

`idle_close_s` 只在 **大于等于采样间隔** 时才能减少重连次数。当前各算法 `interval=10s`，
把 `idle_close` 从 3 调到 6 只是把连接多留 3s：重连次数不变（仍每 10s 一次），带宽却 +30%。
所以保持 **3.0** 不动。要真正消灭重连只能近常连，而主码流常连 = 720 Mbps 不可行
（替代方案：子码流常连，1–2 Mbps/路）。

## 部署与验证

- 主机侧更新 4 个文件 → `scripts/pack_worker_bundle.py --out /tmp/sentry-worker.tar.gz`
  → `scripts/deploy_worker.py --bundle /tmp/sentry-worker.tar.gz --node 1 --node 2 --node 3`。
- 三节点 `systemctl show sentry-worker -p Environment` 已带 `OPENCV_FFMPEG_CAPTURE_OPTIONS=rtsp_transport;tcp`。
- 代码 `acquire_timeout_s` 默认 6.0；节点 `/etc/sentry-worker/worker.json` 未显式设置该项，故走新默认。
- 健康：`detect_error` / `no_frame` / `post_fail` / `rejected_busy` 全 0。

## 待真机确认

- 相机 **I 帧间隔（GOP）建议 ≤2s**，否则每轮按需连接都要多等一个 I 帧。
- 统一 **H.264**（不要 H.265，sophon-opencv 不一定支持）。
- `acquire` 超时会返回上一帧（可能已过期）。真机上建议加「帧太旧就跳过」判断，避免重复检测同一帧。
- 跨网段路由：节点现经主机 `MASQUERADE 172.16.140.0/24` 访问相机网段，真机网段需确认可达。
