# 主机本地解码协调：远端相机不再占用主机解码资源（90 路容量改造）

日期：2026-10-09
分支：`feat/detection-frames`

## 背景

做 90 路容量评估时发现：`camera_manager` 对**每个启用的摄像头**都起一个 reader 线程，
`_reader_loop_inner` 里 `cap.read()` 是紧循环（成功后不 sleep，队列满就丢旧帧），
也就是按**视频流真实帧率一直解码**。而 `/cameras` 里上报的 `fps` 只是
`decode_scheduler` 的消费速率（背景路 1 帧/秒、主画面 25 帧/秒），并不包含 reader
的持续解码量。

实测证据（改造前）：

- `main_multi` 持着 6 条到摄像头源的 established 连接（fd 23–28 → 8090–8095）。
- 6 个 reader 线程各占 ~5–6% 核。
- 这些相机的推理早已交给 3 台 BM1684X worker，主机这层解码纯属浪费。

真实 RTSP（H.264 1080p@25fps）单路解码约 0.2–0.3 核，90 路 ≈ 18–27 核，
16 核的 SE8 主机直接爆；而节点侧（88.6 请求/秒/节点上限）只需 6 请求/秒。

## 方案

主机只对「真正需要本地帧」的相机常驻解码：

```
need_local(cam) = 非远端相机
               or 当前被选中为主画面（本地推流预览）
               or 正在录像
               or 处于按需抓帧的临时 hold 窗口
```

- 远端（已分配 worker）且不需要本地帧的相机 → 挂起本地解码：停 reader 线程、
  释放 cap，但**保留** `config.enabled` 与状态显示，`local_decode=False`。
- 选中/取消主画面、录像启停、相机增删、算法变更都会由协调线程重新对齐。
- Windows / 无 `workers.json` 环境下 `remote_detector is None`，判定恒为「需要本地
  解码」，行为与改造前完全一致。

## 改动

- `backend/camera_manager.py`
  - `CameraState.local_decode_suspended` / `transition_until` 字段。
  - `set_local_decode(camera_id, enabled)`：挂起/恢复本地解码（幂等）。
  - `_suspend_local_decode`：停 reader + 释放 cap，保留启用状态。
  - `is_local_decode_active` / `is_local_decode_transitioning`。
  - `set_camera_source`：先停后启期间标记过渡期（5s），避免协调线程在窗口内把它
    重新拉起来读到旧源。
  - `get_camera_status`：新增 `local_decode` 字段；挂起的远端相机状态固定上报
    `connected`（连接状态由 worker 侧维护），否则重启后会永久显示 `connecting`
    导致监控页在线数/绿点不对。
- `backend/main_multi.py`
  - `_camera_needs_local_decode()` / `_reconcile_local_decode()`。
  - `_hold_local_decode(camera_id, seconds)`：按需抓帧的临时窗口。
  - `_local_decode_reconcile_loop()`：2 秒周期协调线程（覆盖所有变更路径）。
  - 启动、`_do_set_main_camera`、`_push_remote_camera_config` 后立即协调一次。
  - `/cameras/{id}/snapshot`：远端相机先临时 hold + 本地解码抓一帧（最多等 5s），
    窗口到期自动回收。
- `tests/test_local_decode_reconcile.py`：19 个新测试。

## 实测效果（SE8 主机 + 8 路相机，6 路远端在跑）

| 指标 | 改造前 | 改造后 |
| --- | --- | --- |
| `main_multi` CPU | ~308% | ~151% |
| 到摄像头源的主机连接 | 6 | 0（仅选中那路保留） |
| 远端相机 `local_decode` | — | False（主画面那路 True） |
| 遥控相机 `status` | connected | connected |

验证项：远端相机 `/snapshot` 返回 200（0.15s）；把主画面切到远端相机后
`local_decode` 变 True、`/stream` 正常出流（3s/7.5MB）；切回后自动挂起；
对远端相机做视频源切换后不会被协调线程误拉起；worker 侧 `frame_seq` 持续增长、
告警记录持续入库。

## 遗留

- 远端相机的连接状态目前按「worker 托管」上报为 `connected`，未接 worker 侧健康度；
  节点掉线时主机不会自动把该相机标红（需要后续把 worker heartbeat 接到相机状态上）。
- `SelectedCameraDisplay` 读的是 `camera_manager.get_latest_frame`，所以被选中预览的
  远端相机必须保留本地解码（单路 ~0.2–0.3 核）；若要连这一路也省掉，需要改成用
  worker 回传帧推流，但预览帧率会掉到检测间隔（~1–2.5 fps）。