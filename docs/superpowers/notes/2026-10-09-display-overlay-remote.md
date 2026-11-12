# 监控主画面「显示检测类型」不画框 —— 远端叠加框修复

日期：2026-10-09
分支：`feat/detection-frames`

## 现象
监控页打开「显示检测类型」后，主画面没有出现检测框；但同一路相机的告警
（小模型）是正常的。

## 根因
主画面是**服务端画框**：`<img src="/cameras/{id}/stream">` 直接消费 MJPEG，
没有前端 canvas 叠加。画框逻辑在 `SelectedCameraDisplay`：

- `_detect_loop()` 调 `safety_detector.detect()` —— 这条是**主机本地 ultralytics**
  路径，只读/写 `_last_detection_results`。
- `_display_loop()` 仅在 `results` 与 `enabled_types` 都非空时调
  `MultiDetector._annotate_frame()`。

在 SE8 上本地路径是死的：日志持续报
`ultralytics not available, CPU YOLO fallback disabled` /
`yolo11s_v5_std.pt model not found`，主机也没有 `weights/`。于是本地 `detect()`
恒为空 → 无框。

架构上的不对称：`_detect_loop` + `_reader_session` 在主机本地取流，
只有告警/调度路径 (`multi_detector` → `RemoteDetector`) 才 offload 到节点；
主画面叠加从未接到远端结果。

## 修复
远端相机的主画面叠加改由 worker 推理驱动，本地路径保持不变（Windows 兼容）。

- `RemoteManager`：记录每路相机已下发到 worker 的类型集合，新增
  `types_for(camera_id)`。
- `RemoteDetector`：
  - 新增 `submit_display_detect(camera_id, dtypes, callback)`：复用 worker
    `/detect` 契约（fast-ack + 结果经 `/api/worker/result` 回传），但用独立的
    `_display_pending` 账本，**不污染**告警采样的 in-flight 守卫、采样进度与冷却。
  - `on_worker_result` 先查 display 账本，命中则走 `_handle_display_result`
    （在主机的帧上跑 `judge`/`pose_result_from_subjects` 得到结果，回调给主画面）。
  - `remote_types_for(camera_id)` 透传 manager 的类型集合。
- `SelectedCameraDisplay`：
  - `set_remote_detector()` 注入；`_detect_loop` 中若相机是远端且注入存在，改走
    `_remote_display_tick()`（按显示间隔、单在途、带超时租约），否则维持本地检测。
  - `_on_remote_display_results()` 更新 `_last_detection_results` 与
    `_last_detection_size`（worker 实际推理帧尺寸）。
  - `_scale_results_to_frame()`：worker 推理帧尺寸可能 ≠ 主机显示帧尺寸
    （相机配了 width/height 时 worker 仍按原生解码），按比例缩放框/关键点，
    避免错位。
- `init_components` 在 remote 启用后调用 `selected_camera_display.set_remote_detector()`。

## 验证
- 单测：`python -m pytest -q` → 669 passed（新增 RemoteDetector 显示账本 5 例、
  Display 远端叠加 7 例）。
- 现场（SE8，worker 1/2/3）：
  - `POST /display-types {"fire":true,"smoke":true}` 后，worker 回传
    `boxes={'fire':n,'smoke':m}`、`size=(1280,720)`，与显示帧一致。
  - 抓取 `/cameras/e2e-fire/stream` 一帧，画面出现「烟雾 0.69」检测框。

## 兼容性
- Windows / 无 workers.json（`remote_manager` 未启用）：`set_remote_detector` 不注入，
  `_detect_loop` 仍走本地 ultralytics，行为与改造前完全一致。
