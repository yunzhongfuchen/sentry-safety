# 2026-10-09 — BM1684X worker 侧 pose（睡岗）解码落地

承接 `2026-10-09-best-pose-bmodel.md`：`yolov8s-pose_f16.bmodel` 已转换并部署到 3 个节点，
但节点侧不会解码姿态头（`decode_yolo` 只认 `4+nc`，会把 `[1,56,8400]` 的 51 个关键点通道
当成 52 类误读），所以睡岗推理当时是「不出结果/出乱框」。本次补齐 worker 侧。

## 改了什么

- **新增 `worker/pose.py`**（节点侧，纯 numpy、不依赖 ultralytics）
  - `analyze_sleep` / `dedupe_subjects`：从 `backend/safety_detection/sleep_detect.py` 逐值移植。
  - `decode_yolo_pose`：通道拆分 `4(框) + nc(类别) + 17*3(关键点)`；框与关键点 x/y 从
    模型输入空间（640）按 `orig/input` 缩放到原帧；关键点 conf 已是 sigmoid。含 NMS + dedupe。
  - `subjects_payload`：关键点 numpy → 嵌套 list，`posture` 用中文 label（与主机本地路径一致）。
  - `kpt_shape` 可由 TaskSpec 覆盖，默认 `(17,3)`；类别数从通道数推出（pose 一般为 1）。
- **`worker/detect.py`**
  - `run()` 按 `post_process` 分支：`yolo_pose` → `{"pose_subjects": [...]}`，其余仍 `raw_by_model`。
  - 新增 `_run_pose()`（单模型推理 → 解码 → 判睡）。

## 主机侧：零新代码

`backend/remote/remote_detector._build_result` / `_handle_display_result` 早已按
`post_process == "yolo_pose"` 走 `pose_result_from_subjects`，之后复用同一个
`_handle_standard_detection` 告警流水线；`detector_core.draw_results` 已能画骨架；
主画面 `_on_remote_display_results` 会调 `_stabilize_pose_results`（跨帧防抖）。
SE8 是 x86 主机、`device != "gpu"`，GPU scheduler 不启动，pose 不会被 `externally_managed`
接管，因此和 fire/smoke 一样走「到期类型 → remote 派发」。

## 验证

1. **解码数值 parity**（Win，onnxruntime vs ultralytics pt，同图同 640 canvas）：
   4/4 人、IoU ≈ 0.98、关键点平均像素误差 **0.01 px**。
2. **节点真机**（node1，`yolov8s-pose_f16.bmodel` + 部署后的 `worker/`）：bus.jpg 4 人、
   score ≈ 0.91~0.93、关键点正常、`posture=站立/坐姿`、`sleeping=false`。
3. **主机端到端**：在 `e2e-fire` 打开 `sleep` 后重启主机 → 节点 journal
   `cam=e2e-fire types=['sleep'] infer=33.8ms`；主机日志
   `e2e-fire sleep has boxes but detected=False, resetting progress`（即 worker 回传了
   真人 subject、主机正确包装成 pose result 并判定未睡岗）；无新报错。
4. **单测**：`tests/worker/test_worker_pose.py`（8：移植差分 + 解码/缩放/conf_floor/通道不符/2D
   + payload JSON 安全 + worker 分支），`tests/test_remote_detector.py` 加 2 例 pose 端到端
   （告警/不告警）。全量 `pytest -q` → **681 passed**。

## 部署 / 配置变更

- `worker/pose.py`、`worker/detect.py` → 3 节点 `/opt/sentry-worker/worker/`（md5 校验一致），
  `systemctl restart sentry-worker`。
- 主机 `config/cameras.json`：`e2e-fire` 的 `algorithms.sleep.enabled=true`
  （备份 `config/cameras.json.bak-pose-*`）。这是为验证打开；关掉即回到纯 fire/smoke。

## 已知 / 注意

- 主机未装 ultralytics，§13.1-4 的「sleep 走主机 CPU 回退」目前不成立（回退需要主机有
  ultralytics）。现在 pose 已在节点跑通，该回退非必需；若仍要保留回退需在主机装 ultralytics。
- `detector_core._handle_standard_detection` 里 `has boxes but detected=False, resetting progress`
  由 WARNING 降为 DEBUG（睡岗类型只要画面有人但没睡就会命中，属正常态，不该当告警刷屏）。
- 姿态模型走的是 plain resize（无 letterbox），与主机本地路径一致；框/关键点回缩放后 AR 正确。
