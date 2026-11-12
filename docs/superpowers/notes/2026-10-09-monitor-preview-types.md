# 2026-10-09 — 监控页预览类型（preview_types，B 方案）

承接 `2026-10-09-runtime-task-repush.md`。本机（SE8，x86 主机 + 3×BM1684X）监控页的
「显示检测类型」勾选后不画框，原因是显示路径被裁剪，本机与 Windows 本地行为不一致。

## 问题

`SelectedCameraDisplay._remote_display_tick` 只请求 `rd.remote_types_for(camera_id)` 里的类型
（= 已下发的 `types`）。而 worker 也只跑 TaskSpec 里的类型：

- `worker/detect.py`：`requested = [d for d in dtypes if d in spec_types]`，未下发的记 warning 跳过。

于是「未在该相机启用」的算法，即使 bmodel 已转换，也**永远不会在监控页画框**；而在 Windows
本地路径下 `_detect_loop` 直接 `ensure_models_loaded(types_to_detect)` + `detect`，任意有模型的
类型都能预览。两条路径行为不一致。

## 方案（B）

TaskSpec 增加一段 `preview_types`：**已转换但未启用**的类型，仅供监控页画框。

- `backend/remote/task_spec.py`：`build_task_spec(camera_cfg, chip, include_preview=True)`
  - 抽出 `_build_type_entry()`（类型级原子性：任一模型未转换则整型跳过）；
  - enabled 类型进 `types`，未启用但可转换的进 `preview_types`；
  - 无任何 enabled 类型时仍返回 `None`（远端相机至少要有一个告警类型，worker 的
    `types` 也必须非空）；
  - 预览类型未转换只记 debug，不算问题。
- `worker/taskspec.py`：`preview_types` 与 `types` 同等校验（`_validate_type_section`）；
  新增 `dispatchable_types()` = `types ∪ preview_types`。
- `worker/detect.py`：`/detect` 接受 `types ∪ preview_types`（`all_types`）。
- `backend/remote/remote_manager.py`：`_camera_types` 改存 `_dispatchable_types(spec)`
  （types ∪ preview_types），因此 `types_for()`/`remote_types_for()` 天然放宽到「可推理集合」；
  原子性判断仍只看 `types`，预览段不会掩盖 enabled 类型缺 bmodel。
- **主机显示路径零改动**：`_handle_display_result` 本就按 `registry.get(dtype)` 泛化处理，
  `safety_detector.judge` 是纯规则判定（不加载模型）。

告警路径不受影响：`detector_core._process_camera` 的 `due_types` 由相机启用的类型排程决定，
与 `remote_types_for` 无关；显示检测走独立的 `_display_pending` 账本。

## 顺带修掉的潜伏 bug

`backend/safety_detection/sleep_detect.py` 顶层 `from ultralytics import YOLO`（**从未使用**，
真正的模型实例由 `inference_engine` 自己创建）。SE8 主机没有 ultralytics，于是远端 pose 的
监控页预览在 `_stabilize_pose_results` → `from safety_detection.sleep_detect import
SleepDisplayTracker` 处抛 `ModuleNotFoundError: No module named 'ultralytics'`。
删除该未使用 import，模块变回零重依赖。回归测试 `tests/test_sleep_detect.py::
test_imports_without_ultralytics`（把 `sys.modules['ultralytics'] = None` 后 reload）。

## 验证（SE8 现场）

- 节点 TaskSpec：`e2e-fire-2` → `types=['fire','smoke']`，`preview_types=['cigarette','mask','sleep','明火2']`。
- 监控页预览请求确实下发：选中 `e2e-fire-2`、只勾 `sleep` → node1 `/detect` +21 次、
  post_ok +21（旧逻辑会因过滤为空而 0 次）。
- **可视化证据**：把 `e2e-fire-2` 的 `fire` 关掉、只预览 `明火2`，在火焰帧抓到画框
  「**明火2 0.61**」；同一位置用 `fire` 勾选时标签是「明火 0.61」——证明框来自预览路径而非已启用类型。
- **不告警**：`fire` 关闭期间预览 `fire`，`e2e-fire-2: fire detected` 记录 0 条。
- pose 预览在主机上不再报 `ModuleNotFoundError`。
- 全量测试 708 passed（新增 `preview_types` 相关：task_spec 4、worker taskspec 6、worker detect 1、
  remote_manager 3、sleep_detect 1）。

## 兼容性

Windows 本地模式无 `workers.json` → `remote_manager` 为 None，`preview_types` 不参与；
本地路径本就支持任意可加载类型预览，行为不变。