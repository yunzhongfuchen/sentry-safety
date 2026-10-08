# 2026-10-08 RK3588 / RKNN 清理

目标（active goal 待办 3）：移除 RK3588/RKNN 代码与权重，**保留 Windows 本地 CPU 路径不变**。

## 决策
- **调度策略**：`CorePinnedStrategy`（NPU 核心绑定）随硬件移除；`select_detection_strategy(setting)`
  统一返回 `SerialStrategy`（历史 setting 值 auto/parallel/serial 仍接受）。Windows 本地 npu_cores
  恒为 0 本就走 Serial，故本地行为不变。
- **参数/字段**：`npu_cores` / `use_npu` / `npu_core` 全部移除。
- **主机仅 RKNN 使用的工具**：`_iou` / `_nms_boxes` / `_preprocess` / `_postprocess_rknn` 一并删除。
  - 副作用：ledger F4（`_iou` 的 `y2 = min(box_b[3], box_b[3])`）在**主机**的实例随之消失；
    **worker** `postprocess.iou` 仍保留该写法（原为与主机 parity）。现 parity 约束已不存在，
    是否修正**待用户确认**（见「待定」）。
- **安装脚本**：删除 `install.sh`（RK3588 一键安装）；保留 `start.sh`（通用启动器，SE8 主机可用），
  去掉其中 RKNN 检查分支。
- `.rknn` 不再被模型上传 API / 前端接受。

## 文件
- 删除：`backend/rk3588_detector.py`、`weights/yolov8n.rknn`（gitignored）、`install.sh`
- 源码：`backend/inference_engine.py`、`backend/main_multi.py`、`backend/camera_manager.py`、
  `backend/config.py`、`backend/model_registry.py`、`backend/safety_detection/{__init__,api,detector_core}.py`、
  `worker/postprocess.py`、`scripts/pack.py`、`frontend/safety_detection/{models,settings}.html`、
  `start.sh`、`requirements.txt`
- 测试：`tests/test_detection_strategy.py`、`tests/test_inference_engine_registry.py`、
  `tests/test_relation_engine.py`、`tests/test_selected_camera_display.py`、`tests/test_model_registry.py`、
  `tests/test_detector_types_api.py`、`tests/worker/test_worker_preprocess_postprocess.py`

## 验证
- `python -m pytest -q` → **538 passed**（4 个既存 FastAPI `on_event` 警告）
- `.rknn` 上传被拒：新增回归 `test_upload_rknn_model_rejected`（断言 400 + 未落盘）
- `import backend.main_multi` OK；`detect_best_device()` 返回 `cpu`/`gpu`

## 已消解（2026-10-08 收口）
- **worker `postprocess.iou` 的 y2 写法**：已修正为 `y2 = min(box_a[3], box_b[3])`
  （原 `min(box_b[3], box_b[3])`），并把 `decode_yolo` / `nms_boxes` 向量化；见 commit
  `d83d68b`。修正后重跑 Plan 3 精度门 **PASSED**（recall 1.0 / precision 1.0 /
  mean_score_dev 0.0031 / max_score_dev 0.0263），记录见
  `notes/2026-10-08-perf-tuning.md` §五。回归用例见 `tests/worker/test_worker_preprocess_postprocess.py`。
- SE8 主机已按清理后的版本重新部署（`scripts/deploy_host.py`），并完成真机联调与端到端验证，
  见 `notes/2026-10-08-host-deploy.md`、`notes/2026-10-08-e2e-validation.md`。
