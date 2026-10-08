# Plan 3 — 模型转换、精度门、真机联调与 RK3588 清理

> 目标：把 fire/smoke 的 `.pt` 转成 BM1684X `bmodel`，用精度门证明与现有 `.pt` 推理等价，
> 然后端到端联调（主机 + 3 节点）跑出真实检测，最后清掉 RK3588/RKNN 遗留并做优化。
> 依赖：Plan 2 完成（节点能推理、能回传）。

Spec: `docs/superpowers/specs/2026-10-08-sophon-se8-deployment-design.md`

## 0. 事实
- 阶段一目标模型：`fire` 与 `smoke` **共用** `model_key=yolo11s_v4_std` / `model_path=yolo11s_v5_std.pt`
  （`config/algorithms.json` 现状：fire=class2、smoke=class3）。权重在 `weights/yolo11s_v5_std.pt`。
  → 阶段一只需转换**一个** bmodel 即可同时服务 fire+smoke。
- 转换必须在 Linux x86 跑 tpu-mlir：主机 venv `~/opt/tpuc`（`source ~/opt/tpuc/bin/activate`）。
- Windows 有 torch+ultralytics（无 onnx/onnxslim）；节点无 torch。pt→onnx 放 Windows 做（可选主机另装 ultralytics）。
- `config/bmodels.json` 结构（Plan 1 已定）：`model_key -> bm1684x -> {file, quant, input_size}`。

## 1. 任务清单

### Task 1：pt → onnx（Windows，可复现脚本）
- `scripts/export_onnx.py`（Windows 跑）：ultralytics `YOLO(...).export(format="onnx", imgsz=640, opset=12, simplify=True, dynamic=False)`。
- 产出 `weights/yolo11s_v5_std.onnx`；记录 ultralytics/onnx 版本到 `docs/superpowers/notes/2026-10-08-onnx-export.md`。
- 单测（Windows）：`tests/test_export_onnx_meta.py` 校验输入输出名/shape（不跑 torch 导出，只校验产物元数据，产物缺失时 skip）。

### Task 2：onnx → bmodel（主机 tpuc venv）
- `scripts/convert_bmodel.sh`（在主机跑）：`model_transform` → `run_calibration`（校准集：从本地测试视频抽 100 帧）→
  `model_deploy --chip bm1684x --quantize int8`（同时出一个 fp32/fp16 版本备精度对比）。
- 产出 `models/bm1684x/yolo11s_v5_std_bm1684x_{int8,fp16}.bmodel`；写入 `config/bmodels.json`。
- 记录完整命令与日志到 `docs/superpowers/notes/2026-10-08-bmodel-conversion.md`。

### Task 3：精度门（gate，必须先过再联调）
- `tools/precision_gate.py`：固定图集（`tests/data/frames/`，从本地视频抽 30-50 帧，含正负样本）上比较
  (a) 主机 `.pt`（ultralytics，CPU）与 (b) 节点 bmodel 的 boxes：
  同类别匹配 IoU≥0.5 的框占比 ≥ 95%、平均 score 偏差 ≤ 0.05、正样本帧**零漏检**。
- 产出报告 `docs/superpowers/notes/2026-10-08-precision-gate.md`（含差异样例图）。
- **不达标**：先查预处理 parity（D5：resize vs letterbox、RGB/BGR、量化 scale），再调校准集/量化方式；仍不行就上报。

### Task 4：worker 用真实 bmodel 跑通 fire/smoke
- 把 bmodel 推到 3 节点（`scripts/deploy_worker.py --push-model`），节点 `/detect` 返回真实 raw boxes。
- 主机侧 `remote_detector` 的 relation 判定出 `detected=true`（用一张已知有火的帧做定向测试）。

### Task 5：主机服务在 SE8 上部署运行
- 主机上跑 `backend/main_multi.py`（systemd `sentry-host.service` 或 nohup+日志，按 spec §9 定），
  `config/cameras.json` 先配**一路测试源**（本地 mp4 起一个 RTSP/HTTP 流），`config/workers.json` 打开 remote。
- Web 接口可达，前端能看检测结果。

### Task 6：真机端到端联调与证据链验证
- 端到端跑 ≥10 分钟：主机编排 → 节点推理 → 回传 → 证据帧/VLM 帧一致性（同一次推理那一帧）→ 报警链路。
- 记录 `docs/superpowers/notes/2026-10-08-e2e-validation.md`：时延分布、丢帧/超时计数、结果一致性抽查。

### Task 7：RK3588/RKNN 清理
- 移除 RKNN 运行路径（`rknnlite` 依赖、`*.rknn`、`inference_engine` 里 RKNN 分支、`detect_npu_cores` 的 rknn 探测），
  **保留 Windows 本地 CPU 路径**（用户明确要求 win 保留不改）。
- 影响面先列清单再改；每删一处跑全量单测；`weights/*.rknn`、`*_rknn*` 相关文件删除。
- 产出 `docs/superpowers/notes/2026-10-08-rknn-removal.md`（删除清单 + 保留清单 + 理由）。

### Task 8：优化（跑通之后）
- 指标：单节点吞吐（每秒推理数）、端到端时延 p50/p95、CPU/内存/句柄、解码并发上限。
- 优化项（按实测取）：bmodel 常驻 + 输入输出零拷贝、同帧多类型共用一次推理（已具备）、
  `/detect` 线程池与 TPU 并发匹配、JPEG 质量/尺寸、解码降采样、90 路动态分配的可行上限评估。
- 产出 `docs/superpowers/notes/2026-10-08-perf-tuning.md`（前后对比数据）。

## 2. 验收（Plan 3 Done = 本 loop 目标达成）
1. fire/smoke 的 bmodel 过精度门，报告在仓库里。
2. 主机 + 3 节点联调跑通：一路真实/模拟摄像头端到端产出正确检测（含证据帧）。
3. RK3588/RKNN 清理完成且 Windows 本地路径未被破坏（全量单测绿）。
4. 有可复现的部署/转换/联调文档与脚本；有性能数据。

## 3. 风险
- tpu-mlir 对 yolo11s 的算子支持/量化精度（Task 3 gate 兜底；必要时换 fp16 或改回 yolov8s）。
- 节点解码并发上限（Task 8 压测；必要时减路或主机旁路）。
- 主机服务在 SE8 上的运行方式（systemd vs 容器）需按现场确定。
