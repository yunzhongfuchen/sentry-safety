# 算能 SE8（3×BM1684X）分布式推理部署改造设计规范

## 1. 背景与目标

`sentry-safety` 原本是 RK3588 边缘端安全检测项目：主服务（FastAPI）与检测推理在同一台设备上，通过 RKNN/NPU 跑模型。现需迁移到算能（Sophgo）SE8 一体机。

硬件与现状（现场勘查，详见 `docs/服务器-SE8-S1-host-记录.md`）：

- 主机：Hygon x86_64、16 核、62G、Ubuntu 22.04.5、Docker 28.1.1，SN `HMXTW40BFJIAH0001`（与旧记录 `192.168.4.116` 为同一台，现 IP `192.168.0.111`）。
- 3 个算力节点：`172.16.140.11/12/13`，BM1684X，Ubuntu 20.04 aarch64，SDK `v23.09 LTS-SP4`，已装 `libsophon-0.5.1` / `sophon-ffmpeg` / `sophon-opencv`；**未装、也不需要 `sophon-sail`**（节点侧改用 ctypes 直连 `libbmrt`，见 §13.1 决策 3）。
- 网络：apt、清华 PyPI、`developer.sophgo.com`、`docker.m.daocloud.io` 可达；GitHub / Docker Hub 不可达。
- tpu-mlir 转换环境已在主机 venv `/home/se8/opt/tpuc` 装好并跑通 cmodel 自检。

> **实施变更（落地后回填 2026-10-08）**：本文档 §4/§6 原按「节点安装 `sophon-sail`、用 `sail`
> 会话池推理」设计；实际落地改为 **ctypes 直连 `libbmrt`（零第三方依赖）**，理由与真机实测见
> `docs/superpowers/notes/2026-10-08-bmrt-spike.md` 与 `plans/2026-10-08-sophon-se8-worker-nodes.md` D1。
> 其余设计契约（配置驱动、`/detect`、结果回传、帧语义、`systemd` 常驻、精度门）**不变**。

### 1.1 术语（避免歧义）

本规范用词严格区分三台/类机器，后文一律按此含义：

| 术语 | 指代 | 职责 |
| --- | --- | --- |
| **Windows 开发工作站** | 用户当前的 Windows 机器（仓库位于 `D:\project\sentry-safety`） | 代码编辑、Windows 本地运行与测试；不参与 SE8 部署 |
| **SE8 主机（转换/部署主机）** | 算能 SE8 x86 主机 `192.168.0.111`（与旧记录 `192.168.4.116` 同一台） | 运行主服务；装 tpu-mlir（`/home/se8/opt/tpuc`）做模型转换；向节点分发 bmodel |
| **BM1684X 算力节点** | `172.16.140.11/12/13` 三台 | 纯推理 worker：RTSP 解码 + 模型推理 |

> 注意：本规范中的「开发机」一律指 **SE8 主机**（模型转换与主服务所在机器），**不是** Windows 机器。

### 1.2 目标

1. **主服务跑在 SE8 主机（x86，`192.168.0.111`）**；3 个 BM1684X 节点只当**推理 worker**，负责 RTSP 解码与模型推理。模型转换也在 SE8 主机上进行；Windows 开发工作站仅用于代码编辑与本地运行，不参与部署。
2. **worker 的检测行为完全由算法配置驱动**（`config/algorithms.json` + `config/cameras.json` + `config/models.json`），worker 代码中不出现任何 `dtype` / 模型名 / 硬编码参数。
3. 主机侧检测业务逻辑（累加、连续轮数、静态过滤、重叠过滤、冷却、VLM 触发、证据存储、告警推送）**零语义变更**。
4. **Windows 本地运行路径保留不变**。
5. 删除 RK3588 / rknn 相关代码与权重。
6. 模型转换分阶段：**先只转 fire_smoke 一个 bmodel 联调**，通过后再转其他。

### 1.3 非目标

- 不做 worker 负载上报、动态再均衡、故障迁移。**启动时按相机数量静态平均分配一次**即可。
- 不引入 gRPC / MQ / Redis；通信为纯 HTTP/JSON + 共享 token。
- 不改动 VLM、告警、推送、前端等业务逻辑。

### 1.4 关键决策摘要

| 决策 | 结论 |
| --- | --- |
| 部署形态 | 主服务在 x86 主机，3 节点纯推理 worker |
| 解码分工 | worker 端整条「RTSP 解码 + 保最新帧 + 推理」；主机仅按需解 1 路用于预览 |
| 抽帧归属 | **主机编排（pull）**：何时检测由主机决定，worker 按请求对最新帧推理 |
| 帧回传 | 每次 detect 请求，worker 回传它**实际推理的那一帧** JPEG；主机按检测轮把同一类型的多帧累积成**检测序列**（多帧 JPEG + 时间戳 + boxes/conf），VLM 取最后 `MAX_VLM_REVIEW_FRAMES` 帧——序列语义与本地一致 |
| 业务逻辑 | 全部留主机现有代码 |
| 通信 | HTTP/JSON + 共享 token，无 MQ |
| 分配 | 启动时静态平均分配，不重均衡 |
| 帧契约 | worker 回传 raw boxes，relation 规则判定在主机 |
| 代码组织 | A 方案：新增 `backend/remote/` + `worker/`，检测策略加 remote 分支，本地/Windows 路径原样保留 |

---

## 2. 现有代码锚点

改造尽量复用现有接缝，关键位置如下：

- `backend/main_multi.py`
  - `app = FastAPI(...)`（78 行）；`app.include_router(safety_router)` / `include_router(integrations_router)`（94-95 行）。
  - GPU 调度器初始化块（`_gpu_on_result` 回调，456-536 行）是现成的「外部推理结果注入」模板：结果到达后写入 `_latest_results` 并调用 `_handle_standard_detection`。
  - 相机注册：`multi_detector.register_camera(cam_data["camera_id"], detection_types)`（450-454 行）。
- `backend/safety_detection/detector_core.py`
  - `TypeSchedule`（72 行）、`MultiDetector._build_schedule`（452 行）、`register_camera`（473 行）、`mark_externally_managed`（487 行）、`_process_camera`（595 行）、`_get_due_types`（670 行）、`_handle_standard_detection`（713 行）。
  - `_handle_standard_detection` 是检测后处理的**唯一入口**，包含累加、静态/重叠过滤、连续轮数、冷却、VLM 触发、`add_detection_frame`、`trigger_callback` 全流程。remote 结果只要喂给它，其余逻辑天然复用。
  - `_gpu_on_result` 已证明这条注入路径可行。
- `backend/inference_engine.py`
  - `SafetyDetector.detect(frame, detection_types, core_id, camera_id, frame_seq, roi_map)`（421 行）内部为「第一遍逐模型推理 → 第二遍逐算法判定」两段式，需拆分以复用第二遍。
  - `_run_model`（386 行）返回 raw box：`{"xyxy":[x1,y1,x2,y2], "class_id":int, "confidence":float}`；pose 返回模型实例。
  - `_process_yolo_pose`（151 行）依赖 ultralytics 模型实例，无法跨网络。
- `backend/safety_detection/relation_rules.py::evaluate_rule`：relation 规则引擎，保留在主机唯一一份。
- `backend/camera_manager.py`：`get_latest_frame`、`get_frame_seq`（371）、`add_detection_frame`（403）、`get_detection_frames`（431）、`clear_detection_frames`。
- `backend/config.py::apply_camera_globals`（250 行）：把 `cameras.json` 的 `algorithms` 段与注册表默认值合并为 `detection_types`。
- `backend/detection_registry.py::merge_camera_config`（459 行）、`get_defaults`（453 行）。
- 配置：`config/algorithms.json`（每类型含 `models[]`/`rule`/`post_process`/`defaults`）、`config/cameras.json`（相机 + `algorithms` 开关）、`config/models.json`（model_key → 文件 / 后处理 / 类别名）、`config/global.json`。

---

## 3. 总体架构（A 方案）

```
SE8 x86 主机 (192.168.0.111)
  ┌──────────────────────────────────────────────┐
  │ FastAPI 主服务 (main_multi.py)                 │
  │  ├─ MultiDetector / TypeSchedule（业务逻辑不动）│
  │  ├─ 本地 SafetyDetector（Windows/本地路径保留） │
  │  └─ backend/remote/                            │
  │       ├─ remote_manager  分配 / 健康 / 生命周期 │
  │       ├─ worker_client   主机→worker HTTP 调用  │
  │       ├─ remote_detector 检测接口适配（pull）    │
  │       └─ remote_api      /api/worker/* 回传端点  │
  └───────────────┬──────────────────────────────┘
                  │ HTTP/JSON + token
     ┌────────────┼────────────┐
     ▼            ▼            ▼
  BM1684X      BM1684X      BM1684X
  172.16.140.11 .12          .13
  ┌───────────────────────────────────┐
  │ worker/agent.py（常驻，systemd）   │
  │  ├─ 按 TaskSpec 维护解码器（保最新帧）│
  │  ├─ BM1684X 推理（ctypes libbmrt）  │
  │  ├─ YOLO 后处理(NMS) / pose 解码    │
  │  └─ 回传 raw boxes + 该帧 JPEG      │
  └───────────────────────────────────┘
```

设计原则：

1. worker 是**无状态哑终端**：只做「解码保最新帧 + 请求即推理 + 回传」。
2. 主机是**唯一大脑**：所有时序与业务判定都在主机；worker 不持有 interval/冷却/连续轮数等状态。
3. 配置驱动：主机把 `TaskSpec` 下发给 worker，worker 代码零硬编码类型与模型。

---

## 4. 组件设计

### 4.1 主机侧 `backend/remote/`

新增包，职责单一、可独立测试：

- `remote_manager.py`：`RemoteManager`
  - 读 `config/workers.json` 得到节点列表。
  - 启动时把启用相机按数量**静态平均分配**到各节点，生成 `{camera_id: worker_id}` 映射。
  - 通过 `worker_client` 下发 `TaskSpec`，维护节点健康状态（心跳 / 离线）。
  - 生命周期方法：`start()` / `stop()` / `reload()`（配置热更新时增量重下发）。
  - 暴露 `is_remote(camera_id)`、`get_worker(camera_id)`、`assigned_cameras()`。
- `worker_client.py`：`WorkerClient`
  - `push_task(spec)`（下发/更新 TaskSpec）
  - `detect(camera_id, types, request_id, timeout)`（请求推理，返回 `DetectResult`）
  - `health()`（心跳探测）
  - 纯 `requests` / `httpx` + 共享 token，带重试与超时。
- `remote_detector.py`：`RemoteDetector`（适配器）
  - 对 `MultiDetector` 提供与 `SafetyDetector.detect` 语义一致的调用入口，但走网络。
  - 负责在主机侧对 worker 回传的 raw boxes 运行**第二遍判定**（relation / pose）—— 复用拆出的 `_judge`。
  - 维护 in-flight 守卫（见 §6）。
- `remote_api.py`：`APIRouter`
  - `POST /api/worker/result`：接收 worker 逐帧结果（token 校验、幂等）。
  - `POST /api/worker/heartbeat`：接收心跳。
  - 结果落地后经回调注入 `MultiDetector._handle_standard_detection`（复用 `_gpu_on_result` 模式）。
- 配置 `config/workers.json`（新增）：
  ```json
  {
    "shared_token": "change-me",
    "request_timeout_ms": 3000,
    "heartbeat_interval_s": 10,
    "nodes": [
      {"id": "node1", "name": "BM1684X-1", "base_url": "http://172.16.140.11:8700", "enabled": true},
      {"id": "node2", "name": "BM1684X-2", "base_url": "http://172.16.140.12:8700", "enabled": true},
      {"id": "node3", "name": "BM1684X-3", "base_url": "http://172.16.140.13:8700", "enabled": true}
    ]
  }
  ```
  注：该文件含 token，勿提交公开仓库；参考现有 `config` 的 `.gitignore` 策略或在示例中使用占位符。

### 4.2 节点侧 `worker/`

新增目录（随仓库部署到节点），关键文件：

- `worker/agent.py`：常驻服务（FastAPI 或轻量 HTTP server）
  - `POST /task`：接收/更新 `TaskSpec`；启动或重启对应解码器。
  - `POST /detect`：对指定相机的指定类型，对**最新帧**执行推理，返回 `DetectResult`。
  - `POST /shutdown`（可选）：优雅停止某相机。
  - `GET /health`：返回节点与已加载模型状态。
- `worker/decoder.py`：基于 `sophon-ffmpeg` / OpenCV 的 RTSP 解码器，持续拉流只保最新帧（环形缓冲 size=1），带断流重连。
- `worker/bmrt_runner.py`：**ctypes 直连 `libbmrt`** 的推理会话（每个 bmodel 一个 device handle：`bm_dev_request` → `bmrt_tensor` → `bm_memcpy_s2d` → `bmrt_launch_tensor_ex` → `bm_thread_sync` → `bm_memcpy_d2s`）；不使用 `sophon-sail`。
- `worker/detect.py` / `preprocess.py` / `postprocess.py`：组装单次检测（预处理 → bmrt 推理 → numpy 向量化解码 + NMS），同帧同 bmodel 只推理一次。pose 解码属阶段二，尚未实现。
  - 预处理/后处理必须与主机 `SafetyDetector` 的 `.pt` 推理结果对齐（见 §5.5 精度门）。
- `worker/bmodel_store.py`：按 `model_key` 管理本地 bmodel 目录（默认 `<worker_root>/bmodel`），校验缺失并上报。
- `worker/config.py`：worker 侧运行参数（监听端口、token、bmodel 目录、解码缓冲）。
- `worker/requirements.txt` / 运行环境：仅需 `numpy` + `sophon-opencv`（`PYTHONPATH=/opt/sophon/sophon-opencv_0.12.0/opencv-python`）+ 标准库；**不需要 `sophon-sail`**。

worker 依赖环境：节点**无外网**（已实测），因此**不安装任何第三方推理库**——直接用系统自带 `libsophon-0.5.1` 的 `libbmrt.so` / `libbmlib.so`（ctypes 调用）。详见 §13.1 决策 3。

---

## 5. 配置驱动契约（核心）

worker 的一切检测行为来自主机下发的 `TaskSpec`，worker 代码不出现任何 `dtype` / 模型名。

### 5.1 TaskSpec（主机 → worker，注册/热更新时下发）

```json
{
  "camera_id": "34020000001320000004",
  "source": "rtsp://...",
  "source_type": "auto",
  "decode": {"fps": 15, "width": null, "height": null},
  "types": {
    "fire": {
      "post_process": "yolo_relation",
      "models": [
        {"model_key": "yolo11s_v4_std",
         "bmodel": "fire_smoke_bm1684x_int8.bmodel",
         "conf_floor": 0.5,
         "classes": [2]}
      ],
      "roi": null,
      "roi_invert": false
    }
  }
}
```

字段来源与派生规则：

- `source` / `source_type` / `decode.*`：`cameras.json` + `global.json`（经 `apply_camera_globals`）。
- `types`：仅包含该相机在 `cameras.json.algorithms` 中 `enabled=true` 的类型。仅当该相机**所有** `enabled` 类型的**全部**模型都已转换 bmodel 时才整机下发 remote；任一类型（或该类型的任一模型）缺 bmodel 则整机保留主机本地路径（相机级 + 类型级原子性，详见 §13.1 决策 4）。
- `post_process`：`algorithms.json[dtype].post_process`。
- `models[].model_key`：`algorithms.json[dtype].models[].model_key`。
- `models[].bmodel`：由**新增的 `config/bmodels.json`** 解析（`model_key` → 芯片 → `{file, quant, input_size}`），缺省按命名约定 `weights/bmodel/<model_key>_bm1684x_<quant>.bmodel` 推导；缺条目表示该模型尚未转换，remote 不可用。详见 §13.1 决策 1。
- `models[].conf_floor`：与 `SafetyDetector._conf_floor` 同源——模型级 `model_confidence` 与 rule 条件侧 `conf` 的最小值。
- `models[].classes`：该模型在此 dtype 的 rule 条件中被引用的类别并集（无 rule 时留空表示不过滤），供 worker 提前裁剪框。
- `roi` / `roi_invert`：注册表 `merge_camera_config` 后的相机级配置。

### 5.2 DetectRequest（主机 → worker，按节奏触发）

```json
{"camera_id": "...", "types": ["fire", "smoke"], "request_id": "uuid", "ts": 1730000000.0}
```

### 5.3 DetectResult（worker → 主机，回传）

```json
{
  "camera_id": "...",
  "request_id": "uuid",
  "frame_ts": 1730000000.0,
  "frame_size": [1920, 1080],
  "frame_jpeg_b64": "...",
  "roi_applied": true,
  "types": {
    "fire": {
      "raw_by_model": {
        "yolo11s_v4_std": [
          {"xyxy": [x1, y1, x2, y2], "class_id": 2, "confidence": 0.83}
        ]
      }
    }
  }
}
```

- `raw_by_model` 的 box 结构与主机 `_run_model` 输出一致（`xyxy`/`class_id`/`confidence`），可直接喂给 `_judge`。
- `frame_jpeg_b64`：worker **实际推理的那一帧**，主机解码后作为 `frame` 传给 `_handle_standard_detection`（静态过滤裁剪、证据帧、VLM 帧全部以它为准）。

### 5.4 检测序列如何组装（一请求一帧 → 多帧序列）

- pull 模式下「一请求一帧」：主机对某类型每个采样时点发一次 detect，worker 回该帧 JPEG + raw boxes。
- 主机按本地同样的顺序逐帧喂给 `_handle_standard_detection`：命中帧经 `add_detection_frame` 进入该类型的**检测序列**，缓存上限 `verification_frame_count * consecutive_required`。
- 一轮 = `verification_frame_count` 个采样帧（帧间隔 `verification_frame_interval`）；达标后进入下一轮，跨轮累积到 `consecutive_required`。
- 触发告警时 `get_detection_frames` 返回完整序列；VLM 复核取最后 `MAX_VLM_REVIEW_FRAMES` 帧。**该序列语义与本地模式完全一致**。
- 为什么不一次回一整轮多帧：本地在任一采样帧未命中时会 `_reset_detection_progress` 立即终止本轮采样；而 relation 规则判定在主机，worker 无法预知命中。若 worker 盲采 N 帧打包回传，遇到「第 1 帧未命中、第 2 帧命中」时主机会把第 2 帧误判为新一轮首帧，破坏 `consecutive_required` 语义。故必须一请求一帧。
- `roi_applied`：worker 已在推理前按 ROI 过滤目标框；主机不再二次过滤（复用现有 `roi_applied` 短路逻辑）。
- pose 类型（如 `sleep`）：worker 无法跨网络传模型实例，改为 worker 侧完成姿态解码，回传 `pose_subjects`（`box`/`score`/`sleep_confidence`/`posture`/`keypoints`/`sleeping`）；主机侧由 `pose_result_from_subjects` 包装成标准 result。

### 5.5 精度门

转换与联调阶段，用固定测试图对比：worker(bmodel) 的 raw boxes vs 主机 `.pt`（ultralytics）结果，要求在类别与框位置上一致（IoU/坐标误差在阈值内）。此门用于验证预处理 / 后处理 / 量化配置正确。fire_smoke 通过后再转其他模型。

---

## 6. 检测编排与并发（主机编排 pull）

主机的 `MultiDetector` 策略循环继续按现有节奏运行，仅新增 remote 分支：

- 远程相机由 `remote_manager.is_remote(camera_id)` 识别，`_process_camera` 对它们走独立分支，因此**不调用 `mark_externally_managed`**：该机制会让 `_get_due_types` 直接跳过被标记的类型（见 `detector_core.py` 的 `_get_due_types`），而 remote 分支恰恰需要这些到期类型来触发远程派发。GPU scheduler 之所以能用它，是因为它自带 `due_checker=multi_detector.is_type_due`（不跳外部托管）；remote 侧不需要这条机制。
- `_process_camera(camera_id, core_id)` 增加 remote 分支：若 `remote_manager.is_remote(camera_id)`，则跳过本地取帧，改走 `_process_remote_camera`：
  1. `now = time.time()`；`due_types = _get_due_types(camera_id, now)`（沿用现有间隔 / 采样 / 冷却判定）。
  2. 对每个到期类型，若该 `(camera_id, dtype)` 无 in-flight 请求，则异步派发 `worker_client.detect(...)`；**不阻塞**策略循环。
  3. 请求结果回到 `remote_api` 后，主机解码 `frame_jpeg_b64` → `np.ndarray`，重建 `raw_by_model`，调用拆出的 `_judge` 得到每类型 result，再对每个 dtype 调用 `_handle_standard_detection(camera_id, dtype, frame, result, schedule, now=now)`。
- **in-flight 守卫**：以 `(camera_id, dtype)` 为键维护 `in_flight` 集合 + 超时（`request_timeout_ms`），替代本地模式依赖的 `last_sample_seq` 去重，防止重复/堆积请求。
- **超时/失败**：视为该类型本轮未命中（`{"detected": False}`），走 `_handle_standard_detection` 的正常重置路径，不产生告警。

并发规模核算：约 90 路、每路每 10s 一次、每轮抽 2 帧（`verification_frame_count=2`, `verification_frame_interval=1s`），全系统约 18 次 detect 请求/秒，均摊每节点 ~6 次/秒；回传 JPEG 约 1.8MB/s。千兆局域网与 BM1684X 算力均绰绰有余。

主机预览：仅对当前选中相机解 1 路（沿用 2026-07-04 按需解码设计），与 worker 检测解耦。

---

## 7. 数据流时序

1. 启动：`RemoteManager.start()` 读 `workers.json` → 统计启用相机 → 静态平均分配到节点 → 逐相机生成 `TaskSpec` 并 `POST /task`。
2. worker：为每个相机建立解码器，保持最新帧；加载 `TaskSpec` 引用的 bmodel。
3. 周期：主机策略循环判定 dtype 到期且不在冷却 → 派发 `POST /detect`（带 in-flight 守卫）。
4. worker：取最新帧 → 预处理 → BM1684X 推理 → YOLO 后处理(NMS)/pose 解码 → 回传 raw boxes + 该帧 JPEG。
5. 主机：`POST /api/worker/result` 落地 → 解码帧 → 复用 `_judge` 判定 → `_handle_standard_detection`（累计/过滤/冷却/证据/VLM/告警）。
6. 心跳：worker 周期 `POST /api/worker/heartbeat`；主机据此更新节点健康。
7. 配置热更新（`cameras.json`/`algorithms.json`/`models.json` 变更）：`RemoteManager.reload()` 重新分配并增量下发受影响的 `TaskSpec`。

---

## 8. 模型转换与部署

- 转换环境：主机 venv `/home/se8/opt/tpuc`（`tpu_mlir[onnx]==1.7` + `flatbuffers`）。运行前必须 `source /home/se8/opt/tpuc/bin/activate`。
- 流程：`.pt` → ONNX（ultralytics export）→ `model_transform` → 校准表（INT8 必需）→ `model_deploy --chip bm1684x` → `.bmodel`。
- 命名约定：`weights/bmodel/<model_key>_bm1684x_<quant>.bmodel`（如 `fire_smoke_bm1684x_int8.bmodel`）。
- 阶段一仅转 `fire_smoke` 联调；通过精度门（§5.5）后批量转换其余模型。
- 部署：`config/bmodels.json` 记录 `model_key` → bmodel 文件名（按芯片/量化）；主机把 `weights/bmodel/*.bmodel` 用 `bmsec pf <id> <local> <remote>` 一次性上传到各节点 bmodel 目录；每次 `detect` 不传权重。

---

## 9. 部署与启动

- worker：`worker/` 推到节点；用 **`systemd` 常驻**（`/etc/systemd/system/sentry-worker.service`：开机自启、崩溃自动重启、journald 日志，`User=root`、`LimitNOFILE=65535`），监听固定端口（默认 8700），token 与主机一致。`nohup` 仅临时调试用。部署脚本 `scripts/deploy_worker.py`（打包 `scripts/pack_worker_bundle.py`）。
- 主机：主服务正常启动；`config/workers.json` 启用 remote 模式。未配置/未启用时行为与现状一致（纯本地 / Windows）。
- 灰度：可先只把 1 台节点 + 1 路相机（fire/smoke）接入，验证后再全量。

---

## 10. 错误处理与容错

- worker 掉线 / 健康检查失败：`RemoteManager` 标记节点 `offline`，其名下相机暂停检测并记录日志；**不做迁移/再均衡**（非目标）。
- 请求超时 / 回传丢失：worker 侧对 `POST /api/worker/result` 指数退避重试；主机以 `request_id` 幂等去重。
- 解码断流：worker 自动重连；重连期间 `detect` 返回最近有效帧或标记不可用。
- bmodel 缺失 / 加载失败：worker `GET /health` 上报；主机日志告警，该类型按未命中处理。
- 鉴权失败 / token 不匹配：拒绝并计数，便于排查。

---

## 11. 测试策略

- 单元测试（主机，Windows 可跑）：
  - `TaskSpec` 派生：给定 `algorithms.json`/`cameras.json`/`models.json` 得到期望 spec（含 post_process、conf_floor、classes、roi）。
  - `DetectResult` 解析 + `raw_by_model` → `_judge` 结果正确性。
  - in-flight 守卫 / 超时行为。
  - 静态分配算法（相机数均摊）。
  - remote 结果注入后 `_handle_standard_detection` 行为与本地路径一致（用假 worker / 直接构造 result）。
- 集成测试：假 worker HTTP stub（返回构造好的 boxes + JPEG），验证主机端到端告警链路。
- 真机验收：1 路 fire_smoke 在 1 台 BM1684X 上跑通，含精度门比对、告警触发、VLM 帧一致性。
- 回归：现有测试全绿，尤其 Windows 本地检测路径不变。

---

## 12. 迁移与清理

- 删除 RK3588/rknn：`inference_engine.py` 的 rknn 分支与 `_postprocess_rknn`、`CorePinnedStrategy` 绑核逻辑、`weights/yolov8n.rknn`。
- 拆分 `requirements.txt`：主服务依赖与 `worker/requirements.txt`（节点侧）分开。
- `.env` / 配置清理：移除 `DETECTION_DEVICE=npu` 等 RK3588 专用项。
- 文档更新：README、部署说明补充 SE8 架构与启动步骤。
- **Windows 路径不改**：本地推理与现有测试保持原样。

---

## 13. 已定决策与剩余风险

### 13.1 已定决策

**1. bmodel 元数据放新增的 `config/bmodels.json`，不放 `models.json`。**

理由：`models.json` 由模型管理 UI/API 全量维护——`backend/model_registry.py` 的 `add_model` / `update_model` / `delete_model` / `replace_model_file` 都会 `_save()` 重写整个文件，自定义字段有被 UI 操作覆盖或丢失的风险；且 bmodel 是「按芯片/量化的部署产物」，与模型语义（`class_names` / `post_process`）分离更清晰。

结构（`model_key` → 芯片 → 产物）：

```json
{
  "yolo11s_v4_std": {
    "bm1684x": {"file": "yolo11s_v4_std_bm1684x_int8.bmodel", "quant": "int8", "input_size": [640, 640]}
  },
  "cigarette": {
    "bm1684x": {"file": "cigarette_bm1684x_fp16.bmodel", "quant": "fp16", "input_size": [640, 640]}
  }
}
```

- 二级 key 为芯片标识（当前恒为 `bm1684x`，便于将来扩展 bm1688）。
- 缺条目 = 该模型尚未转换：主机告警并让该类型在 remote 侧不可用（按未命中处理），不影响本地/Windows。
- 该文件为部署映射，不含密钥，可提交仓库。

**2. worker 常驻用 `systemd`。**

开机自启、崩溃自动重启、journald 统一日志、可加资源/权限约束，符合无人值守现场。`nohup` 仅用于临时调试。每个节点一个 unit（如 `sentry-worker.service`），`ExecStart` 指向 `worker/agent.py`，`Restart=always`。

**3. ~~`sophon-sail` 采用离线安装~~ → 实际改为「不装 `sophon-sail`，ctypes 直连 `libbmrt`」。**

> **已实施（2026-10-08）**：真机 spike 证明 `libbmrt.so.1.0` + `libbmlib.so` 用 ctypes 即可完成
> bmodel 加载与推理（结构体布局用 `ctypes.sizeof` 自检，`bmrt_launch_tensor_ex` 后必须
> `bm_thread_sync`）。因此**放弃安装 `sophon-sail`**，节点侧零第三方依赖，离线问题自然消失。
> 证据：`docs/superpowers/notes/2026-10-08-bmrt-spike.md`；实现：`worker/bmrt_runner.py`。
> 下文的离线安装路线**仅作历史记录/备选**（若将来确需 sail 的能力，如 bmcv 图像加速）。

节点侧实测证据：

- 网络：`pypi.org` / `pypi.tuna.tsinghua.edu.cn` / `pypi.sophgo.com` / `developer.sophgo.com` 从节点均不可达（curl 返回 000）；节点上也**没有** `libsail` 或 sail 源码/whl。
- 环境：aarch64、Ubuntu 20.04、Python 3.8.2、pip 20.0.2、numpy 1.24.4；构建工具 `cmake` / `gcc` / `g++` / `make` 与 `python3.8` 头文件（`/usr/include/python3.8/Python.h`）**齐全**，仅缺 `patchelf`。
- 官方 SoC 安装文档本身要求「板端编译」（cmake + gcc + patchelf），与本机条件基本吻合。

路线：

1. **在主机（有外网，`developer.sophgo.com` / 清华源 / `dfss` 与 Sophgo 文件服务器均可达）取得 `sophon-sail` 包**：优先 aarch64/py38 预编译 wheel；无则取官方源码包。
2. 用 `bmsec pf <id> <localFile> <remoteFile>` 上传到节点。
3. 节点本地安装：`pip3 install --no-index <whl>`；若只有源码包则在节点按官方板端流程编译。
4. `patchelf` 缺失：上传离线 deb 补装，或以 `LD_LIBRARY_PATH` 指向 `/opt/sophon/libsophon-current/lib` 绕开 rpath。
5. **禁止**依赖节点在线 apt/pip（无外网）。

**4. pose（`sleep`）分阶段，并备好 CPU 回退。**

- 阶段一：只做 relation 类型（fire/smoke）联调，pose 不碰。
- 阶段二：在 worker 端移植 pose 解码（worker 侧完成关键点/睡姿判定，回传 `pose_subjects`），用精度门（§5.5）与原 `.pt` 结果比对。
- 回退方案：若 BM1684X pose 不一致或不可行，**sleep 改由主机 CPU 跑**（ultralytics pose 在 x86 上跑；sleep 路数少、默认 `interval=30s`，负载可忽略），**复用现有本地路径、零新代码**。
- **相机级 + 类型级原子性（remote 路由）**：某相机仅当**所有** `enabled` 检测类型的**全部**模型都已转换 bmodel 时才整机走 remote；只要有一个 enabled 类型缺 bmodel（如阶段一的 `sleep`/pose），或某类型的多个模型里有一个缺 bmodel（如 relation 类型的 left/right 两个模型），**整机保留主机本地路径**并记录告警——绝不下发只跑一半模型的类型，以免被判为无目标而漏检。这样未转换类型既不会被静默丢弃，也不会与已转换类型（如 `fire`）打包进同一请求而拖垮它；阶段一 fire+sleep 混合相机因此整机走本地，直到阶段二 pose 转换完成，§13.1-4 的 sleep CPU 回退也正通过该机制在混合相机上自然生效。实现见 `backend/remote/remote_manager.py` `start()` 与 `backend/remote/task_spec.py` `build_task_spec()`。

**5. 帧契约与「检测序列」语义（VLM 帧 = 证据帧）。**

澄清 §1.4「帧回传」一行的落地语义，避免「worker 只回一帧」被误读为 VLM 只拿单帧：

- worker 每次 `/detect` 只回传**它实际推理的那一帧**：`worker/detect.py` 用**同一个 `frame` 数组**做 `preprocess`+`infer` 与 JPEG 编码（不裁剪、不缩放），以 `frame_jpeg_b64` 回传。
- 主机把同一类型**连续多轮**的实际推理帧累积成**检测序列**（`camera_manager.detection_frames`，`maxlen = verification_frame_count x consecutive_required`，元素为 `(timestamp, jpeg_bytes)`）。
- 触发告警时 `result["detection_frames"]` 即该序列；**VLM 取 `seq[-MAX_VLM_REVIEW_FRAMES:]`（默认最后 5 帧）**——多帧检测下 VLM 得到的是**多帧序列**而非单帧；落盘证据帧（`frame_00X.jpg`）与 VLM 帧是**同一批 bytes**，逐字节一致。
- `snapshot` 为触发轮次那一帧的标注图，与序列同源。
- 本地路径与 remote 路径共用 `_handle_standard_detection`，故 Windows 本地与 SE8 remote 语义完全一致。回归由 `tests/test_remote_detector.py::test_vlm_multiframe_sequence_matches_evidence_frames` 固定。

### 13.2 剩余风险

- ~~约 90 路解码并发在 3 个 BM1684X 上的实际上限~~ → **已真机压测**：单节点 ~37 次/s（p50 ~32 ms、推理 10 ms、向量化后处理 0.1 ms），3 节点 ≈110/s；90 路需求 18–54/s，占用 16–49%。6 路相机 / 3 节点真实联调 290 s 零错误。见 `notes/2026-10-08-perf-tuning.md`、`notes/2026-10-08-multinode-scale.md`。**仍待现场以真实 RTSP 相机与真实路数复核**。
- ~~`sophon-sail` 预编译 wheel 是否存在~~ → **已消解**：不装 sail，改 ctypes 直连 `libbmrt`（§13.1 决策 3）。
- 需确保 worker 回传帧的 JPEG 质量参数（`frame_quality`）与本地一致，以免静态过滤裁剪误判。
