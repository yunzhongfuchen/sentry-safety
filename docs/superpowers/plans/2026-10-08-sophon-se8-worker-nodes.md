# Plan 2 — BM1684X worker 节点侧（推理服务 + 部署）

> 目标：让 3 台 BM1684X 节点以**纯推理 worker**身份接入主机（Plan 1 已完成主机侧）。
> 本计划完成后：主机 `workers.json` 打开后，节点能接收 TaskSpec、解码自己那几路、
> 按请求推理并把「实际推理的那一帧 + raw boxes」回传主机。

Spec: `docs/superpowers/specs/2026-10-08-sophon-se8-deployment-design.md`
前置：Plan 1（`docs/superpowers/plans/2026-10-08-sophon-se8-host-remote-layer.md`）已完成并评审通过。

## 0. 现场勘查结论（2026-10-08 实测，作为本计划的事实基础）

主机（开发机）`se8@192.168.0.111`：
- x86_64 / 16 核 / 62G / 1.8T；Python 3.10.12；`bmsec` 在 `/usr/bin/bmsec`（`/opt/sophon/bmsec`）。
- 外网可达（pypi / github 均 200）；tpu-mlir venv 在 `~/opt/tpuc`（1.4G，含 onnx/onnxruntime/onnxsim/opencv）。
- 无 torch（pt→onnx 在 Windows 或主机另装 ultralytics 均可）。
- 无 `dfss` 命令。

节点（`bmsec ssh 1`；hostname `AH0001-1`，3 台同构，172.16.140.11/12/13）：
- Ubuntu 20.04 / aarch64 / 8 核 / 内核 5.4.217-bm1684；Python 3.8.2、pip 20.0.2、numpy 1.24.4。
- **有** `/opt/sophon/libsophon-0.5.1`（`current` 软链）：`lib/libbmrt.so.1.0`、`libbmlib.so`、`libbmcv.so`、
  `include/{bmruntime.h,bmruntime_interface.h,bmruntime_cpp.h,bmrt_arch_info.h}`；TPU 设备节点 `/dev/bm-tpu0`。
- **有** sophon-opencv 0.12.0：`PYTHONPATH=/opt/sophon/sophon-opencv_0.12.0/opencv-python` 下
  `import cv2` → 4.1.0，videoio 后端含 FFMPEG/GStreamer（可解 RTSP）。
- `/etc/ld.so.conf.d` 已包含 sophon 三个 lib 路径（运行时无需额外 LD_LIBRARY_PATH）。
- **无** `sophon-sail`（PyPI 无此包；节点无外网；源码构建需 pybind11 + patchelf，均缺）。
- 有 `cmake/gcc/g++/make`、`python3.8` 头文件；**无** `patchelf`。
- 节点侧无外网（pypi/github 不可达），只能由主机 `bmsec pf` 推文件。

## 1. 设计决策（本计划锁定，实现不得偏离，除非有实测证据）

- **D1 不用 sophon-sail，改用 ctypes 直连 libbmrt。**
  理由：节点离线、sail 不在 PyPI、源码构建有版本矩阵与 pybind11/patchelf 缺口，而 `libbmrt` 0.5.1 现成可用。
  代价：需要自己封装 device/tensor 生命周期与量化输入；用 Task 0 的 spike 先证伪/证实，再规模化。
- **D2 HTTP 服务用标准库 `http.server.ThreadingHTTPServer`**，不引入 Flask/FastAPI。
  理由：节点离线零新依赖；Flask 3.0.3 虽在，但裝饰器/WSGI 依赖链对离线升级是负担。端点：
  `POST /task`（下发 TaskSpec）、`POST /detect`（**快速 ack**）、`GET /health`、`POST /heartbeat`。
  Token 走 `X-Worker-Token`（与主机 `ResultSink` 读取的头名一致），比较用 `hmac.compare_digest`。
- **D3 结果回传契约（对应主机 `remote_detector._run_detect` 的语义，即 W1）**：
  `/detect` 收到请求后**立即 200 ack**，随后 worker 自己 `POST {host_url}/api/worker/result`（带 token）回传结果。
  主机在 ack 成功后不再看 HTTP 响应体，只等 sink。因此 worker **必须**可靠回传；主机在
  `request_timeout_ms` 后仍会清 pending（`on_error`）→ worker 需限时推理并按 `ts` 丢弃过期请求。
  配置：`worker.json` 提供 `host_url` 与 `token`（节点侧静态配置；TaskSpec 不含回调地址）。
- **D4 解码用 sophon-opencv（cv2.VideoCapture）**，每相机一个采集线程 + `latest_frame` + `frame_seq`，
  断流自动重连（指数退避）。解码在节点侧完成（主机只解 VLM/证据所需的一路）。
- **D5 预处理/后处理必须与主机现状语义逐一对齐**（否则 relation 判定会漂）：
  预处理 `cv2.resize(frame, (640,640))` + `BGR→RGB` + float32 NCHW（量化输入按 bmodel 的输入 dtype/scale）；
  后处理复刻 `inference_engine._postprocess_rknn` 的坐标映射（`/640 * orig_w/orig_h`）、按类 NMS(0.45)，
  输出 `{"xyxy":[int,int,int,int], "class_id":int, "confidence":float}`，按 `model_key` 分组为 `raw_by_model`。
  **不做 letterbox**，除非 Plan 3 精度门证明必须（届时两边同时改，保持 parity）。
- **D6 worker 零硬编码**：只认 TaskSpec 的 `types[].models[]`（`bmodel`/`conf_floor`/`classes`/`post_process`）与
  `decode`；不做任何按类型名的分支（`fire`/`sleep` 与 worker 无关）。
- **D7 常驻用 systemd**：`sentry-worker.service`，`Restart=always`，`WorkingDirectory=/opt/sentry-worker`，
  配置 `/etc/sentry-worker/worker.json`，TaskSpec 持久化 `/etc/sentry-worker/tasks/*.json`（重启后自恢复）。
- **D8 部署脚本 `scripts/deploy_worker.py`（在主机上运行）**：打包 → `bmsec pf` 上传 → 远端解包/安装 unit → 重启 → 健康检查。
  `bmsec pf` 的确切语法与目标路径由 **Task 0** 实测确定（`bmsec` 的 `--help` 不可用，只能试）。
- **D9 帧回传**：只回传 worker **实际推理的那一帧**（同一次推理用的 BGR 帧 `imencode('.jpg', frame, quality)`），
  保证主机侧证据帧/VLM 帧与检测帧一致。

## 2. 任务清单

### Task 0（门槛/spike）：打通 bmrt + bmsec pf
**目的**：在写任何生产代码前，先拿到两条硬证据。
- (a) `bmsec pf` 能把文件推到节点某个路径（实测命令与目标路径，写成 `deploy/README.md` 片段）。
- (b) 节点上能用 ctypes 载入一个 bmodel 并成功推理一次。

做法：主机侧下载/取一个 BM1684X 预编译 bmodel 作为探针（优先 `sophon-demo` 里现成的 yolov8s_bm1684x 系列；
其次 tpu-mlir 自带 sample），`bmsec pf` 推到 `/tmp/`，在节点上用 ~60 行 ctypes 脚本
（`bm_dev_request`/`bmrt_create`/`bmrt_load_bmodel`/`bmrt_get_input_tensor_shape`/`bmrt_launch_data`/
`bmrt_get_output_tensor`/`bmrt_free_tensor）跑通并打印输出形状。
**产出**：`docs/superpowers/notes/2026-10-08-bmrt-spike.md`（命令、API 序列、输出形状、坑）。
**若 (b) 失败**（如 API 签名不符/驱动不兼容）：立即停下汇报，改走「节点侧源码构建 sophon-sail」备选，不要硬推。

### Task 1：`worker/bmrt_runner.py`（ctypes 封装）
接口：
- `BmrtRunner(bmodel_path)`：加载并缓存；`input_shapes` / `input_dtypes`；
- `infer(nchw_or_nhwc) -> dict[name, np.ndarray]`；`close()`。
要求：设备/网络句柄 RAII；线程安全（一模型一锁）；错误抛异常不静默；不 import cv2。
测试：Windows 上对「无 libbmrt」路径给出清晰异常（skip 标记）；节点上跑 `tests/worker/test_bmrt_runner_node.py`。

### Task 2：`worker/preprocess.py` + `worker/postprocess.py`
- `preprocess(frame_bgr, input_size, input_dtype) -> np.ndarray`（D5 语义）。
- `decode_yolo(outputs, orig_shape, conf_floor, classes_filter) -> List[box]`（D5 语义，复刻 `_postprocess_rknn` + 现有 NMS）。
- `group_raw_by_model(per_model_boxes) -> {model_key: [box]}`。
测试：Windows 纯 numpy 单测——构造 `(1,84,8400)` 假输出，断言与 `SafetyDetector._postprocess_rknn` 输出**逐框一致**（同一输入、同一阈值）。

### Task 3：`worker/taskspec.py` + `/task` 端点
- 校验字段（camera_id/source/decode/types.models[bmodel,conf_floor,classes,post_process]），落盘，返回 200/400。
- 记录 `types` 为「本相机可用类型集」，`/detect` 只处理交集（与主机 §13.1-4 原子性呼应）。
测试：非法 spec 拒绝；重复下发覆盖且不残留旧类型。

### Task 4：`worker/capture.py`
- `CameraCapture(source, decode_cfg)`：线程 + `latest()` + `seq()`；RTSP 断流退避重连；`stop()`。
测试：用本地 mp4 文件（`tests/data/`）验证 latest/seq 单调递增与重连路径（monkeypatch VideoCapture）。

### Task 5：`worker/detect.py`
- `run_detect(request) -> payload`：`rid`/`camera_id`/`types` → 取帧 → 逐模型（去重，同帧同模型只跑一次）→ raw_by_model →
  `frame_jpeg_b64`（推理那一帧）→ `{"request_id","camera_id","types":{dtype:{"raw_by_model":{...}}},"frame_jpeg_b64","roi_applied":false}`。
- 未知/未下发类型 → 该类型返回空结果并记 warning（绝不整体失败）。
测试：Windows 单测（fake runner + fake capture）断言 payload 形状与主机 `result.rebuild_raw_by_path` 兼容。

### Task 6：`worker/agent.py`（HTTP 服务）
- 端点与 token 见 D2；`/detect` 快速 ack 后 `submit` 到线程池执行 Task 5 并回传（超时/重试 1 次，失败记日志）。
- 单进程；并发上限 `max_concurrency`（默认 4）；请求按 `ts` 丢弃超过 `max_request_age_s`（默认 5s）的陈旧请求。
测试：Windows 上起服务打桩（dummy detect）验证 ack 时序、token 401、health 200。

### Task 7：systemd + 配置样例
- `deploy/sentry-worker.service`、`worker/worker.example.json`（`port/token/host_url/max_concurrency/log_path`）。
- `worker/README.md`：装/启/查日志/排障。

### Task 8：部署脚本 + 主机侧端到端冒烟
- `scripts/deploy_worker.py`（主机跑）：`--node 1..3`，推 tar、装 unit、重启、`GET /health` 校验、打印版本。
- 冒烟：主机 `config/workers.json` 指向 3 节点并 `enabled=true`，起主机服务，`push_task` 一路**测试源**（本地 mp4/RTSP），
  确认主机日志出现 remote 分支、节点收到 `/detect`、`/api/worker/result` 回传、主机产生检测结果（含证据帧）。
测试：`tests/test_deploy_worker_dryrun.py`（Windows 上 dry-run：只校验打包清单与 unit 渲染）。

### Task 9：运维与文档
- `docs/superpowers/notes/2026-10-08-se8-node-ops.md`：节点侧运维手册（日志、重启、升级、常见故障）。
- 更新 spec §4/§9，把「不用 sail、ctypes bmrt」的决策与理由写回设计文档。

## 3. 验收（Plan 2 Done 的定义）
1. 3 台节点都装上 worker 并由 systemd 常驻，`/health` 正常。
2. 主机打开 remote 后，至少一路相机走 remote 分支并产出**与本地路径同构**的检测结果。
3. 节点日志可自证：收到 spec、解码、推理耗时、回传成功。
4. 全部 Windows 离线单测绿；节点侧集成脚本可复现。

## 4. 风险与备选
- bmrt ctypes 签名/量化输入不匹配 → Task 0 先证；失败则改 sail 源码构建路线（需上传 pybind11 + patchelf + sail 源码）。
- 节点 RTSP 解码并发上限 → Plan 3 Task 8 压测；必要时降低 node 侧并发或改由主机旁路。
- 精度：D5 不做 letterbox 可能与 bmodel 训练/导出假设不一致 → Plan 3 精度门裁决。
