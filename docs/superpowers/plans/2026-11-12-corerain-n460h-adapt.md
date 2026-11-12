# 鲲云 N460H 加速卡适配方案

> 分支：`feat/corerain-n460h-adapt`（基于 `feat/detection-frames` @ 554c4fc）
> 目标：在鲲云 N460H 加速卡服务器上跑通 sentry-safety，**不影响**既有 Windows / 算能 BM1684X 路径。

## 1. 目标机与现状

| 项目 | 现状 |
|------|------|
| 主机 | `192.168.0.7`（`enp61s0f0`，DHCP，网关 `192.168.0.1`），openEuler 24.03 LTS |
| CPU / 内存 | 40 核 / 30 GiB |
| 加速卡 | 1 × **N460H**（`/dev/N460x0`，PCIe `0000:5e:00.0`，卡内 IP `192.168.99.102`） |
| 卡管理网 | `ceth0 = 192.168.99.101/24`，卡在 `.102`（见 `/opt/bass_ip_map`） |
| 驱动/SDK | `hostrbsmi v1.2.0`、`librbdevice 3.3.0`、`libpipeline_host.so`、`librbrt_*` |
| SDK 路径 | `/opt/rb/rbstreamer-host-1.0.0`（含 `bin/` `include/` `lib/` `doc/` `sample/`） |
| 算力 | 48 TOPS，36 GB 板载内存 |
| Python | 系统 3.11.6（项目要求 3.12，需装 conda 或独立 venv） |
| 编译 | `gcc/g++ 12.3.1`、`make` 有；**`cmake` 缺失**（用 Makefile 绕过） |
| Docker | 已装但 **daemon 未启动**，`rbcc_env_v3.7.0.tar.gz`（166 MB）未加载 |

`rbsmi` 实测：卡在线，34 ℃，VIN 12.0 V / 9.2 W。

## 2. 与已适配平台的差异

| 维度 | 算能 SE8（已适配） | 鲲云 N460H（本次） |
|------|-------------------|-------------------|
| 硬件形态 | 主控 + 3 块独立 BM1684X 板上系统 | 单块 PCIe 卡，主控直接驱动 |
| 通信方式 | HTTP worker（`172.16.140.x:8700`） | 本机进程内调用 `libpipeline_host.so` |
| 模型格式 | `.bmodel`（tpu-mlir 编译） | `.rbo`（RBCC 工具链编译） |
| 推理接口 | ctypes → `libbmrt.so` | C++ `Pipeline` 类（**需 C 桥接**） |
| 前处理 | Python/OpenCV | 图内 `preprocess` 节点（Resize/Crop/MeanStd…） |
| 后处理 | Python | 端到端模型自带，或 Python 侧 NMS |
| 视频解码 | OpenCV / NVDEC | 可选图内 `videostream`（硬解）或 Python OpenCV |

## 3. 架构设计

RBStreamer 是**配置驱动的图执行引擎**，图由 JSON 描述，节点类型包括
`memoryinput / picturestream / videostream / npyinput`（输入）、
`preprocess / inference / process`（功能）、
`memoryoutput / fileoutput / encode`（输出）。

本方案采用**内存输入图**，把解码与业务逻辑留在 Python，只把推理下沉到卡上：

```
Python (OpenCV 解码)
      │  push RGB uint8 HWC
      ▼
 ┌─────────────────────────────────────────┐
 │ RBStreamer Graph（libpipeline_host.so） │
 │ memoryinput → preprocess → inference     │
 │                              ↓           │
 │                         memoryoutput     │
 └─────────────────────────────────────────┘
      │  pop boxes / scores / classes
      ▼
Python 现有后处理 → 规则引擎 → VLM 复核 → 告警
```

选这个形态的理由：

1. 现有 `detector.py` / 规则引擎 / ROI / VLM 全部原样复用，改动面最小；
2. 不依赖 `fileoutput` 落盘（那会引入 IO 延迟与状态文件清理问题）；
3. `videostream` 硬解作为二期优化项，不阻塞一期跑通。

**C 桥接层**：`Pipeline` 是 C++ 类（`std::shared_ptr<Tensor>`、`std::vector<std::string>`），
无法被 ctypes 直接调用，需要一层纯 C ABI 的 `.so`。这与项目现有
“worker 用 ctypes 直连 `libbmrt`” 的做法一致。

## 4. 新增文件（老代码零改动）

```
backend/corerain/
├── __init__.py
├── rb_shim/
│   ├── rb_shim.cc        # C ABI 包装 Pipeline 类
│   └── Makefile          # g++ 编译为 libsentr_rb.so
├── rb_client.py          # ctypes 绑定 libsentr_rb.so
├── graph_builder.py      # 生成 graph JSON
└── corerain_detector.py  # 与 detector.py 同接口，供主流程替换
config/
└── corerain.json         # 模型路径、输入尺寸、阈值、dev_id
```

接线方式：在 `config/global.json` 增加 `inference_backend: "corerain_n460h" | "local" | "remote"`，
`detector.py` 入口处按开关分发，**默认值保持 `local`**，确保老行为不变。

## 5. 实施步骤与验证标准

| # | 步骤 | 验证 |
|---|------|------|
| 1 | 启动 docker、加载 `rbcc_env_v3.7.0` 镜像 | `docker images` 能看到 rbcc 镜像 |
| 2 | 用 Makefile 编译 `sample/pipeline_sample` | 二进制生成，能加载 JSON 不报错 |
| 3 | 写 `rb_shim.cc` + Makefile，编译 `libsentr_rb.so` | `nm -D` 能看到导出的 `sentr_rb_*` 符号 |
| 4 | `best.pt → ONNX → RBO`（RBCC） | `inference` 节点能加载 `.rbo` |
| 5 | 构造 `memoryinput→preprocess→inference→memoryoutput` 图，用单张图跑通 | 输出张量维度符合预期 |
| 6 | `rb_client.py` ctypes 调用，输入一张图 | Python 拿到 boxes/scores/classes |
| 7 | `corerain_detector.py` 接入主流程 | 前端监控页出现检测框，告警能落库 |
| 8 | 多路 RTSP 压测 | 记录单卡可承载路数与单帧延迟 |

## 6. 风险与待确认

1. **RBO 编译链未验证**：docker 未启动、镜像未加载，RBCC 是否支持 YOLO 端到端（含 NMS）算子尚待实测。
   若不支持，后处理回退到 Python 侧（现有 `yolo_box` 逻辑可直接复用）。
2. **模型来源**：需确认一期用哪个权重——`交大交付/best.pt`，还是 `config/models.json` 里的
   `yolo11s_v4_std`（helmet / no_helmet / fire / smoke 四类）。
3. **Python 3.12 环境**：openEuler 24.03 自带 3.11.6，项目要求 3.12 + conda `py312`，需新建环境。
4. **编码格式**：`memoryinput` 期望 RGB uint8 HWC；OpenCV 解码得到的是 BGR，
   需在 Python 侧转或让图内 `preprocess` 带 `BGR2RGB`。
5. **网络**：`config.py` 的 `stream_recover_url` 仍是 `http://192.168.4.16:5004`，本网段不通，部署时要改。

## 7. 实施进度（2026-11-12）

### 已完成

| 项 | 结果 |
|---|---|
| 分支 | `feat/corerain-n460h-adapt` |
| 加速卡 | N460H 在线，`/dev/N460x0`，34 ℃，48 TOPS |
| 运行时依赖 | 装 `ffmpeg-libs 6.1.1`（补 `libavformat.so.60` 等 5 个库） |
| 桥接库 | `libsentr_rb.so` 编译通过，5 个 `sentr_rb_*` 符号导出 |
| rpath | 改 `-Wl,--disable-new-dtags` 让 RPATH 对间接依赖生效，`ldd` 零缺失 |
| RB 运行时 | `corerain-rbrt.service`（官方 `streamer_server_daemon_host.sh`）：redis 9736 + rpc_dms 10091/10094 常驻 |
| 软链接 | `/opt/rb/rbstreamer -> /opt/rb/rbstreamer-host-1.0.0`（SDK 内部按标准路径找库） |

### 当前卡点

`LoadGraphFromJSONFile` / `Start` 阻塞。strace 定位到客户端在 redis 队列上空转：

```
RPOP  <pid>-100-pre-...   -> 反复返回 nil
```

即带 `dev_id` 的前处理节点被切到**设备子图（`pre-`）**执行，而执行该子图的
**卡侧工作进程没有响应**。主机侧 redis（9736）与 DMS（10091/10094）都已正常，
卡的 OS 也已 bringup 完成（`/opt/rb/run/log/bass_bringup.log` 显示 bass0/1/2 ok）。

说明缺的不是主机侧服务，而是**卡侧运行时**（或需要按官方端到端示例里的顺序/参数拉起）。

### 待解决

1. **卡侧运行时启动方式** —— 需要「端到端示例（N460H 加速卡）」页面的原文（该站子页面需登录）。
2. **RBCC 模型编译器** —— 全机未找到；`corerain/rbaisdk:v3.7.0` 镜像是 arm64（430 用），
   `corerain/rbaidev:v3.6.0` 只有交叉编译工具链，都不含 x86 版 RBCC。`rbcc_env_v3.7.0.tar.gz`
   加载后为 arm64 镜像，x86 主机无法执行。因此 **`best.pt → ONNX → RBO` 这一步目前无法进行**。

### 期间发现的重要事实

- **官方 Python 绑定可用**：`rbaidev` 镜像内有 `/opt/rb/rbrt_pcie/api/python/pyrbrt`
  （cp311 x86_64），API 比 RBStreamer 图更直接：
  ```python
  model = rbrt.RBModel(rbo_path, device_id)
  runner = rbrt.RBRunner(model)
  outputs = runner.Run([inputs])
  ```
  若后续拿到 RBO，**优先走 pyrbrt，可放弃 rb_shim + 图配置**（代码量与风险都更低）。
- 主机侧 SDK 自带完整运行时：`/opt/rb/rbstreamer-host-1.0.0/bin/` 下有
  `redis_server_host` / `rpc_dms` / `pipeline_executor` / `memory_infer_test`，
  不要用容器里 `rbrt_pcie` 的旧版本。
- 踩坑：`pkill -f rpc_dms` 会匹配到执行它的 shell 自身（命令行含同样字符串），
  在 SSH 里执行要用 `pkill -f "[r]pc_dms"`。

## 8. 官方端到端示例验证（已跑通，2026-11-12）

### 8.1 文档读取方式（重要）

`document.corerain.com` 是 Wiki.js。子页面正文需要登录，但：
- `GET /<页面路径>` **可以直接渲染出正文**（无需登录）；
- `POST /graphql` 匿名查询 `{ pages { list { id path title } } }` 可拿到全部 75 个页面路径。

本次用这两种方式拿到了「端到端推理示例（N460H 加速卡）」
（路径 `further-reading/end-to-endexmple-N460H`）与「资源下载」（`Download`）全文。

### 8.2 官方推荐架构（Host + SoC 协同）

```
视频文件 / RTSP ──► host_stream（Host：拉流 + 取 GOP）──PCIe──► soc_stream_service（SoC）
                                                                ├─ 硬件解码
                                                                ├─ YOLO 推理 + 后处理
                                                                └─ 可选 OSD 叠加 + 硬件编码回传 RTSP
```

- Host 侧只是「拉流 + 送码流」，**解码和推理都在卡上**，Host CPU 几乎不占用。
- SoC 服务监听 **15660**，提供 `/health`、`POST /stream/{id}/init|/gop|/stop`、`GET /status/{id}`。
- 部署工具链：`start_soc.sh`（sshpass 上传二进制 + `rbo/*.rbo` 到 `/opt/soc_stream_service`，
  卡上 `root/admin`，带 `soc_run.sh` 看门狗）。

### 8.3 实测结果

| 步骤 | 结果 |
|------|------|
| 示例包 `rbdemos_460h-1.0.0.tar.gz`（109 MB，OSS 直链） | 下载解压 OK |
| `./build.sh`（在 `corerain/rbaidev:v3.6.0` 容器内，交叉编译在 `/opt/rb/cc`） | **编译通过**，产出 `bin/host_stream`、`bin/soc_stream_service` |
| `./start_soc.sh` 部署到 `192.168.99.102` | 部署成功，`/health` 返回 `ok` |
| `./bin/host_stream 01_1stream_1engine.json` | **跑通**：解码 50 fps、推理 ~32 fps、链路无丢包（`q_gop=0`） |

宿主机需补一个运行时依赖：`dnf install -y glog`（否则 `libglog.so.1` 缺失），
`ffmpeg-libs` 之前已装。

自带 RBO 模型：`yolov5s6_end2end` / `yolov8n` / `yolov11s` / `yolo26n` / `yolo26s`。

### 8.4 接入 sentry-safety 的关键结论

1. **不要再走 `rb_shim` + RBStreamer 图那条路**（图里带 `dev_id` 的节点会被切到设备子图，
   需要卡侧 worker 配合，调试成本高且官方示例根本不这么用）。官方示例直接调卡上
   `CRRuntime`（`Graph.h` / `cr_rt::Tensor`），Host 只做码流搬运。
2. **检测结果当前不回传 Host**：`YolovxBoxOutput{x,y,w,h,confidence,label}` 只用于 OSD 叠加，
   `/status/{id}` 只给统计（帧数、fps、队列）。**必须在 `soc_side` 加结果回传**：
   `infer_pipeline.hpp` 已有 `InferCompleteFn(boxes, nv12)` 回调，在这里把
   `boxes` 序列化成 JSON（附 `stream_id`、帧序号、pts）POST 到我们的后端即可；
   需要画面时同一回调里可编码 JPEG 一起回传（供 VLM 复核用）。
3. **模型仍是硬门槛**：自带 RBO 都是 COCO 80 类。项目的 9 类
   （helmet / no_helmet / mask / no_mask / vest / no_vest / fire / smoke / cigarette）
   必须自己编：`yolo11s_joint9v3_9cls_640.pt → ONNX → SG-IR → 量化 → RBO`。

### 8.5 RBCC 编译环境（已定位下载源）

`Download` 页的直链（无需登录）：

```
https://modelzoo.oss-cn-shenzhen.aliyuncs.com/docker_images/rbcc_env_v2.5.2.tar.gz   # 4.86 GB
https://modelzoo.oss-cn-shenzhen.aliyuncs.com/rbmodelzoo_v2.3.0.zip                  # 2.4 MB
https://rbbsp.oss-cn-shenzhen.aliyuncs.com/demos/rbdemos_460h-1.0.0.tar.gz           # 109 MB
```

之前误判「全机没有 RBCC」，是因为 `/root/rbcc_env_v3.7.0.tar.gz` 的名字有误导，
其 manifest 实为 `corerain/rbaisdk:v3.7.0`（arm64，488 MB）。真正的 RBCC 是 4.86 GB 的
`rbcc_env`，容器内 `rbcc -v` 可用，编译流程：
`rbcc parse --onnx x.onnx --sg x.sg` → 量化（校准集）→ `rbcc build` → `x.rbo`。

注意：RBCC 与 PyTorch 依赖冲突，**编译脚本里不能 `import torch`**（ONNX 要先导出好）。

## 9. 参考资料


- 本地 SDK 文档：`/opt/rb/rbstreamer-host-1.0.0/doc/*.md`（API 列表、开发指南、配置文件指导手册、错误码）
- 头文件：`pipeline.h` / `tensor.h` / `data_type.h` / `error_code.h`
- 鲲云在线文档：https://document.corerain.com “端到端示例（N460H 加速卡）”
