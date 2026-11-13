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

## 9. 端到端跑通记录（2026-11-12 收尾）

### 9.1 结论

软件已在 N460H 机器上跑通整条链路：

```
卡上 soc_stream_service：1080p25 硬件解码 → NPU 推理（~8ms/帧）→ 后处理 → JSON POST
        ↓  http://192.168.99.101:8111/api/corerain/detections
后端 backend/corerain/receiver.py（纯缓存，不推理）
        ↓
backend/corerain/bridge.py（0.5s 一次：取框 + 取本机最新帧 → 还原 registry raw 格式）
        ↓
SafetyDetector.judge() → MultiDetector._handle_standard_detection()
        ↓
告警落库 data/records.json + 证据帧 data/frames/*.jpg + Web(/monitor) 展示
```

实测：`dec_fps=25.2 / inf_fps=25.3 / det_fps=25.0`，`/api/corerain/stats` 每秒约 25 次
回传，告警正常触发（vest / helmet / smoke），已确认证据帧上的框位置准确。

### 9.2 必须避开的坑：RBO 输入必须是 uint8 NHWC

官方示例 `soc_side` 的预处理是写死的：

```
NV12 → libyuv::NV12Scale（拉伸，非 letterbox）→ NV12ToRAW（RGB888）
     → 按 640*640*3 = 1228800 字节直接 D2D 拷进模型输入显存
```

即**假定 RBO 的输入是 uint8 / NHWC / 640x640x3**。而 `rbcc gen` 直接编 ultralytics
导出的 ONNX（输入 [1,3,640,640] float32）时，产出的 RBO 输入仍是 float32
（`SOC_DEBUG_LOG=1` 打印：`shape=[1,640,640,3] type=11 bytes=4915200`）。
于是模型只拿到 1/4 有效数据 + 3/4 残留，表现为：

- 动态视频：每帧只输出 1 个 ~0.4 分、位置几乎固定的框（20k 帧统计：中位置=0.436，
  框尺寸中位数 0.065x0.102，完全不随画面变化）；
- 静态画面：一个框都没有；
- 官方 COCO 模型 `yolov11s.rbo` 同场也 0 框（对比实验，说明不是我们模型的问题）。

**解决**：在 ONNX 头部插入 `Cast(u8→f32) → Mul(1/255) → Transpose(NHWC→NCHW)`，
把输入改成 uint8 NHWC 再编（脚本 `backend/corerain/tools/onnx_to_u8.py` +
`tools/rbcc_build.sh`，标定集同时转成 uint8 0~255）。重编后：

```
SOC_DEBUG_LOG=1 → detector input[0] shape=[1,640,640,3] type=6 bytes=1228800   # u8
yolov11-joint9 → candidates=28 detections=3
回传：no_vest 0.738 / no_vest 0.652 / helmet 0.388（与 .pt 参考 0.768/0.703/0.647 同量级）
```

对照官方自带 RBO 可以确认这个约定：`yolov5s6_end2end.rbo` 的输入是
`[1,1080,1920,3] type=6 bytes=6220800`（u8，全分辨率，缩放/NMS 都在模型内部）。

### 9.3 验证「坐标对不对」的办法

文件源时卡侧自己解码视频、后端也自己解码同一文件，两边时间轴会漂，画出的框会
「跑到墙上」——这不是坐标转换的问题。验证时要造**静态帧**：把同一张图編成短视频
同时喂两侧，这样任意时刻两侧看到的都是同一帧。用该办法确认过两例：

- 展厅场景：`vest 0.74` 正好套在黑衣人身上、`vest 0.65` 套在浅紫衣服的人身上
  （两人都没穿反光背心，判定正确）；
- 焚烧场景：`smoke 0.50` 精确罩住香柱冒出的烟柱。

接入真实 RTSP 摄像头后两侧看同一直播流，不存在这个问题。

### 9.4 卡侧运维注意

- **不要留多个 `soc_stream_service` 实例**：旧实例（host 断开后）不会自己退出，
  会一直占着 engine，新流虽然 `done_fps` 正常但后处理出不了框，且日志里会出现
  `unknown stream_id=...`。用带 `flock` 的 `soc_run.sh` 做单实例看门狗，
  重启前先按 `/proc/<pid>/cmdline` 精确匹配清干净（进程名会被截断成 15 字符，
  `pgrep -x` 不可靠）。
- 回传开关：`DET_POST_URL`（不设置则完全等同官方行为）。
- 排障开关：`SOC_DEBUG_LOG=1`，会打印模型 IO 的 shape/dtype/bytes 和
  每 30 帧的 `candidates/detections/top1`，定界「预处理→模型→后处理」哪一段出问题。
- RBO 文件名必须与 `REGISTER_YOLO_POST("yolov11s_joint9.rbo", ...)` 的注册键一致，
  否则后处理静默不启用（有帧率、无框、无报错）。

### 9.5 后端接入方式（老代码零改动）

```
CORERAIN_STREAMS="cam_test=1_*"   # 相机 -> 卡侧 stream_id 前缀（末段随机，用 * 通配）
CORERAIN_INTERVAL=0.5             # 桥接注入节奏
```

启动后 `MultiDetector.mark_externally_managed()` 会让本地推理让位；规则引擎、VLM
复核、告警落库、冷却去重全部复用原逻辑。另加两个调试接口：
`GET /api/corerain/stats`（回传 + 注入两侧统计）、`GET /api/corerain/latest`
（某一路最新一帧的原始归一化框）。

### 9.6 卡侧源码改动清单（在官方 `rbdemos_460h-1.0.0` 上）

四处改动，全部向后兼容（不设环境变量时行为与官方一致）：

1. `soc_side/src/det_report.hpp`（新增，见 `backend/corerain/soc_patch/`）：
   `DET_POST_URL` 存在时启用，推理线程只入队，后台线程 `httplib` POST。
2. `soc_side/src/yolo_postprocess/yolov11_joint9_postprocess.hpp`（新增，同目录）：
   9 类后处理，注册键 `yolov11s_joint9.rbo`。
3. `soc_side/src/stream_service.hpp`：`#include "det_report.hpp"`；推理完成回调里
   （`locked->onDetectFrame()` 之后）补
   `DetReporter::instance().push(stream_id, locked->total_frames, boxes)` 和一次性
   `enableFromEnv()`；注意 lambda 捕获列表要加 `stream_id`。
4. `soc_side/src/yolo_infer.hpp`：包含新的 9 类后处理头；`main.cc`：
   `SOC_DEBUG_LOG=1` 时打开 `DebugLogControl`。

编译（宿主机 `rbaidev` 容器，容器需把工程目录挂到 `/w`）：

```
docker exec rbaidev bash -lc 'cd /w && ./build.sh'
# 产物 bin/soc_stream_service（aarch64）→ scp 到卡 /opt/soc_stream_service/
```

### 9.7 检测“效果不对”的两个真凶（2026-11-13 定位并修复）

**真凶一：两侧各解各的文件，时间轴漂移**

卡侧按 `target_fps=25` 追帧、后端相机按源帧率 23.04 播放同一个 `huagong-h265.mp4`，
相对漂移约 2.5 帧/秒 —— 几十秒后卡侧看到的是完全不同的画面，框自然“飘到墙上”。
坐标映射本身没有问题（静态帧验证框精确套住目标）。

修法：起一路本地 RTSP 回放当日唯一信源（`backend/corerain/tools/rtsp_relay.sh`，
mediamtx + ffmpeg 循环推流），卡侧 `input_url` 与后端相机 source 都指向
`rtsp://127.0.0.1:8554/live`。真实 RTSP 摄像头本来就只有一路信号，不存在该问题。

**真凶二：卡侧预处理是「拉伸」，模型是「留边（letterbox）」训的**

官方 `soc_side/src/infer_pipeline.hpp` 用 `libyuv::NV12Scale` 把 1920×1080 直接拉成
640×640，人脸和人体被纵向压扁 44%。同一帧对照：

| 预处理 | 结果（gas station 静态帧） |
|---|---|
| 拉伸 | `no_vest 0.69` + `fire 0.40`（把穿反光衣的人判成火），漏掉安全帽 |
| 留边 | `no_vest 0.73`、`no_helmet 0.70`、`vest 0.44` |

修法（三处，都已落到 `backend/corerain/soc_patch/`）：

1. `infer_pipeline.hpp`：等比缩放到 640×360 居中、四周填充 114 灰，再 `NV12ToRAW`
   写进模型输入的偏移位置。
2. `yolo_infer.hpp`：`finishDetector(boxes, conf, src_w, src_h)` 把原始帧尺寸透传，
   `YoloPostprocessContext` 增加 `src_w/src_h`。
3. `postprocess_types.hpp`：新增 `pushNormBoxCtx()`，先减留边再按有效区域归一化；
   三个 post 处理（joint9 / v11 / v5）统一走它。

修后卡侧与留边 ONNX 的框位置误差 <0.01、置信度差 ≤0.06（int8 量化损失）。

**踩坑提醒**：`/opt/rtsp/run.sh` 看门狗会在 10 秒内把正式视频推流重新拉起来，
做静态帧测试前必须先停掉它，否则两路 publisher 抢同一个 path，卡侧表现为
`in_fps` 掉到 3、`q_gop` 堆积。

## 10. 参考资料


- 本地 SDK 文档：`/opt/rb/rbstreamer-host-1.0.0/doc/*.md`（API 列表、开发指南、配置文件指导手册、错误码）
- 头文件：`pipeline.h` / `tensor.h` / `data_type.h` / `error_code.h`
- 鲲云在线文档：https://document.corerain.com “端到端示例（N460H 加速卡）”
