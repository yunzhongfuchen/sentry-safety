# 模型管理：BM1684X 部署可管理化（2026-10-09）

## 背景
现场追问：「现在跑的是哪个模型？为什么模型管理里看不到？」「模型管理和算法管理是不是废了？」
排查结论（三层职责错位，UI 只盖住了第一层）：

| 层 | 文件 | 内容 | 改动前 UI |
|---|---|---|---|
| 逻辑模型（语义） | `config/models.json` | class_names / post_process | 模型管理 ✅ |
| 芯片部署（bmodel） | `config/bmodels.json` | 哪个芯片用哪个 bmodel、量化、input_size、pixel_scale | ❌ 无 UI |
| 类型与规则 | `config/algorithms.json` | 类型→模型、规则、阈值、抽帧、VLM | 算法管理 ✅ |

- **算法管理完全在用**，是整条链路的配置入口（`backend/remote/task_spec.py` 从它派生 TaskSpec 下发 worker）。
- **模型管理只"半在用"**：`models.json` 的语义（class_names/post_process）还在被算法管理页与规则校验引用；
  但 `.pt` 权重那条路已经空转 —— 主机不再本地推理，且主机上 `weights/` 目录根本不存在。
  更糟的是 `registry.validate()`（本该报 "file not found in weights/"）**全项目从未被调用**，所以一直是静默的。
- 真正在跑的是节点上的 `yolo11s_v5_std_f16.bmodel`（net `yolo11s_v5_std`，f16，输入 `[1,3,640,640]` float32，
  输出 `[1,8,8400]` → 4 类 helmet/no_helmet/fire/smoke），挂在逻辑 key `yolo11s_v4_std` 下。

## 改动（可增删改，不是只读）
- `backend/remote/bmodel_registry.py`：加写能力 —— `set_deployment` / `delete_deployment` / `drop_model` /
  `deployments_for` / `all_deployments` / `has_deployments` / `validate_deployment`；落盘后失效缓存。
  校验：文件名须 `.bmodel` 结尾且不带路径、`quant ∈ f16/int8/bf16/fp32`、`input_size` 两个正整数、`pixel_scale` 正数。
  读的时候补默认值（`quant=int8` / `input_size=[640,640]` / `pixel_scale=1.0`），手写文件缺字段也不会让 UI 炸。
  写盘时把两元数字数组压回单行，与 `bmodels.example.json` 风格一致，UI 反复保存时文件稳定（幂等）。
- `backend/safety_detection/api.py`：
  - `GET /models` 每个模型多返回 `deployments`，顶层多返回 `bmodel_support`；
  - `PUT /models/{key}/bmodel/{chip}`（新增/修改）、`DELETE /models/{key}/bmodel/{chip}`（清除）；
  - `DELETE /models/{key}` 现在会一并清掉该模型的部署映射，不留悬空条目。
- `frontend/safety_detection/models.html`：卡片下方多一块「BM1684X 部署」（文件名/量化/输入尺寸/pixel_scale +
  添加/修改/清除按钮 + 编辑弹窗）。

## Windows 兼容（关键设计）
- 该区块**只在 `bmodel_support` 为真时渲染**。开关 = 远程节点模式已启用 **或** 本机已有部署映射。
- Windows 本地推理（无 `workers.json`、无 `bmodels.json`）→ False → **页面与旧版完全一致，零改动**。
  依据：模式开关是 `config/workers.json`；`bmodel_registry`/`resolve_bmodel` 只被 `task_spec.py` 用，
  即只作用于远程节点这条链路（`DEPLOY_WINDOWS.md` 那条本地 ultralytics `.pt` + CUDA 的路完全不碰它）。
- 纯新增字段与端点，未改 `models.json` / `algorithms.json` 的结构。

## 部署记录（SE8 主机 /home/se8/sentry）
- 部署前逐字节核对：主机上这三个文件与本地 HEAD 基线 `tr -d "\r" | md5sum` **完全一致** → 可安全覆盖。
- 备份 tag `20261009-105040`（`<file>.bak-20261009-105040`，保留未删）。
- 重启方式沿用原有手工方式（非 systemd）：
  `cd /home/se8/sentry && setsid nohup /home/se8/opt/sentry-venv/bin/python backend/main_multi.py >> /tmp/sentry-host.log 2>&1 &`
  并把 PID 写进 `/tmp/sentry_main.pid`（`stop_all.sh` 本来就读这个文件；此前里头的 468 是陈旧的）。
- 首次重启时优雅关闭（SIGTERM）超时需 SIGKILL；第二次 SIGTERM 正常退出。

## 上线验证
- `GET /models` → `bmodel_support=True`；`yolo11s_v4_std` 显示 f16 部署，其余 3 个 `{}`。
- 真实写入：PUT 相同值 200 且文件幂等不变；PUT `quant=q4` → 400；PUT 未知模型 → 404。
- 6 路相机全部在线、持续检测；重启后日志 0 个 Traceback/ImportError；三节点 `sentry-worker` 正常。
- 测试：`tests/test_models_bmodel_api.py` 38 条，全套 **655 passed**。

## 仍未做
- **上传 `.bmodel` 并推送到节点** `/opt/sentry-worker/models/`：需要主机→节点的推送通道（`bmsec`/ssh），是另一个量级的功能。
- `registry.validate()` 仍未接入启动自检（远程模式下主机本就不放 `.pt`，告警需按模式区分，避免刷假警告）。
- 主机上那 4 个 `.pt` 登记条目要么补文件、要么清理。