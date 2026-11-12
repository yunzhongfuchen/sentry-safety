# VLM 复核启用（阿里云 MaaS / qwen3.7-plus）

日期：2026-10-10　分支：`feat/detection-frames`

## 背景

VLM 复核此前是关闭的（各算法 `use_vlm=false`，`vlm_inspection_interval=0`）。
本次接入新凭证并首次实跑 `use_vlm` 复核链路。

## 配置（均在主机 `/home/se8/sentry`，`config/*`、`.env` 均 gitignore）

`.env`（备份 `.env.bak-vlm-*`）：

- `BAILIAN_API_KEY=sk-ws-…`（阿里云 MaaS 工作空间 key，**开了 IP 白名单**）
- `BAILIAN_ENDPOINT=https://ws-rgs825z03nvifbo4.cn-beijing.maas.aliyuncs.com/compatible-mode/v1/chat/completions`
  （注意 `BAILIAN_ENDPOINT` 要填**完整**的 `/chat/completions` 地址，不是 base）
- `BAILIAN_MODEL=qwen3.7-plus`

`config/algorithms.json`（备份 `.bak-vlmon-*`）：`fire`、`smoke` 的 `defaults.use_vlm=true`。

## 踩坑：API-Key IP 白名单

首次调用返回 `403 {"code":"access_denied","message":"IP access denied by API-Key restrictions."}`。

- 要放行的是**出口公网 IP**，不是内网地址：主机内网 `192.168.0.111`（enp4s0f1）/`172.16.140.200`（enp2s0f0）。
- 主机出口公网 IP = `110.185.164.144`（`ip route` 默认经 `192.168.0.1`）；Win 开发机出口 = `203.27.106.243`。
- 加入白名单后立即 200。

## 验证

- 连通性：文本 + 图片请求 200，返回规范 JSON `{"confirmed","confidence","reason"}`。
- 端到端：重启后 2 分钟内 17 条记录被 `updated by VLM`，全部 `level=vlm_alarm`，`reason` 为中文且解析正确。
- 报文（`backend/integrations/webhook/channel.py`）：
  - `alarm.created`：带 `snapshot`（base64）+ `frames`；
  - `alarm.reviewed`：不带图片，带 `reason="[VLM 确认] …"` 与原始 `vlm_review`。

## 注意

- **重启后所有相机会重新触发一次告警** → VLM 调用突发；稳态约 2 次/分（仅 fire+smoke，冷却 30min）。
- `vlm_max_concurrent=3`，复核经 `vlm_queue` 异步排队。
- 推送目标 `http://192.168.4.16:5004/v1/alarmRecord/sync` 连接被拒（平台未启动），
  `created`/`reviewed` 事件目前都发不出去——属既有问题，与本次无关。
- 放开更多类型前先评估调用量与成本（mask 告警量最大）。
