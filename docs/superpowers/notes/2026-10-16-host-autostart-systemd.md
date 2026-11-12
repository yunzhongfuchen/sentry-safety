# 主机服务接入 systemd：开机自启 + 崩溃自启（2026-10-16）

## 背景

SE8 主机上的安防检测主服务（`backend/main_multi.py`）此前是 `nohup setsid` 裸跑（父进程 PID 1），
既没有开机自启，也没有崩溃自启；日志重定向到 `/tmp/sentry-host.log`（重启即丢、无轮转）。
3 个 BM1684X 节点侧的 `sentry-worker` 早已是 systemd 服务（`enabled` + `Restart=always`），无需改动。

另外本次发现：旧进程处于卡死状态——HTTP API 已不再监听（`/status` 无响应），
但 87 个 Python 线程仍在跑（预览仍在出图），发送 SIGTERM 后既不退出也不打印
`Shutting down...`（该行是 shutdown 处理函数的第一句）。也就是说：**当前版本存在"进程活着但 API 已死"的僵死形态**，
只靠"进程退出才重启"的自启策略覆盖不到这种情况。

## 变更内容

新增到 `deploy/`（同目录已是节点侧单元的存放位置）：

| 文件 | 作用 |
| --- | --- |
| `sentry-host.service` | 主机主服务的 systemd 单元：`Restart=always`、`RestartSec=5`、`StartLimitIntervalSec=0`（不因连续崩溃被限流）、`TimeoutStopSec=20` + `KillMode=mixed`（优雅退出超时后由 systemd SIGKILL 兜底）、`LimitNOFILE=65535` |
| `sentry-host-nat.service` + `sentry-host-nat.sh` | 开机恢复主机转发：`net.ipv4.ip_forward=1` + 为节点网段 `172.16.140.0/24` 做出口 MASQUERADE；脚本幂等（`iptables -C` 判定），出口网卡取默认路由接口，可用 `SENTRY_UPLINK_IFACE` 覆盖 |
| `sentry-host.logrotate` | 日志轮转：`su root root`（日志目录属组可写，必须显式指定）、`size 50M` / `daily`、`rotate 7`、`compress`、`copytruncate` |
| `restart-host.sh` | 便捷重启入口（`systemctl restart sentry-host`），替代原来直接 kill + nohup 的脚本 |

关键点：

- 服务以 `User=se8` 运行，`WorkingDirectory=/home/se8/sentry`（`.env` 按当前目录加载），
  `ExecStart=/home/se8/opt/sentry-venv/bin/python backend/main_multi.py`，`PYTHONUNBUFFERED=1`。
- 日志改为 `StandardOutput/StandardError=append:/home/se8/sentry/logs/sentry-host.log`（systemd 249 支持 `append:`），
  文件由 systemd 创建（root 属主），它承载日志 fd，应用无需写权限。
- `sentry-host-nat.service` 用 `Before=sentry-host.service` 保证转发规则先于主服务就绪。
- `/tmp/restart_host.sh` 已改为 systemctl 包装脚本（原脚本会 kill 掉 systemd 管理的进程并另起一个 nohup 副本，形成双实例）。

## 部署与验证

1. 安装并启用：

   ```bash
   sudo cp deploy/sentry-host.service /etc/systemd/system/
   sudo cp deploy/sentry-host-nat.service /etc/systemd/system/
   sudo cp deploy/sentry-host.logrotate /etc/logrotate.d/sentry-host
   sudo systemctl daemon-reload
   sudo systemctl enable sentry-host sentry-host-nat
   sudo systemctl start sentry-host-nat sentry-host
   ```

2. 开机自启：`systemctl is-enabled sentry-host sentry-host-nat` → 均 `enabled`；
   `systemctl list-unit-files --state=enabled` 中可见两个单元。

3. 崩溃自启实测：对 MainPID 执行 `kill -9` → `systemd` 在 `RestartSec=5` 后拉起，
   `MainPID` 变更、`NRestarts=1`、`ActiveState=active`，约 20 秒后 `/status` 返回 200
   （journal 里可见 `Main process exited, code=killed, status=9/KILL` → `Scheduled restart job`）。

4. NAT 持久化：`logrotate -d /etc/logrotate.d/sentry-host` 通过（无 insecure permissions 报错）；
   重复执行 `sentry-host-nat.sh`，`iptables -t nat -S POSTROUTING` 中该网段规则数仍为 1（幂等）。

5. 接管后主服务日志路径变为 `/home/se8/sentry/logs/sentry-host.log`；`/tmp/sentry-host.log` 仅保留历史内容。

## 后续建议

- **健康探针 watchdog（未实施）**：本次暴露的"进程活着但 API 已死"形态，`Restart=always` 覆盖不到。
  建议加一个 systemd timer（每 1~2 分钟 curl `http://127.0.0.1:8111/status`，连续失败则 `systemctl restart sentry-host`），
  或给应用加 `sd_notify` + `WatchdogSec`。
- 应用优雅退出偶发卡住，建议在 shutdown 处理函数里对相关线程 `join(timeout=...)` 并最终 `os._exit(0)` 兜底。
- 遗留外部依赖：Win 模拟机 `192.168.4.19` 当前不可达（ping 100% 丢包），80+ 路模拟相机无源、持续打印
  `reopen failed: Failed to reach video source`；另 `192.168.0.21:9991` 平台的 3 路 rtp_push 通道仍取不到流。