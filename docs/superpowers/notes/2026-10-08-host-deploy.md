# 2026-10-08 主机部署脚本与 RK3588 清理后的真机验证

## 新增：`scripts/deploy_host.py`
在**开发机**上运行，把源码部署到 SE8 主机（`192.168.0.111`）并可选重启主服务。此前只有节点侧
`scripts/deploy_worker.py`，主机侧一直是手工步骤 —— 这里补上以形成**可复现部署**。

```bash
set SE8_PWD=...                      # Windows（密码走环境变量，不写进脚本）
python scripts/deploy_host.py        # 同步 + 编译自检 + 重启 + 验证
python scripts/deploy_host.py --no-restart     # 只同步
python scripts/deploy_host.py --check-only     # 只看连通性/现状
python scripts/deploy_host.py --prune backend/rk3588_detector.py --prune install.sh
```

要点 / 踩坑：
- 传输用 paramiko（SFTP）：需要 `pip install paramiko`（仅开发机需要，未进主机 requirements）。
- **后台启动不能读 channel**：`setsid ... &` 后若读取 stdout/stderr，paramiko 会话会一直挂住
  → 用 `get_transport().open_session()` 单独开通道、`exec_command` 后立即 `close()`（脚本内 `run_bg`）。
- **杀进程要防自匹配**：`pgrep/pkill -f "backend/main_multi.py"` 会匹配到**执行它的那个 shell 自身**
  （命令行里含同样字符串），导致误杀/杀不掉 → 用正则 `main_multi[.]py`（命令文本里是 `[.]`，不匹配该正则）。
- 只同步源码：`backend/**.py`、`frontend/safety_detection/**`、`start.sh`、`requirements.txt`；
  `config/*.json`（含 token）、`data/`、`weights/`、`logs/` 一概不动。

## RK3588 清理后的真机验证（已通过）
用 `deploy_host.py` 把 RK3588/RKNN 清理后的代码部署到主机并重启，实测：

- 启动日志：`Detection device: cpu` → `Using SerialStrategy` → `Remote workers enabled: 3 nodes`
  → `Sentry Safety Detection started on 0.0.0.0:8111`（无 Traceback）。
- `/system/mode` → `{"mode":"multi","device":"cpu"}`（旧的 `npu_cores` 字段已消失）。
- 端到端仍通：node1 `detect=165 / post_ok=164 / post_fail=0`；主机日志出现 `fire/smoke detected`。
- `--prune` 已清掉主机上陈旧的 `backend/rk3588_detector.py`、`install.sh`、`weights/yolov8n.rknn`。
- 备份：主机 `/home/se8/sentry/backend.bak-20261008-194109`（可回滚）。

## 两个必须知道的现场事实
1. **主机 venv 没有 ultralytics**：启动即打印 `ultralytics not available, CPU YOLO fallback disabled`。
   主机是**纯编排**角色，相机必须命中 remote（bmodel 齐全）才会被检测；若某相机因缺 bmodel 回退到
   主机本地 CPU，会**静默无检测**。→ 现场务必确认目标相机的 `enabled` 类型 bmodel 全部转换完成
   （§13.1-4 相机级+类型级原子性）。
2. **告警推送目标仍是旧地址**：`Alarm push ... http://192.168.4.16:5004/... Connection refused`，
   属主机 `config` 里的 push 通道配置问题，与检测无关，建议清空或更正。

## 复现
```bash
# 开发机
set SE8_PWD=...
python scripts/deploy_host.py --check-only
python scripts/deploy_host.py
```
