# 节点部署记录（Plan 2/3 现场）

日期：2026-10-08

## 拓扑
- 主机（=开发机，x86_64）：`se8@192.168.0.111`，另一网口 `172.16.140.200`（节点默认网关）。
  术语澄清：spec 里的「开发机」指 **SE8 主机**，不是 Windows 机器。
- 节点：`172.16.140.11/12/13`（hostname `AH0001-1/2/3`），aarch64、libsophon 0.5.1、无外网。
  登录：主机上 `bmsec ssh 1|2|3`；脚本化用 `bmsec pf/run`。
- Windows：只负责 pt→onnx（`scripts/export_onnx.py`）与本地 CPU 路径，**不参与节点部署**。

## 部署方式（可复现）
```powershell
# Windows：打包 worker（离线分发包）
python scripts/pack_worker_bundle.py --out sentry-worker.tar.gz
```
```bash
# 主机（需先把 bundle / 配置 / bmodel 放到主机上）
python3 scripts/deploy_worker.py --bundle /tmp/sentry-worker.tar.gz --config /tmp/worker.json \
    --model /home/se8/work/sentry/out/yolo11s_v5_std_f16.bmodel --node 1 --node 2 --node 3
```
节点侧落点：
- 代码 `/opt/sentry-worker`（root，systemd 单元 `sentry-worker.service` 已 enable，重启自启）
- 配置 `/etc/sentry-worker/worker.json`（600，`token`/`host_url`/`port=8700`/`task_dir`/`model_dir`）
- 模型 `/opt/sentry-worker/models/*.bmodel`（root 644）
- 任务 `/var/lib/sentry-worker/tasks/<camera>.json`

`/tmp/worker.json`（当前现场值）：
```json
{
  "bind": "0.0.0.0", "port": 8700, "token": "se8-dev-token-0908",
  "host_url": "http://172.16.140.200:8111",
  "task_dir": "/var/lib/sentry-worker/tasks",
  "model_dir": "/opt/sentry-worker/models",
  "max_concurrency": 4, "max_inflight": 8,
  "max_request_age_s": 5.0, "jpeg_quality": 85, "log_level": "INFO"
}
```

> `host_url` 必须是**节点可达**的主机地址（节点在 `172.16.140.0/24`，故用主机第二网口
> `172.16.140.200`），端口与主机 API 端口一致（默认 `8111`）。写错端口时 worker 仍能推理，
> 但 `/api/worker/result` 回传会失败，主机侧表现为该相机一直不出结果。

## 实测结果（2026-10-08）
- 3 节点 `systemctl is-active sentry-worker` = active，`curl 127.0.0.1:8700/health` = ok。
- 3 节点上 `scripts/node_bmodel_probe.py`（PYTHONPATH=`/opt/sophon/sophon-opencv_0.12.0/opencv-python`
  + `/opt/sentry-worker`）对同一张火情帧重复推理结果逐值一致：
  class 分数 `[0.005, 0.001, 0.687, 0.79]`（helmet/no_helmet/fire/smoke），与主机 onnxruntime
  参考 `[0.005, 0.001, 0.686, 0.79]` 一致。

## 踩坑清单
1. `bmsec pf <node> <local> <remote>` 的 local 是**主机侧**路径；rsync 不会创建远端父目录，先 `bmsec run <n> 'mkdir -p ...'`。
2. `bmsec run` 退出码不可靠，失败会打印 `command  /usr/bin/bmsec <rc> error`，按文本判定。
3. `/opt/systemd` 与 `/opt/sentry-worker/models` 都是 root 所有：单文件/模型先推 `/tmp` 再 `sudo cp|mv`。
4. 节点用户 `linaro` 有免密 sudo；systemd 单元以 root 运行。
5. cv2 来自 sophon-opencv：手动跑节点脚本要设 `PYTHONPATH=/opt/sophon/sophon-opencv_0.12.0/opencv-python`。
