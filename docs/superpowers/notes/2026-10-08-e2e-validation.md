# 2026-10-08 端到端稳定性观测（≥10 分钟）

**环境**：SE8 主机 `192.168.0.111` 运行 `backend/main_multi.py`（`/home/se8/sentry`，`~/opt/sentry-venv`）；
节点 **node1** `172.16.140.11` 持有相机 `e2e-fire`（源 `http://172.16.140.200:8090/stream.mjpg`，fire+smoke），
node2 / node3 空闲。

**方法**：主机侧 sampler `/home/se8/e2e_watch.py` 每 10s 采样 node1/2/3 `/health` + 主机进程
rss/fd/threads + 主机日志行数；共 **75 样本 / 743 s（12.4 min）**，数据 `/tmp/e2e_validation.jsonl`。

## 结果
| 指标 | 值 |
| --- | --- |
| node1 `detect`（窗口内增量） | 73 |
| node1 `detect_error` / `no_frame` / `stale` | 0 / 0 / 0 |
| node1 `post_ok` / `post_fail` | 73 / 0 |
| node1 `rejected_token` | 0 |
| node1 camera connected | 全程 true，**0 次翻转**；`frame_seq` 3387→8970 |
| node2 / node3 | 空闲（无相机分配） |
| 主机 RSS | 189–198 MB（无增长趋势） |
| 主机 fds | 16（恒定） |
| 主机 threads | 51–52 |
| 主机日志 | 12.4 min 增 1698 行 |

检测节奏：node1 约 1 次 detect / 10.2 s —— 与相机 interval=10 s 吻合，且 fire+smoke **同帧去重**
为一次请求（符合设计）。

## worker 推理时延（node1，`sudo journalctl -u sentry-worker` 提取 `infer=`，14 min，N=84）
`min 114.9 / p50 117.2 / p95 119.8 / max 219.4 ms`

单请求（含 fire+smoke 同帧去重）约 **117 ms**，分布非常稳定，仅 1 个 219 ms 离群。

## 观测到的问题（非检测链路）
- **主机告警推送失败**：`Alarm push ... to http://192.168.4.16:5004/v1/alarmRecord/sync failed:
  Connection refused`（累计 38 条）。部署主机上的 push 通道仍指向旧 `192.168.4.x` 地址，
  属**配置**问题，与检测 / worker 无关。建议清空或更正该 push 通道。
- **节点 journald 对普通用户不可读**（`Failed to search journal ACL: Operation not supported`），
  需 `sudo` 才能读 worker 日志。
- **节点 `/health` 未暴露时延指标**；本次靠 `sudo journalctl` 间接获得。→ 见下。

## 90 路可行性粗估（待 item 4 压测确认）
- 单请求 ~117 ms；同一帧多类型去重后**一次请求覆盖该相机本帧所有模型**。
- 90 相机 × 每 10 s 一次检测 = 9 请求/s；均摊 3 节点 = **3 请求/s/节点**
  → 单节点 TPU 占用 ≈ 3 × 0.117 ≈ **35%**，仍有余量。
- 但需计入解码 / JPEG 编码 / HTTP 线程开销，待真机压测。

## 后续改进项（item 4）
1. worker `/health` 增加推理时延直方图（p50/p95 计数）与丢帧/超时计数，便于长期监控。
2. 节点 worker 增加文件日志（journald ACL 受限），便于免 sudo 排查。
3. 主机 push 通道配置更正。

## 复现
```
# 采样（主机）
DUR=750 /home/se8/opt/sentry-venv/bin/python /home/se8/e2e_watch.py   # 输出 /tmp/e2e_validation.jsonl
# 汇总
/home/se8/opt/sentry-venv/bin/python /home/se8/e2e_analyze.py
# 节点时延
bmsec run 1 'sudo journalctl -u sentry-worker --no-pager --since "-14 min" | grep -o "infer=[0-9.]*" | ...'
```
