# 2026-10-08 多节点横向扩展验证（6 路相机 / 3 节点）

## 为什么做
此前只有 node1 承接了唯一一路相机，**node2 / node3 从未在真实链路里跑过一次检测**。
「3 节点部署完成」如果只验证了 1 个节点，证据是不完整的。本实验把相机扩到 6 路，
让 3 个节点都真实承接推理，验证分配、回传、时延与稳定性。

## 方法
1. 主机上再起 5 个 MJPEG 源（`tools/mjpeg_source.py`，复用 fire1/fire2/fire3.mp4），
   端口 8091–8095（原有 8090 保留）：
   ```bash
   cd /home/se8/work/sentry
   setsid /home/se8/opt/tpuc/bin/python mjpeg_source.py --video fire1.mp4 --port 8091 </dev/null >/tmp/mjpeg8091.log 2>&1 &
   # ... 8092 fire2 / 8093 fire3 / 8094 fire1 / 8095 fire2
   ```
2. `/home/se8/sentry/config/cameras.json` 扩到 6 路（`e2e-fire` = 8090，`e2e-fire-2..6` = 8091..8095），
   每路 fire + smoke（改前已备份 `cameras.json.bak-*`）。
3. 重启主机服务（`scripts/deploy_host.py`）。

## 分配结果（启动时静态均分，`backend/remote/assignment.py`）
| 节点 | 相机 |
| --- | --- |
| node1 | `e2e-fire`, `e2e-fire-2` |
| node2 | `e2e-fire-3`, `e2e-fire-4` |
| node3 | `e2e-fire-5`, `e2e-fire-6` |

6 路 / 3 节点 → 2/2/2，符合「启动时按数量平均分一次」的设计。

## 观测（290.5 s / 30 样本）
| 节点 | detect | post_ok | detect_error | post_fail | rejected_busy | no_frame | stale | 相机连接 | p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| node1 | 68 | 68 | 0 | 0 | 0 | 0 | 0 | 全程 true | 34.3 |
| node2 | 48 | 48 | 0 | 0 | 0 | 0 | 0 | 全程 true | 31.6 |
| node3 | 92 | 92 | 0 | 0 | 0 | 0 | 0 | 全程 true | 32.3 |

- 合计 **208 次检测 / 290.5 s**（≈ 0.72 次/s），6 路各约每 8.4 s 一次，节奏正常。
- **三节点全程零错误**：`detect_error / post_fail / rejected_busy / stale` 全为 0。
- 日志侧逐路确认：6 路相机都各自产出了 fire 与 smoke 告警（`Camera <id>: fire|smoke detected`）。
- 主机（6 路 + 6 个 MJPEG 源进程）：`main_multi.py` RSS ≈ 263 MB、61 线程、26 fd、158% CPU；
  整机 `%Cpu 24.8 us / 71.8 id`、load ≈ 3.4（16 核）—— 主机仍有余量。

> `no_frame` 在 node2/node3 启动瞬间出现过 2 次（首帧未到），之后归零，属正常预热。

## 结论与 90 路外推
- 3 节点横向扩展链路**真实可用**：分配落位、任务下发、帧采集、推理、结果回传全部打通。
- 每节点当前 ≈ 0.7 次/s（2 路）。按单节点实测容量 37/s（见 perf-tuning），
  90 路（每节点 30 路，约 3.6 次/s）占用约 **10%**，余量充足。
- 本实验用的是同一批测试视频源；**真实 RTSP 相机 / 90 路规模仍需现场验证**（当前无该数量相机）。

## 复现命令
```bash
# 起多个 MJPEG 源（主机），浏览器/节点侧 cv2.VideoCapture("http://172.16.140.200:<port>/stream.mjpg")
cd /home/se8/work/sentry
setsid /home/se8/opt/tpuc/bin/python mjpeg_source.py --video fire1.mp4 --port 8091 </dev/null >/tmp/mjpeg8091.log 2>&1 &
# 改 config/cameras.json 增加相机 -> 重启主机
python scripts/deploy_host.py
# 观测：每节点 GET /health，看 tasks / cameras / stats / latency_ms
timeout 30 bmsec run 1 'curl -s http://127.0.0.1:8700/health'
```
