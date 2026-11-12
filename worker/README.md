# sentry-worker（BM1684X 节点侧）

主机编排、节点纯推理。worker 只认主机下发的 TaskSpec（`config/algorithms.json` / `cameras.json` / `models.json`
→ 主机 `build_task_spec()`），自身**零硬编码**。

## 依赖（节点已自带，无需联网）
- `libsophon 0.5.1`：`/opt/sophon/libsophon-current/lib/libbmrt.so`（ctypes 直连，不用 sophon-sail）
- `sophon-opencv 0.12.0`：`PYTHONPATH=/opt/sophon/sophon-opencv_0.12.0/opencv-python`（RTSP 解码 + JPEG 编码）
- Python 3.8 + numpy（已装）

## 目录
| 路径 | 说明 |
|---|---|
| `/opt/sentry-worker/worker/agent.py` | 服务入口（systemd 启动它） |
| `/etc/sentry-worker/worker.json` | 配置：`token`、`host_url`(主机回调地址)、`port`、`task_dir`、`max_concurrency`、`max_inflight`(在途上限，超出快速返回 `busy`)、`jpeg_quality` |
| `/var/lib/sentry-worker/tasks/*.json` | 主机下发的 TaskSpec（重启自恢复） |
| `/opt/sentry-worker/models/` | bmodel 存放处（TaskSpec 里的 `bmodel` 字段为文件名） |
| `/etc/systemd/system/sentry-worker.service` | systemd 单元 |

## 检测类型与后处理
- `yolo_box` / `yolo_relation`：`worker/postprocess.decode_yolo` 解码检测头，回传 `raw_by_model`。
- `yolo_pose`：`worker/pose.decode_yolo_pose` 解码姿态头（框 + 17×3 关键点）+ 睡姿判定，
  回传 `pose_subjects`（主机 `backend/remote/result.pose_result_from_subjects` 包装成标准 result）。
  纯 numpy，不依赖 ultralytics；`kpt_shape` 可由 TaskSpec 覆盖（默认 `(17,3)`）。

## TaskSpec 的两段类型
- `types`：该相机**已启用**的算法（主机告警采样只会请求这些）。
- `preview_types`（可选）：**已转换但未启用**的算法，仅供监控页主画面画框预览。
  `/detect` 接受 `types ∪ preview_types`；`preview_types` 里的类型缺 bmodel 时直接省略。
  两者结构完全一致（`models[]` / `post_process` / `roi` …），由 `worker/taskspec.validate` 同等校验。

## 端点
- `POST /task`（`X-Worker-Token`）：下发 TaskSpec
- `DELETE /task?camera_id=`（`X-Worker-Token`）：撤销该相机 TaskSpec 并停止采集（相机删除/改回本地推理）
- `POST /detect`（`X-Worker-Token`）：**立即 ack**，随后后台推理并把结果 POST 回 `{host_url}/api/worker/result`
- `GET /health`：健康检查（无需 token）
- `POST /heartbeat`：心跳 ack

## 常用运维
```bash
systemctl status sentry-worker
journalctl -u sentry-worker -f
curl -s http://127.0.0.1:8700/health | python3 -m json.tool
systemctl restart sentry-worker
```

## 自检（无需主机）
```bash
cd /opt/sentry-worker && PYTHONPATH=$PWD:/opt/sophon/sophon-opencv_0.12.0/opencv-python \
  python3 scripts/node_bmrt_selftest.py /opt/sentry-worker/models/<x>.bmodel
```
注意：分发包里只有 `worker/`，自检脚本在仓库的 `scripts/` 下，需单独推送。

## 排障
- `libbmrt 加载失败` → 确认 `/opt/sophon/libsophon-current/lib/libbmrt.so` 存在；
- `结构体布局不符` → worker 编译期假设与节点 libsophon 版本不一致，先跑 `scripts/node_bmrt_selftest.py`；
- `/detect` 返回 503/无结果 → 看 `journalctl`，多为 `host_url` 未配、采集未连上（`/health` 里 `connected:false`）。
