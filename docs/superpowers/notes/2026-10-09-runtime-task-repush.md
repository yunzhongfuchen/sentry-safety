# 2026-10-09 — 运行时算法变更热更新 worker TaskSpec

## 现象

给摄像头新增算法（如「明火2」）后勾选启用，但始终不检测。

## 根因

`TaskSpec` 只在主机启动时 `RemoteManager.start()` 下发一次（`backend/main_multi.py` init）。
运行时通过 `POST /cameras/{id}/config` 改算法只更新了主机侧 `multi_detector` 与
`cameras.json`，**不会重下发 TaskSpec**，于是节点仍跑旧 types：

- 告警路径：worker 没有该类型，不会推理；
- 显示路径：`SelectedCameraDisplay._remote_display_tick` 用 `rd.remote_types_for(camera_id)`
  过滤（= 已下发的 types），新类型被一并排除，连框都不画。

即「主机已启用、worker 未收到」的不一致。诊断时 `config/cameras.json` 里 `e2e-fire`
已含 `明火2_3d0be5`，但 node1 的 `tasks/e2e-fire.json` 仍是 `['fire','smoke','sleep']`。

## 改了什么

- `backend/remote/worker_client.py`：新增 `remove_task(camera_id)` → `DELETE /task?camera_id=`。
- `backend/remote/remote_manager.py`：
  - 抽出 `_build_clients()` / `_ensure_clients()`（`start()` 在无任何可转换相机时会清空
    `_clients`，运行时又出现可下发相机时需重建）。
  - `_pick_node()`：运行时新增远端相机挑负载最轻的节点（并列按配置顺序）。
  - `on_camera_config_changed(camera_config)`：复用与 `start()` 相同的相机级/类型级原子性
    判断——任一 enabled 类型缺 bmodel 则整机保留本地并撤销已有远端任务；否则下发最新 spec
    （沿用原节点，不迁移）。push 失败也回退本地。
- `backend/main_multi.py`：新增 `_push_remote_camera_config(cam)`（未启用远端时空操作），
  在 `update_camera_config` / `batch_camera_config` / `reset_camera_config` /
  `switch_camera_source` / `add_camera` / `delete_camera` 后调用。
- `worker/agent.py`：新增 `DELETE /task` 端点（`handle_remove_task`）——删除落盘 TaskSpec
  并停止该相机采集；token 校验同其他端点。

## 验证（SE8 现场）

- 启动后 node1 `tasks/e2e-fire.json` types = `['fire','smoke','sleep','明火2_3d0be5']`。
- 经 API 关闭明火2 → 节点 spec 变为 `['fire','smoke','sleep']`；
  重新开启 → 立即恢复 `[...,'明火2_3d0be5']`，**无需重启主机或 worker**。
- 主机日志出现 `Camera e2e-fire: 明火2_3d0be5 detected` 且持续复现。

## 兼容性

- Windows 本地模式无 `workers.json` → `remote_manager` 为 None，`_push_remote_camera_config`
  直接返回，行为与改动前一致。
- 单测：`tests/test_remote_manager.py`（+7 运行时用例）、
  `tests/worker/test_worker_agent.py`（+2 DELETE 用例）；全量 693 passed。