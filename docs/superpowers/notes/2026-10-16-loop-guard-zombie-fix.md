# 事件循环守护：根治"进程活着但 API 已死"的僵死（2026-10-16）

## 现象

旧主机进程（PID 3764306，10-10 16:34 启动，跑了 5 天 17 小时）出现"半死"：

- `8111` 已无监听，`curl /status` 返回 `000`；
- 但进程仍在，87 个 Python 线程还在跑，预览日志每 5 秒仍在刷 `display FPS: 15`；
- `SIGTERM` 无效（既不退出也不打印 `Shutting down...`），只能 `kill -9`；
- `systemd` 的 `Restart=always` 覆盖不到——因为进程根本没有退出。

## 根因

1. `uvicorn.run(app, ...)`（`backend/main_multi.py:2441`）在主线程跑 asyncio 事件循环；
   启动时 `run_in_executor(None, _do_startup)` 创建一个**默认 `ThreadPoolExecutor`**，
   其工作线程是**非 daemon** 的。
2. 事件循环因某处未捕获异常/长时间阻塞而停止服务（监听 socket 关闭 → API 变 `000`）。
   触发窗口在 `10:05–10:06`：一分钟内连续切了 4 次主画面（`11→05→09→11`），
   每次切换都会在事件循环上做阻塞式"注册/打开流 + 协调本地解码"。
3. 循环停止后，主线程走到 `__main__` 末尾；解释器退出前必须等非 daemon 线程结束，
   而这些线程（线程池 + 大量失联源的重连）卡在阻塞式打开视频流上，永不结束
   → **进程退不出去**。同时 daemon 线程（预览、探测）照常跑，于是"预览还在、API 已死"。
4. `SIGTERM` 无效：uvicorn 注册的信号处理器只是置标志位，交给已经死掉的循环处理。

关键证据：旧日志最后一条非 FPS 记录停在 `10:06:24` 切主画面，此后到被杀只剩 `display FPS`；
shutdown 回调第一句 `log_message("Shutting down...")`（`main_multi.py`）从未出现。
排除项：fd 仅 43 / limit 65535，日志中 `EMFILE`/`MemoryError`/`asyncio` 关键字计数全为 0。

## 变更

### 新增 `backend/loop_guard.py`

- `install_faulthandler()`：`faulthandler.enable()` + 注册 `SIGUSR1`，
  可 `kill -USR1 <pid>` 手动抓所有线程栈（属主 dump 到 `/tmp/sentry-faulthandler.log`）。
- `LoopGuard`：事件循环心跳 + 独立看门狗线程。心跳协程每秒刷新时间戳；
  看门狗线程发现停滞超过阈值就 **dump 全线程栈并 `os._exit(1)`**，交 systemd 重新拉起。
  阈值/宽限期可由环境变量覆盖：`SENTRY_LOOP_STALL_SECONDS`（默认 120）、
  `SENTRY_LOOP_GRACE_SECONDS`（默认 180）。退出动作与时间源可注入，便于单测。

### 改 `backend/main_multi.py`

- `startup()` 顶部调用 `_start_loop_guard()`（心跳协程 + 看门狗线程）。
- `__main__`：`install_faulthandler()`；`uvicorn.run` 包 `try/finally`，
  **无论正常返回还是异常退出，`finally` 里 `logging.shutdown()` 后 `os._exit(code)`**，
  彻底杜绝"非 daemon 线程吊住进程"的僵死。
- 把事件循环上的**阻塞调用挪到线程**（`asyncio.to_thread`），消除循环被拖住的风险：
  - 主画面切换：`select_main_camera` 的 `set_main_camera`
  - 快照按需解码：`camera_snapshot` 的 `_reconcile_local_decode`
  - 摄像头启停：`enable_camera`/`disable_camera`/`update_camera_config`/`add_camera` 的
    `start_camera`/`stop_camera`/`set_camera_source`
  - 新增/删除/切源后重选主画面：`set_main_camera`
  - 远端任务重下发：6 处 `_push_remote_camera_config`（内部含对 worker 的 HTTP 调用）

## 验证（主机 se8@192.168.0.111）

- `py_compile` 通过；`tests/test_loop_guard.py` 本地 6 项全过（纯标准库，Win/Linux 均可跑）。
- 重启后 `/status` = `200`，日志出现 `Event-loop guard started (stall>120s, grace=180s)`。
- 看门狗强退实测：独立进程 `stall_seconds=2`，循环 2 秒无心跳 → 打印
  `Event loop stalled ...; forcing process exit`、dump 全线程栈、进程 `exit=1`。
- `SIGUSR1` 实测：对在跑的服务 `kill -USR1 <pid>`，`/tmp/sentry-faulthandler.log`
  出现 uvicorn 主线程栈。
- 接口回归：`/cameras`、`/cameras/{id}/select|disable|enable` 均返回 success，`/status` 200。

## 运维

- 无需改 systemd 单元；如需调阈值，用 drop-in：
  `systemctl edit sentry-host` → `[Service]` + `Environment=SENTRY_LOOP_STALL_SECONDS=90`。
- 复现停滞时：`kill -USR1 <MainPID>` 抓栈，或看 `/tmp/sentry-loop-stall.log`（看门狗自动 dump）。

## 文件

- 新增：`backend/loop_guard.py`、`tests/test_loop_guard.py`
- 修改：`backend/main_multi.py`