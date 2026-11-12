# 算法冷却时间统一改为 30 分钟（2026-10-10）

## 改动

所有算法的 `cooldown` 由 60s → **1800s（30 分钟）**，两层都改：

| 层 | 文件 | 说明 |
| --- | --- | --- |
| 运行配置 | `config/algorithms.json` 各类型 `defaults.cooldown` | 实际生效的取值（主机 6 类 / Win 6 类） |
| 代码默认 | `backend/detection_registry.py`：`UNIVERSAL_DEFAULTS` + `DEFAULT_DETECTION_TYPE_REGISTRY` 6 处 | 新建算法、缺失类型兜底时也用 1800 |

- 主机：`config/algorithms.json` 就地替换（6 处）；`backend/detection_registry.py` 上传覆盖。
  备份 `config/algorithms.json.bak-cooldown-<ts>`。
- 主机该文件含运行期新增的「明火2」、且没有 helmet，**不能直接用 Win 的版本覆盖**，只能就地改。
- 摄像头级无 `cooldown` 覆盖（`config/cameras.json` 0 处），因此全部继承默认值。

## 语义提醒（重要）

本系统的 `cooldown` 不只是「抑制重复告警」，而是**在冷却期内该「摄像头 × 算法」完全不参与调度**：
- `_process_remote_camera` / `get_due_types` 都会把冷却中的类型排除，**不下发检测**；
- 也就是说某路某算法报警一次后，接下来 30 分钟内该类型既不再检测、也不会出现在监控页的检出去里
  （预览框 `preview_types` 是独立链路，不受影响）；
- 触发点会把 `_cooldowns[cam][dtype]` 置为当前时间（VLM 注入告警同样如此）。

按 90 路 × 6 类型估算，告警记录上限从「每分钟级」降到「每路每类型 ≤ 2 条/小时」。

## 验证

- 90 路 × 全部启用类型的实际 schedule：`distinct cooldowns = [1800]`。
- `pytest tests` **744 passed**（同步更新 4 处断言：`test_config_registry.py` 2 处、`test_detection_registry.py` 2 处；
  其余测试里的 `cooldown=60` 是各自 fixture 的显式值，与默认值无关，未动）。
- 主机重启后检测/告警链路正常（mask、明火2 等继续产生记录），节点 `detect_error=0`。