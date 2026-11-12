# 各算法 VLM 复核提示词（2026-10-10）

## 返回格式契约（先看代码，再写提示词）

链路：小模型告警 → 该类型 `use_vlm=true` 时提交 VLM 复核 → 解析 → **只改 `level`/`reason`** → 推送 `alarm.reviewed`。

| 环节 | 代码 | 关键点 |
| --- | --- | --- |
| 取提示词 | `understander._get_prompt_template("{dtype}_review")` | 优先级：注册表 `vlm_prompt`（= 算法管理页那个输入框）→ `config/vlm_prompts.json` → 代码兜底 |
| 解析 | `understander._parse_safety_response` | 四层：直接 JSON → ```json 代码块 → 第一个 `{...}` → 正则抠字段。**只认 `confirmed` / `confidence` / `reason`** |
| 落库 | `alarm_state.apply_vlm_review` | `confirmed=true` → `level=vlm_alarm`，reason 变 `[VLM 确认] …`；`false` → `level=vlm_ignore`，`[VLM 已排除] …`。**不改 status** |
| 推送 | `webhook.channel.build_event("alarm.reviewed")` | 报文里 `reason` 就是上面那个字符串，`vlm_review` 带原始三段；`alarm.created` 才带图片 |

因此提示词必须要求：① 只输出一个 JSON；② 字段名固定三个；③ `reason` 是一句可直接进通知的中文（≤30 字、不含换行和双引号）。
第 ③ 点还保护了正则兜底：`"reason"\s*[:=]\s*"([^"]*)"` 遇到引号就截断。

## 提示词写法

统一模板（每个算法只替换主题/排除项/示例）：

```
你正在复核一个工业安全监控系统的{topic}检测结果。
请仔细查看图片，判断画面中是否真的有{target}。
注意排除以下误判情况：
- {ex1}
- {ex2}
- {ex3}

confirmed：确认存在{short}时填 true（告警成立，复核结果会推送给值班人员）；判定为误报时填 false。
reason：用一句简短中文写明判断依据（不超过 30 字，不要换行、不要含双引号），该内容会直接出现在推送通知里。
只输出下面这一个 JSON，不要输出任何其他文字，也不要使用 markdown 代码块：
{"confirmed": false, "confidence": 0.9, "reason": "{neg}"}
```

示例给的是**误报**（false）的合法 JSON：万一模型照抄提示词，结果落在「不告警」一侧，是安全方向。

## 覆盖范围

| 位置 | 覆盖 |
| --- | --- |
| 主机 `config/algorithms.json` | fire / smoke / sleep / cigarette / mask / **明火2_3d0be5**（全填 `vlm_prompt`） |
| Win `config/algorithms.json` | fire / smoke / **helmet** / sleep / cigarette / mask |
| `config/vlm_prompts.json` | `fire_review` `smoke_review` `helmet_review` `uniform_review` `sleep_review` `cigarette_review` `mask_review` `明火2_3d0be5_review` + `inspection`（未改） |

要点：`helmet`、`明火2_3d0be5` 之前没有专属提示词，会**兜底到 fire_review**（安全帽复核用明火提示词，明显不对）；现在补齐。
`sleep` 原先只在 `vlm_prompts.json` 有、代码兜底表里没有，也已补齐配置文件路径。

主机 `config/algorithms.json` 就地改（保留主机独有的「明火2」、不引入 Win 的 helmet），备份 `algorithms.json.bak-vlmprompt-<ts>`。

## 验证

- 主机实跑：6 个算法的 `_get_prompt_template("{key}_review")` 都含 `confirmed/confidence/reason`，
  且 **`stored == resolved`**（算法管理页保存的那份就是复核实际用的那份）。
- 解析契约实测：
  - 纯 JSON → `confirmed=True, conf=0.93` → `level=vlm_alarm`，`reason=[VLM 确认] 画面中部可见明显火焰`
  - ```json 代码块 → `confirmed=False, conf=0.88` → `level=vlm_ignore`，`reason=[VLM 已排除] 红色灯光反光，非明火`
  - 前后有闲聊文字 → 仍能抠出 JSON 并正确落地
  - 完全无法解析 → 返回 `{"error": ...}`，不改记录（安全）
- `pytest tests` 744 passed。

## 待确认（重要）

**当前 VLM 复核是关的**：主机与 Win 的 `config/algorithms.json` 里所有类型 `defaults.use_vlm` 都是 `false`，
`global.json` 的 `vlm_inspection_interval` 也是 `0`。也就是说提示词配好了但链路不会触发。
主机 `.env` 已配好百炼（`BAILIAN_API_KEY` / `BAILIAN_MODEL`），一旦开启即可实际调用。