# 2026-10-08 帧契约核验：worker 实际推理帧 = 证据帧 = VLM 帧

目标（active goal 待办 1）：确认 worker 回传的「实际推理帧」与主机落盘证据帧 / snapshot
同源，并澄清「多帧检测时 VLM 用哪一帧」。

## 结论：已核验，一致

### 1. worker 回传的就是实际推理帧
`worker/detect.py` `DetectRunner.run()`：
- `preprocess(frame, ...)` → `runner.infer([inp])` 用的是入参 `frame` 数组；
- 回传 `"frame_jpeg_b64": self._encode(frame)` 用**同一个 `frame` 对象**编码，
  无裁剪/缩放/换帧。

### 2. 主机侧同源链路
`backend/remote/remote_detector.py::on_worker_result`：
- `frame = self._decode_frame(payload["frame_jpeg_b64"])`（worker 实际推理帧）；
- 同一 `frame` 传入 `multi_detector._handle_standard_detection(camera_id, dtype, frame, result, schedule)`。

`detector_core._handle_standard_detection`：
- 命中采样帧 → `encode_frame_to_jpg(frame, quality=frame_quality, draw_ts=..., timestamp=now)`
  → `camera_manager.add_detection_frame(...)`（证据序列，`maxlen = verification_frame_count × consecutive_required`）；
- 触发时 `result["detection_frames"] = camera_manager.get_detection_frames(...)`（整段序列）；
- VLM：`vlm_frames = result["detection_frames"][-MAX_VLM_REVIEW_FRAMES:]`（默认最后 5 帧）。

`backend/main_multi.py`：
- 证据落盘 `_save_detection_frames_async(record_id, result["detection_frames"])` —— 与 VLM 用的是**同一个 list**；
- `snapshot` 由触发帧 `frame` 标注而来，与序列同源。

### 3. 多帧语义（回答用户疑问）
- 「多帧检测」= `verification_frame_count × consecutive_required` 轮/帧累积成**检测序列**；
- VLM 拿到的是**该序列最后 ≤5 帧（多帧）**，不是单帧，也不是缓存里其它帧；
- VLM 帧与证据帧是**同一批 bytes**（同一 `detection_frames` 元素），逐字节一致；
- 本地路径与 remote 路径共用 `_handle_standard_detection`，Windows 本地 = SE8 remote 语义。

## 回归测试
新增 `tests/test_remote_detector.py::test_vlm_multiframe_sequence_matches_evidence_frames`：
- 3 轮 detect（`verification_frame_count=1`, `consecutive_required=3`, `use_vlm=True`），
  每轮回传不同背景色的 worker 帧；
- 断言 VLM 收到 3 帧、与证据序列逐像素完全一致、且按顺序对应 worker 回传帧。

Windows 侧：`python -m pytest -q` → **535 passed**（4 个既存 FastAPI on_event 警告）。

## 文档
- spec §13.1 新增决策 5「帧契约与『检测序列』语义（VLM 帧 = 证据帧）」。

## 备注
- 证据帧相对 worker 原始 JPEG 会**重编码（frame_quality）并叠加时间戳**，故与 worker 原始
  字节非逐字节相等；但 VLM 帧与证据帧同为这批重编码后的 bytes，二者逐字节一致——这正是
  「VLM 看到的图 = 落盘证据图」的验收点。
