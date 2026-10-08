# 精度门报告（Plan 3 Task 3）

日期：2026-10-08　结论：**PASSED**

## 口径
- 参考：`weights/yolo11s_v5_std.onnx`（onnxruntime CPU，主机 tpuc venv），预处理与 worker 完全一致：
  `cv2.resize(640×640)` 拉伸 → BGR→RGB → `/255` → NCHW f32。
- 候选：节点 1 上 `weights/yolo11s_v5_std_f16.bmodel`（BM1684X），同样的 resize+/255（`pixel_scale`）。
- 帧集：`fire1/2/3.mp4` 各确定性抽 13 帧，共 **39 帧**（23 帧有检出、16 帧为空场景），conf_floor=0.3。
- 匹配：同类别贪心匹配 IoU≥0.5；判定阈值 召回/精确率 ≥0.95、平均 score 偏差 ≤0.05、正样本帧零漏检。
- 为什么不用 `.pt` 当参考：ultralytics 跑 `.pt` 用 letterbox，而 worker/主机 `_preprocess` 用拉伸 resize
  （spec D5），坐标体系不同会把「转换/量化」之外的偏差算进来；用同预处理的 ONNX 才隔离出转换损失。

## 结果
```json
{
  "frames_compared": 39,
  "frames_missing_on_candidate": [],
  "ref_boxes": 32,
  "cand_boxes": 32,
  "matched": 32,
  "recall": 1.0,
  "precision": 1.0,
  "mean_score_dev": 0.0079,
  "max_score_dev": 0.0659,
  "frames_with_miss": 0,
  "miss_details": [],
  "matched_per_class": {"3": 23, "2": 9}
}
```
- 32 个参考框全部匹配，0 漏检、0 多检；平均置信度偏差 0.0079，最大 0.066（f16 尾数精度范围内）。
- 类别分布：smoke(class 3) 23 个、fire(class 2) 9 个；空场景 16 帧两侧都无框（无误报）。

## 复现
```bash
# 主机（/home/se8/work/sentry）
~/opt/tpuc/bin/python precision_gate.py frames --source fire1.mp4 fire2.mp4 fire3.mp4 --out gate_frames --count 40
~/opt/tpuc/bin/python precision_gate.py reference --frames gate_frames --onnx yolo11s_v5_std.onnx --conf 0.3 --out ref.json
# 推送 gate_frames/ + node_bmodel_probe.py 到节点后（节点上）
PYTHONPATH=/opt/sentry-worker:/opt/sophon/sophon-opencv_0.12.0/opencv-python python3 /tmp/node_bmodel_probe.py \
    /opt/sentry-worker/models/yolo11s_v5_std_f16.bmodel /tmp/gate_frames/*.jpg --conf 0.3 \
    --pixel-scale 0.00392156862745098 --json-out /tmp/cand.json
PYTHONPATH=/opt/sentry-worker python3 /tmp/precision_gate.py compare /tmp/ref.json /tmp/cand.json
```
后续若换 int8 或其它模型，重跑同样 4 步即可；`tools/precision_gate.py` 的 `compare` 会返回退出码 1 表示不达标。
