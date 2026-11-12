# best.pt / yolov8s-pose 转换与部署（2026-10-09）

## 结论
| 逻辑模型 key | 权重 | 类别 | bmodel（BM1684X, f16） | 绑定算法 |
| --- | --- | --- | --- | --- |
| `yolo11s_joint` | `best.pt` | 0=face_mask 1=face 2=fire 3=smoke 4=cigarette | `best_f16.bmodel`（22,222,096 B） | fire(class2) / smoke(class3) |
| `yolov8s-pose` | `yolov8s-pose.pt` | 0=person（17 关键点） | `yolov8s-pose_f16.bmodel`（26,604,696 B） | sleep(yolo_pose) |

- `best.pt` 是自定义 `JointDetectionModel`（训练名 `yolo11s_mask_fire_cigar_joint_640`），
  ckpt 反序列化需要 `joint_trainer` 模块；架构是标准 yolo11s Detect 头。
- `helmet` 仍绑 `yolo11s_v4_std`（`yolo11s_v5_std.pt` / `yolo11s_v5_std_f16.bmodel`），
  因为 best.pt 没有 helmet 类。
- `mask` / `cigarette` 维持原模型未动（best.pt 也能覆盖，待确认后再切）。

## 复现
### 1) Windows 导出 onnx
```powershell
# best.pt 需要 custom 模块；用一个同名桩模块放进 PYTHONPATH 即可反序列化
#   joint_trainer.py:  from ultralytics.nn.tasks import DetectionModel
#                      class JointDetectionModel(DetectionModel): pass
$env:PYTHONPATH="<桩目录>"
python scripts/export_onnx.py --weights C:\Users\12800\Desktop\best.pt --out weights\best.onnx
python scripts/export_onnx.py --weights weights\yolov8s-pose.pt --out weights\yolov8s-pose.onnx
```
产物：`best.onnx` [1,3,640,640] → [1,9,8400]；`yolov8s-pose.onnx` [1,3,640,640] → [1,56,8400]；
opset 12，`onnx.checker` 通过，同名 `.meta.json` 记录类别名。

### 2) SE8 主机转 bmodel（tpuc venv）
```bash
source ~/opt/tpuc/bin/activate && cd ~/work/sentry
model_transform.py --model_name best --model_def best.onnx \
  --input_shapes "[[1,3,640,640]]" --mean 0,0,0 \
  --scale 0.00392156862745098,0.00392156862745098,0.00392156862745098 \
  --pixel_format rgb --output_names output0 \
  --test_input cali/fire1.mp4_00000.jpg --test_result out/best_top.npz --mlir out/best.mlir
model_deploy.py --mlir out/best.mlir --quantize f16 --chip bm1684x \
  --test_input cali/fire1.mp4_00000.jpg --test_reference out/best_top.npz \
  --model out/best_f16.bmodel
# pose 同理：--model_name yolov8s-pose --model_def yolov8s-pose.onnx → out/yolov8s-pose_f16.bmodel
```
两处 npz compare 均 PASSED（best: 254/254，pose: 213/213）。

### 3) 推到 3 个节点
```bash
for n in 1 2 3; do for m in best_f16.bmodel yolov8s-pose_f16.bmodel; do
  bmsec pf $n /home/se8/work/sentry/out/$m /tmp/$m
  bmsec run $n "sudo mv -f /tmp/$m /opt/sentry-worker/models/$m && sudo chmod 644 /opt/sentry-worker/models/$m"
done; done
```

### 4) 主机配置
- `config/models.json`：新增 `yolo11s_joint`（file `best.pt`）。
- `config/bmodels.json`：新增 `yolo11s_joint.bm1684x` = `best_f16.bmodel`；
  `yolov8s-pose.bm1684x` = `yolov8s-pose_f16.bmodel`（`pixel_scale=1/255`）。
- `config/algorithms.json`：fire / smoke 的 `model_key` → `yolo11s_joint`、`model_path` → `best.pt`（rule 的 class 仍为 2/3）。
- `weights/best.pt`、`weights/yolov8s-pose.pt` 已放到主机 `weights/`。
- 备份：`config/{models,bmodels,algorithms}.json.bak-20261009-115339`。

重启主机后自动重下发 TaskSpec；3 个节点 `loaded_models` 均含
`best_f16.bmodel`，fire/smoke 告警正常，主画面检测框正常，p50 时延约 33 ms。

## 已知限制：pose 在 worker 侧还不能跑
`worker/postprocess.decode_yolo` 只解码 `4+nc` 的检测头；pose 的 `[1,56,8400]`
（4 框 + 1 类置信 + 17×3 关键点）会被当成 52 类解码。`WorkerDetector.run` 也从不产出
`pose_subjects`，而 `RemoteDetector._build_result` 对 `yolo_pose` 只认 `pose_subjects`。
因此：**`yolov8s-pose_f16.bmodel` 已转换/部署/登记，但 sleep（睡岗）在 BM1684X 上仍无法推理**。
若开启 sleep，worker 会白跑一次推理并返回空姿态，主机侧不会告警（也不会崩）。
后续需要在 worker 侧实现 pose 解码 + 睡岗判定（迁移 `backend/safety_detection/sleep_detect.py` 的逻辑）。

## 顺带修复
`scripts/export_onnx.py` 原来用 `os.replace` 把 ultralytics 写在权重同目录的 onnx 挪到 `--out`，
当权重在别的盘（如桌面 C: → 仓库 D:）时会 `WinError 17`；改为 `shutil.move`。
