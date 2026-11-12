# 模型替换：best.pt → best_clean.pt（2026-10-10）

## 结论

`yolo11s_joint`（fire / smoke 等使用）的 BM1684X 权重由 `best_f16.bmodel` 换成
`best_clean_f16.bmodel`；逻辑 key、类别顺序、算法规则（class 2=fire / class 3=smoke）**全部不变**。

| 项 | 旧 | 新 |
| --- | --- | --- |
| 训练权重 | `best.pt` 19,172,563 B | `best_clean.pt` 19,202,293 B |
| 架构 | `joint_trainer.JointDetectionModel`（需桩模块反序列化） | `ultralytics.nn.tasks.DetectionModel`（标准，无需桩） |
| 输出 | `[1,9,8400]`（5 类） | `[1,9,8400]`（5 类） |
| bmodel | `best_f16.bmodel` 22,222,096 B | `best_clean_f16.bmodel` 22,222,112 B |

类别：`0=face_mask 1=face 2=fire 3=smoke 4=cigarette`（一致）。

## 训练指标对比（同一验证集）

| 权重 | P | R | mAP50 | mAP50-95 |
| --- | --- | --- | --- | --- |
| `best.pt` | 0.9149 | 0.8648 | 0.9138 | 0.6146 |
| `best_clean.pt` | 0.8687 | 0.8424 | 0.8703 | 0.5905 |

`best_clean` 整体略低（mAP50 −0.043），cls_loss 更低（0.554 vs 0.595）。
按现场要求「用干净数据重训」替换；若更看重指标可随时换回（旧 bmodel 仍留在节点上）。

## 步骤（可复现）

1. Windows 导出 onnx：
   ```powershell
   python scripts/export_onnx.py --weights C:\Users\12800\Desktop\best_clean.pt --out weights\best_clean.onnx
   ```
   → `[1,9,8400]`，opset 12，metajson 记录类别。
2. 上传主机 `~/work/sentry/best_clean.onnx`（md5 `be0fe6570bbcc5c85bf406500bee7ca2`）。
3. 主机 tpuc 转 bmodel（校准图沿用 `cali/fire1.mp4_00000.jpg`）：
   ```bash
   source ~/opt/tpuc/bin/activate && cd ~/work/sentry
   model_transform.py --model_name best_clean --model_def best_clean.onnx \
     --input_shapes "[[1,3,640,640]]" --mean 0,0,0 \
     --scale 0.00392156862745098,0.00392156862745098,0.00392156862745098 \
     --pixel_format rgb --output_names output0 \
     --test_input cali/fire1.mp4_00000.jpg --test_result out/best_clean_top.npz --mlir out/best_clean.mlir
   model_deploy.py --mlir out/best_clean.mlir --quantize f16 --chip bm1684x \
     --test_input cali/fire1.mp4_00000.jpg --test_reference out/best_clean_top.npz \
     --model out/best_clean_f16.bmodel
   ```
   精度：onnx↔mlir `npz compare PASSED`（254/254）；mlir↔bmodel `[Success]`（tolerance 0.99,0.90）。
   bmodel md5 `f4cc78074abb37a5699b09f9ba69408a`。
4. 推 3 节点 `/opt/sentry-worker/models/best_clean_f16.bmodel`（md5 三节点一致）。
5. 主机配置：
   - `config/bmodels.json`：`yolo11s_joint.bm1684x.file` → `best_clean_f16.bmodel`；
   - `config/models.json`：`yolo11s_joint.file` → `best_clean.pt`、`file_size` → 19202293。
   - 备份：`config/{bmodels,models}.json.bak-<ts>`。
   - `algorithms.json` 不用改：`model_path` 由 `models.json` 的 `file` 自动注入（`detection_registry` L406/L422）。
6. 重启 3 节点 `sentry-worker` + 主机（自动重下发 TaskSpec）。

## 上线验证

- 节点 TaskSpec 引用 `best_clean_f16.bmodel`；三节点 `loaded_models` 含新 bmodel；`detect_error=0`。
- `fire` / `smoke` 正常触发（各自 19 次/分钟级窗口），同帧可同时命中 fire+smoke；
  mask / sleep / 明火2 均正常。
- 稳态 60s：`detect=172, detect_error=0, post_fail=0, rejected_busy=0`（node1）。
- 主机重启窗口内的一次性 `post_fail` / `rejected_busy` 属正常（结果回传打在主机下线期间 + 新模型首次加载慢）。

## 备注

- 旧 `best_f16.bmodel` **保留**在节点上（回滚用）。worker 内存里可能仍挂着它，下次重启 worker 即卸载。
- Win 侧：`best_clean.pt` 已放入 `weights/`；Win 的 `config/models.json` 无 `yolo11s_joint` 条目，
  fire/smoke 在 Win 本地仍走 `yolo11s_v4_std`，本次替换**不影响 Win**。
  若要 Win 本地也用新权重，需在 Win 的 `models.json` 增加 `yolo11s_joint` 并改算法 `model_key`。