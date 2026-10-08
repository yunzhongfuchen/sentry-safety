# bmodel 转换记录（Plan 3 Task 2）

日期：2026-10-08　主机：SE8 `se8@192.168.0.111`（x86_64，venv `~/opt/tpuc` = TPU-MLIR v1.7-20240419）

## 结论
`yolo11s_v5_std.onnx`（[1,3,640,640] f32 → [1,8,8400] f32）已在主机 tpuc venv 转成 BM1684X bmodel：

| 产物 | 大小 | 量化 | 校验 |
| --- | --- | --- | --- |
| `out/yolo11s_v5_std_f16.bmodel` | 22,222,104 B | f16 | npz compare PASSED（f16/f32 输出均 SIMILAR） |
| `out/yolo11s_v5_std_int8.bmodel` | 14,254,815 B | int8（默认对称） | 末端 `output0_Concat_f32` NOT_SIMLIAR（cos 0.727）→ 暂不用，待 Task 8 用 qtable 调 |

阶段一先上 **f16**：体积可接受且与 f32 参考数值一致。

## 完整命令（主机 `~/work/sentry`）
```bash
source ~/opt/tpuc/bin/activate

# 1) 校准集：从本地烟火视频抽 120 帧（3 段 × 40 帧，覆盖正/负样本）
#    cv2 抽帧脚本见本记录末尾
ls cali | wc -l        # 120

# 2) onnx → mlir（注意：mean/scale 只是记录到模型的 Input op，**不会**变成 bmodel 里的算子）
model_transform.py --model_name yolo11s_v5_std --model_def yolo11s_v5_std.onnx \
  --input_shapes [[1,3,640,640]] --mean 0,0,0 --scale 0.00392156862745098,0.00392156862745098,0.00392156862745098 \
  --pixel_format rgb --output_names output0 \
  --test_input cali/fire1.mp4_00120.jpg --test_result out/yolo11s_v5_std_top.npz \
  --mlir out/yolo11s_v5_std.mlir
# → 254 compared / 254 passed，cosine 1.000000

# 3) 校准表（位置参数是 mlir，不是 --model_def！）
run_calibration.py out/yolo11s_v5_std.mlir --dataset cali --input_num 100 -o out/yolo11s_v5_std_cali_table
# → 261 行；主机 CPU 上约 8 分钟

# 4) 部署
model_deploy.py --mlir out/yolo11s_v5_std.mlir --quantize f16 --chip bm1684x \
  --test_input cali/fire1.mp4_00120.jpg --test_reference out/yolo11s_v5_std_top.npz \
  --model out/yolo11s_v5_std_f16.bmodel
model_deploy.py --mlir out/yolo11s_v5_std.mlir --quantize int8 --calibration_table out/yolo11s_v5_std_cali_table \
  --chip bm1684x --test_input cali/fire1.mp4_00120.jpg --test_reference out/yolo11s_v5_std_top.npz \
  --model out/yolo11s_v5_std_int8.bmodel
```

## 关键发现 1：bmodel 内部**没有**归一化算子
`bmodel_dis --format mlir out/yolo11s_v5_std_f16.bmodel` 的第一条 op 是 `dma.tensor` 直接把输入喂给第一个 Conv，
**没有 /255**；int8 版本开头是 `arith.mul %R0, C255.0`（把归一化输入量化到 int8 域）。
tpu-mlir 自己的校验器（`model_deploy._prepare_input_npz` → `preprocess.run()`）也是先 `(x - mean) * scale` 再喂 bmodel。
⇒ **worker 必须自己做 /255**：`config/bmodels.json` 里写 `pixel_scale: 0.00392156862745098`，
`worker/preprocess.py` 在量化前先乘该系数（见该文件「输入域约定」）。

## 关键发现 2：`bmrt_launch_tensor_ex` 是异步的
libsophon 头文件原文：*“After calling this API, inference on TPU is launched. And the CPU program
will not be blocked. **bm_thread_sync should be called to make sure inference finished**.”*
不 sync 时 `bm_memcpy_d2s` 会读到没写完的输出：同一帧同一输入重复跑会**时对时错**
（实测 3 次里 1 次得到正确的 fire 0.687/smoke 0.79，另 1 次得到近 bias 的“无检出”输出）。
修复：`worker/bmrt_runner.py` 在 launch 之后调用 `bm_thread_sync(bm_handle)`（见该文件 docstring）。

## 参数踩坑
- `model_transform.py` 不接受 `--keep_aspect_ratio False` / `--channel_format nchw` 这种写法（"False" 会被当成
  未知参数塞进 mean/scale 解析里报 `could not convert string to float: 'F'`）；默认就是 `keep_aspect_ratio=false` +
  `channel_format=nchw`，不用传。
- `run_calibration.py` 的 mlir 是**位置参数**。
- tpu-mlir 1.7 的 `model_deploy.py` **没有** `--high_precision`（int8 精度不足时要走 `--quantize_table` 做混合精度）。

## 抽帧脚本（主机，tpuc venv 的 cv2）
```python
import cv2, glob, os
out = "/home/se8/work/sentry/cali"
for path in sorted(glob.glob("/home/se8/work/sentry/fire*.mp4")):
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); step = max(1, n // 40)
    i = 0
    while len(glob.glob(out + "/*.jpg")) < 120:
        ret, frame = cap.read()
        if not ret: break
        if i % step == 0: cv2.imwrite(f"{out}/{os.path.basename(path)}_{i:05d}.jpg", frame)
        i += 1
    cap.release()
```

## 下一步
- Task 3 精度门：node bmodel 输出 vs 主机 onnxruntime 输出（同一 resize+/255 预处理）的框级比对；
- int8 若要用，先建 `quantize_table` 把末端 Concat/Sigmoid 抬到 f16。
