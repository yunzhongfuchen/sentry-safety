# ONNX 导出记录（Plan 3 Task 1）

日期：2026-10-08

## 结论
`weights/yolo11s_v5_std.pt` 已在 **Windows 开发机**（非 SE8 主机）导出为
`weights/yolo11s_v5_std.onnx`，`onnx.checker` 通过。

- 输入：`images` `[1,3,640,640]` float32
- 输出：`output0` `[1,8,8400]` float32（4 框 + 4 类）
- 类别：`0=helmet, 1=no_helmet, 2=fire, 3=smoke`
- opset 12 / ir_version 7 / producer `pytorch 2.13.0`
- 文件 37,932,411 bytes（36.2 MB）

## 复现
```powershell
python scripts/export_onnx.py            # 默认 weights/yolo11s_v5_std.pt → .onnx
```
脚本导出后用 `onnx.checker` 校验，并写 `weights/yolo11s_v5_std.onnx.meta.json`
（输入/输出名、shape、opset、依赖版本、类别名），供主机侧转换与精度门读取。

## 版本
| 组件 | 版本 |
| --- | --- |
| ultralytics | 8.4.53 |
| torch | 2.13.0+cu126（CPU 导出） |
| onnx | 1.23.2 |
| onnxslim | 0.1.98（simplify 由 ultralytics 调用） |

## 踩坑
- ultralytics 8.4.53 导出时自动 AutoUpdate 装了 `onnxruntime-gpu==1.30.0` 并把
  numpy 升到 2.5.3（本机 miniconda 环境）。导出本身用不到 onnxruntime；
  若后续本地 torch 推理异常，回退 numpy 到 2.4.x 即可。
- 权重里 `model.names` 为 `{0:helmet,1:no_helmet,2:fire,3:smoke}`；与
  `config/algorithms.json` 的 fire=class2 / smoke=class3 一致（helmet 用 class1
  即「未戴安全帽」）。
- `dynamic=False`（默认）便于 tpu-mlir 静态编译；`simplify=True` 走 onnxslim。

## 下一步
上传到 SE8 主机 `~/work/sentry/`，在 `~/opt/tpuc` venv 跑 tpu-mlir：
`model_transform` → `run_calibration` → `model_deploy --chip bm1684x --quantize int8`。
