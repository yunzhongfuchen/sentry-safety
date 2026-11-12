#!/bin/bash
# 编译 sentry-safety 九类检测模型（N460H 加速卡可用）
#
# 前置条件：
#   1. rbcc-env 镜像（rbcc 1.2.4）：docker load < rbcc_env_v2.5.2.tar.gz
#   2. 工作目录挂到容器 /w，内含：
#        models/yolo11s_joint9v3_9cls_640.onnx   ultralytics 导出的原始 ONNX
#        calib_npy/                               .npy(1,640,640,3,float32,0~1) + quant.txt
#        onnx_to_u8.py                            同目录
#   3. 脚本会自行把标定集转成 uint8（calib_u8/）
#
# 用法：docker run --rm --entrypoint /bin/bash -v <workdir>:/w rbcc-env:v2.5.2 \
#         -lc 'bash /w/rbcc_build.sh'
#
# 产物：rbo/yolov11s_joint9.rbo
#   文件名必须严格等于 soc_side 里 REGISTER_YOLO_POST("yolov11s_joint9.rbo", ...)
#   的注册键，否则卡侧后处理不会启用（表现为「推理有帧率但永远无框」）。
set -e

source /opt/miniforge/etc/profile.d/conda.sh
conda activate rbcc
export LIBRBCC_PATH=/opt/librbcc
export LD_LIBRARY_PATH=/opt/librbcc:$LD_LIBRARY_PATH
export PYTHONPATH=/opt/librbcc:$PYTHONPATH
export PATH=/opt/librbcc/bin:$PATH

cd /w

# 1) 标定集转 uint8 0~255（必须与改造后的 uint8 输入图同 dtype；
#    若拿 uint8 标定去喂 float32 输入的图，PTQ 会报
#    "Input type (unsigned char) and bias type (float) should be the same"）
python - <<'PY'
import os, shutil
import numpy as np

src = "/w/calib_npy"
dst = "/w/calib_u8"
os.makedirs(dst, exist_ok=True)
files = [f for f in sorted(os.listdir(src)) if f.endswith(".npy")]
for f in files:
    a = np.load(os.path.join(src, f))
    b = np.clip(np.rint(a.astype(np.float32) * 255.0), 0, 255).astype(np.uint8)
    np.save(os.path.join(dst, f), b)
if os.path.exists(os.path.join(src, "quant.txt")):
    shutil.copy(os.path.join(src, "quant.txt"), os.path.join(dst, "quant.txt"))
print("calib_u8:", len(files), "files")
PY

# 2) ONNX 前置 Cast/Mul/Transpose，把输入改成 uint8 NHWC
python onnx_to_u8.py \
    models/yolo11s_joint9v3_9cls_640.onnx \
    models/yolo11s_joint9v3_9cls_640_u8.onnx

# 3) PTQ + 编译
rbcc gen \
    --onnx models/yolo11s_joint9v3_9cls_640_u8.onnx \
    --rbo rbo/yolov11s_joint9.rbo \
    --data-dir calib_u8 \
    --channel-last True \
    --quantize True \
    --observer hist \
    --max-num 120

echo "=== done: rbo/yolov11s_joint9.rbo ==="
