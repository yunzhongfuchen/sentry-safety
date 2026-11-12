"""把 ultralytics 导出的 ONNX 改造成「uint8 NHWC 输入」版本。

为什么必须改
------------
鲲云官方 N460H 端到端示例（soc_side）的预处理是固定的：

    NV12 -> libyuv::NV12Scale（拉伸缩放到模型输入尺寸）-> NV12ToRAW（RGB888）
         -> 按 640*640*3 字节直接 D2D 拷贝进模型输入显存

也就是说示例代码假定 **RBO 的输入是 uint8、NHWC、640x640x3**。而 `rbcc gen`
直接编译 ultralytics 导出的 ONNX（输入 [1,3,640,640] float32）时，生成的 RBO
输入类型仍是 float32（实测 bytes=4915200），与示例只写 1228800 字节的 u8 缓冲
完全不匹配：模型拿到的是「1/4 有效 + 3/4 残留」的垃圾数据，表现就是每帧只在
固定位置输出一个 ~0.4 分的框，换成静态画面则一个框都出不来。

改造方式
--------
在 ONNX 头部插入三件事，把「u8 NHWC -> float32 NCHW(0~1)」这一步放进模型内部：

    images_u8(uint8, [1,640,640,3])
      -> Cast(float32)
      -> Mul(1/255)
      -> Transpose([0,3,1,2]) -> 复用原名 "images" 接回原图

这样 `rbcc gen` 编译出的 RBO 输入就是 uint8 NHWC，与示例的预处理天然对齐，
实测量化后精度损失约 1%（YOLOv11 官方 modelzoo 也标注 uint8 / 1x640x640x3）。

用法（在 rbcc-env 容器内）::

    python onnx_to_u8.py /w/models/yolov11s_joint9v3_9cls_640.onnx \
                         /w/models/yolov11s_joint9v3_9cls_640_u8.onnx
"""

import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

IN_NAME = "images_u8"
HW = 640


def convert(src: str, dst: str) -> None:
    model = onnx.load(src)
    graph = model.graph

    old = graph.input[0]
    if len(old.type.tensor_type.shape.dim) != 4:
        raise SystemExit(f"输入不是 4 维，跳过：{old.name}")

    new_input = helper.make_tensor_value_info(IN_NAME, TensorProto.UINT8, [1, HW, HW, 3])
    scale = numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), name="u8_scale")

    nodes = list(graph.node)
    nodes.insert(0, helper.make_node(
        "Cast", [IN_NAME], ["images_f32"], name="u8_cast", to=TensorProto.FLOAT))
    nodes.insert(1, helper.make_node(
        "Mul", ["images_f32", "u8_scale"], ["images_scaled"], name="u8_scale_mul"))
    # 复用原输入名，后面的 Conv 等节点无需改动
    nodes.insert(2, helper.make_node(
        "Transpose", ["images_scaled"], [old.name], name="u8_nhwc_to_nchw",
        perm=[0, 3, 1, 2]))

    del graph.node[:]
    graph.node.extend(nodes)
    del graph.input[:]
    graph.input.append(new_input)
    graph.initializer.append(scale)

    onnx.checker.check_model(model)
    onnx.save(model, dst)
    print(f"saved {dst} input={IN_NAME} uint8 [1,{HW},{HW},3] nodes={len(graph.node)}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    convert(sys.argv[1], sys.argv[2])
