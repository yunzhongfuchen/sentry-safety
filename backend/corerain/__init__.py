"""鲲云 N460H 加速卡适配。

职责边界：
- 卡侧（soc_side）：视频硬解 + YOLO 推理 + 后处理，代码在 ``soc_patch/`` 下，
  作为官方 ``rbdemos_460h`` 示例工程的补丁使用；
- 主机侧（本包）：
  - ``receiver.py`` 接收 SoC POST 回来的检测框；
  - ``bridge.py`` 把检测框注入既有告警链路（规则引擎 / VLM 复核 / 落库均复用）。

未设置 ``CORERAIN_STREAMS`` 环境变量时，本包不会被加载，Windows 与算能
BM1684X 路径完全不受影响。
"""
