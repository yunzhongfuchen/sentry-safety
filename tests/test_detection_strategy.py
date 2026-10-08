"""检测调度策略选择测试（detection_strategy: auto/parallel/serial）。

RK3588 NPU 核心绑定策略（CorePinnedStrategy）已随硬件移除；
当前任何设置都统一返回 SerialStrategy。
"""
import pytest
from backend.safety_detection import select_detection_strategy
from backend.safety_detection.detector_core import SerialStrategy
from backend import config


class TestSelectDetectionStrategy:
    @pytest.mark.parametrize("setting", ["auto", "serial", "parallel", "bad", "", None, "Serial"])
    def test_all_settings_return_serial(self, setting):
        assert isinstance(select_detection_strategy(setting), SerialStrategy)


class TestDefaultConfig:
    def test_default_strategy_is_auto(self):
        assert config.get_default_global_settings()["detection_strategy"] == "auto"
        assert config.DEFAULT_GLOBAL_SETTINGS["detection_strategy"] == "auto"
