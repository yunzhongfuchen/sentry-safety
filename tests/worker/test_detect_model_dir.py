"""model_dir 解析：TaskSpec 里只带文件名，节点按 model_dir 解析（缺省绝对路径原样用）。"""
import pytest

from worker.detect import BModelCache, WorkerDetector


class _FakeRunner:
    instances = []

    def __init__(self, path, *a, **kw):
        self.path = path
        self.net_name = "fake"
        _FakeRunner.instances.append(path)


def test_resolve_relative_name_under_model_dir():
    c = BModelCache(factory=_FakeRunner, model_dir="/opt/sentry-worker/models")
    assert c.resolve("a.bmodel") == "/opt/sentry-worker/models/a.bmodel"
    assert c.resolve("/abs/a.bmodel") == "/abs/a.bmodel"


def test_resolve_without_model_dir_keeps_path():
    c = BModelCache(factory=_FakeRunner)
    assert c.resolve("a.bmodel") == "a.bmodel"


def test_get_uses_resolved_path_and_reuses_runner():
    _FakeRunner.instances = []
    c = BModelCache(factory=_FakeRunner, model_dir="/models")
    r1 = c.get("a.bmodel")
    r2 = c.get("a.bmodel")
    assert r1 is r2
    assert _FakeRunner.instances == ["/models/a.bmodel"]
    assert c.loaded() == ["/models/a.bmodel"]


def test_detector_default_cache_uses_model_dir():
    d = WorkerDetector(model_dir="/models", encode_jpeg=False)
    assert d.models.model_dir == "/models"
