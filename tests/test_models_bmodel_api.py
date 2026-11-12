"""模型管理页的「BM1684X 部署」（bmodels.json）读写与 API 测试。

覆盖：注册表增删改 + 校验 + 悬空清理；API 端点；以及本地（Windows）模式的开关门控 ——
无部署且无远程节点时 ``bmodel_support`` 必须为 False，页面与旧版完全一致。
"""
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from backend.remote import bmodel_registry
from backend.safety_detection.api import router


ENTRY = {
    "file": "yolo11s_v5_std_f16.bmodel",
    "quant": "f16",
    "input_size": [640, 640],
    "pixel_scale": 0.00392156862745098,
}


@pytest.fixture
def bmfile(tmp_path, monkeypatch):
    """把 bmodels.json 指向临时文件并清掉模块缓存（避免读到仓库里的真实配置）"""
    path = tmp_path / "bmodels.json"
    monkeypatch.setattr(bmodel_registry, "BMODELS_FILE", path)
    bmodel_registry.reload()
    yield path
    bmodel_registry.reload()


@pytest.fixture
def client(bmfile):
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


# ------------------------------------------------------------ 注册表

def test_set_get_and_resolve(bmfile):
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    assert bmodel_registry.has_deployments() is True
    assert bmodel_registry.deployments_for("m1")["bm1684x"] == ENTRY
    assert bmodel_registry.resolve_bmodel("m1")["file"] == ENTRY["file"]


def test_write_persists_normalized_json(bmfile):
    bmodel_registry.set_deployment("m1", "bm1684x", {
        "file": "a.bmodel", "quant": "int8", "input_size": (640, 640), "pixel_scale": 1,
    })
    on_disk = json.loads(bmfile.read_text(encoding="utf-8"))
    assert on_disk["m1"]["bm1684x"] == {
        "file": "a.bmodel", "quant": "int8", "input_size": [640, 640], "pixel_scale": 1.0,
    }


def test_write_keeps_input_size_on_one_line(bmfile):
    """排版与 bmodels.example.json 一致：两元数字数组不展开，UI 反复保存时文件稳定"""
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    text = bmfile.read_text(encoding="utf-8")
    assert '"input_size": [640, 640]' in text
    assert text.endswith("\n")
    # 幂等：再写一次内容完全一致
    first = text
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    assert bmfile.read_text(encoding="utf-8") == first


def test_write_persists_across_cache_reset(bmfile):
    """落盘后即使缓存被清掉也应能读回（进程重启 / 别的进程写同一文件）"""
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    bmodel_registry.reload()
    assert bmodel_registry.deployments_for("m1")["bm1684x"]["quant"] == "f16"


def test_set_overwrites_existing_entry(bmfile):
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    bmodel_registry.set_deployment("m1", "bm1684x", dict(ENTRY, quant="int8"))
    assert bmodel_registry.deployments_for("m1")["bm1684x"]["quant"] == "int8"


@pytest.mark.parametrize("entry,fragment", [
    ({}, "缺少 bmodel 文件名"),
    (dict(ENTRY, file="model.pt"), ".bmodel 结尾"),
    (dict(ENTRY, file="sub/dir/a.bmodel"), "不能带路径"),
    (dict(ENTRY, file="a\\b.bmodel"), "不能带路径"),
    (dict(ENTRY, quant="q4"), "quant 必须是"),
    (dict(ENTRY, input_size=[640]), "input_size"),
    (dict(ENTRY, input_size=[640, "x"]), "input_size"),
    (dict(ENTRY, input_size=[640, 0]), "input_size"),
    (dict(ENTRY, pixel_scale=0), "pixel_scale"),
    (dict(ENTRY, pixel_scale=-1), "pixel_scale"),
    (dict(ENTRY, pixel_scale=None), "pixel_scale"),
    (dict(ENTRY, pixel_scale=True), "pixel_scale"),
])
def test_validate_rejects_bad_entries(bmfile, entry, fragment):
    err = bmodel_registry.validate_deployment(entry)
    assert err is not None and fragment in err
    with pytest.raises(ValueError):
        bmodel_registry.set_deployment("m1", "bm1684x", entry)
    assert bmodel_registry.all_deployments() == {}, "非法条目不应写盘"


def test_validate_accepts_good_entry():
    assert bmodel_registry.validate_deployment(ENTRY) is None


def test_set_rejects_unknown_chip(bmfile):
    with pytest.raises(ValueError):
        bmodel_registry.set_deployment("m1", "rk3588", ENTRY)


def test_set_rejects_empty_model_key(bmfile):
    with pytest.raises(ValueError):
        bmodel_registry.set_deployment("", "bm1684x", ENTRY)


def test_delete_deployment_drops_key_when_last_chip(bmfile):
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    assert bmodel_registry.delete_deployment("m1", "bm1684x") is True
    assert bmodel_registry.all_deployments() == {}
    assert bmodel_registry.delete_deployment("m1", "bm1684x") is False


def test_delete_deployment_keeps_other_models(bmfile):
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    bmodel_registry.set_deployment("m2", "bm1684x", ENTRY)
    bmodel_registry.delete_deployment("m1", "bm1684x")
    assert set(bmodel_registry.all_deployments()) == {"m2"}


def test_drop_model_clears_all_chips(bmfile):
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    assert bmodel_registry.drop_model("m1") is True
    assert bmodel_registry.all_deployments() == {}
    assert bmodel_registry.drop_model("m1") is False


def test_deployments_for_missing_model_is_empty(bmfile):
    assert bmodel_registry.deployments_for("nope") == {}


def test_read_fills_defaults_for_handwritten_entry(bmfile):
    """手写的 bmodels.json 可能只给 file：读出来要补齐默认值，UI 模板才不会炸"""
    bmfile.parent.mkdir(parents=True, exist_ok=True)
    bmfile.write_text('{"m1": {"bm1684x": {"file": "a.bmodel"}}}', encoding="utf-8")
    bmodel_registry.reload()
    entry = bmodel_registry.deployments_for("m1")["bm1684x"]
    assert entry["file"] == "a.bmodel"
    assert entry["quant"] == "int8"
    assert entry["input_size"] == [640, 640]
    assert entry["pixel_scale"] == 1.0


def test_all_deployments_returns_copy(bmfile):
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    snapshot = bmodel_registry.all_deployments()
    snapshot["m1"]["bm1684x"]["quant"] = "int8"
    assert bmodel_registry.deployments_for("m1")["bm1684x"]["quant"] == "f16"


# ------------------------------------------------------------ API

def _patch_model_registry(entry):
    mr = MagicMock()
    mr.get.return_value = entry
    return patch("backend.safety_detection.api.model_registry", mr)


class TestPutBmodelDeployment:
    def test_creates_deployment(self, client):
        with _patch_model_registry({"name": "M"}):
            r = client.put("/models/m1/bmodel/bm1684x", json=ENTRY)
        assert r.status_code == 200
        body = r.json()
        assert body["success"] is True
        assert body["deployments"]["bm1684x"]["file"] == ENTRY["file"]
        assert bmodel_registry.deployments_for("m1")["bm1684x"]["quant"] == "f16"

    def test_unknown_model_404(self, client):
        with _patch_model_registry(None):
            r = client.put("/models/nope/bmodel/bm1684x", json=ENTRY)
        assert r.status_code == 404

    def test_unsupported_chip_400(self, client):
        with _patch_model_registry({"name": "M"}):
            r = client.put("/models/m1/bmodel/rk3588", json=ENTRY)
        assert r.status_code == 400

    def test_invalid_entry_400(self, client):
        with _patch_model_registry({"name": "M"}):
            r = client.put("/models/m1/bmodel/bm1684x", json=dict(ENTRY, quant="q4"))
        assert r.status_code == 400
        assert bmodel_registry.all_deployments() == {}


class TestDeleteBmodelDeployment:
    def test_deletes_existing(self, client):
        bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
        with _patch_model_registry({"name": "M"}):
            r = client.delete("/models/m1/bmodel/bm1684x")
        assert r.status_code == 200
        assert bmodel_registry.all_deployments() == {}

    def test_missing_deployment_404(self, client):
        with _patch_model_registry({"name": "M"}):
            r = client.delete("/models/m1/bmodel/bm1684x")
        assert r.status_code == 404

    def test_unknown_model_404(self, client):
        with _patch_model_registry(None):
            r = client.delete("/models/nope/bmodel/bm1684x")
        assert r.status_code == 404


class TestListModelsBmodel:
    def _patch_list(self, keys):
        mr = MagicMock()
        mr.to_api_list.return_value = [{"key": k, "name": k, "file": k + ".pt"} for k in keys]
        reg = MagicMock()
        reg.get_model_usage_counts.return_value = {}
        return patch("backend.safety_detection.api.model_registry", mr), \
            patch("backend.safety_detection.api.registry", reg)

    def test_includes_deployments_and_flag(self, client):
        bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
        p1, p2 = self._patch_list(["m1", "m2"])
        with p1, p2:
            data = client.get("/models").json()
        assert data["bmodel_support"] is True
        by_key = {m["key"]: m for m in data["models"]}
        assert by_key["m1"]["deployments"]["bm1684x"]["file"] == ENTRY["file"]
        assert by_key["m2"]["deployments"] == {}

    def test_flag_false_on_local_mode(self, client):
        """Windows 本地推理：无部署、无远程节点 → 不展示部署区块"""
        p1, p2 = self._patch_list(["m1"])
        with p1, p2:
            data = client.get("/models").json()
        assert data["bmodel_support"] is False
        assert data["models"][0]["deployments"] == {}

    def test_flag_true_when_remote_enabled(self, client):
        client.app.state.remote_manager = MagicMock(enabled=True)
        p1, p2 = self._patch_list(["m1"])
        with p1, p2:
            assert client.get("/models").json()["bmodel_support"] is True

    def test_flag_false_when_remote_disabled(self, client):
        client.app.state.remote_manager = MagicMock(enabled=False)
        p1, p2 = self._patch_list(["m1"])
        with p1, p2:
            assert client.get("/models").json()["bmodel_support"] is False


def test_delete_model_drops_its_deployment(client):
    """删模型时一并清掉部署映射，避免悬空条目"""
    bmodel_registry.set_deployment("m1", "bm1684x", ENTRY)
    mr = MagicMock()
    mr.get.return_value = {"name": "M"}
    reg = MagicMock()
    reg.get_model_keys_in_use.return_value = set()
    with patch("backend.safety_detection.api.model_registry", mr), \
         patch("backend.safety_detection.api.registry", reg):
        r = client.delete("/models/m1")
    assert r.status_code == 200
    assert bmodel_registry.all_deployments() == {}
