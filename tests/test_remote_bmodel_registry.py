import json
from backend.remote import bmodel_registry


def test_resolve_existing(monkeypatch, tmp_path):
    f = tmp_path / "bmodels.json"
    f.write_text(json.dumps({
        "yolo11s_v4_std": {"bm1684x": {"file": "fire_smoke_bm1684x_int8.bmodel", "quant": "int8", "input_size": [640, 640]}}
    }), encoding="utf-8")
    monkeypatch.setattr(bmodel_registry, "BMODELS_FILE", f)
    got = bmodel_registry.resolve_bmodel("yolo11s_v4_std")
    assert got["file"] == "fire_smoke_bm1684x_int8.bmodel"
    assert got["quant"] == "int8"


def test_resolve_missing_returns_none(monkeypatch, tmp_path):
    f = tmp_path / "bmodels.json"
    f.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(bmodel_registry, "BMODELS_FILE", f)
    assert bmodel_registry.resolve_bmodel("not_converted") is None


def test_resolve_missing_file_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(bmodel_registry, "BMODELS_FILE", tmp_path / "nope.json")
    assert bmodel_registry.resolve_bmodel("anything") is None


def test_resolve_returns_copy_not_cache(monkeypatch, tmp_path):
    f = tmp_path / "bmodels.json"
    f.write_text(json.dumps({"k": {"bm1684x": {"file": "x.bmodel"}}}), encoding="utf-8")
    monkeypatch.setattr(bmodel_registry, "BMODELS_FILE", f)
    bmodel_registry.reload()
    got = bmodel_registry.resolve_bmodel("k")
    got["file"] = "corrupted.bmodel"
    got["quant"] = "fp16"
    again = bmodel_registry.resolve_bmodel("k")
    assert again["file"] == "x.bmodel"
    assert again["quant"] == "int8"
