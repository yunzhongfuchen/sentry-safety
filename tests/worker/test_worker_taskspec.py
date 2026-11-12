"""TaskSpec 校验/落盘单测。"""
import json
import os

import pytest

from worker.taskspec import TaskSpecError, TaskStore, enabled_types, validate


def _spec(cam="cam1", dtypes=None):
    return {
        "camera_id": cam,
        "source": "rtsp://x/y",
        "source_type": "auto",
        "decode": {"fps": 15, "width": None, "height": None},
        "types": dtypes if dtypes is not None else {
            "fire": {"post_process": "yolo_relation",
                     "models": [{"model_key": "k1", "bmodel": "a.bmodel", "conf_floor": 0.5, "classes": [2]}],
                     "roi": None, "roi_invert": False},
        },
    }


def test_validate_ok_and_enabled_types():
    spec = validate(_spec())
    assert enabled_types(spec) == ["fire"]
    assert dispatchable_types(spec) == ["fire"]


def test_validate_accepts_preview_types():
    spec = _spec()
    spec["preview_types"] = {
        "sleep": {"post_process": "yolo_pose",
                  "models": [{"model_key": "p1", "bmodel": "p.bmodel", "conf_floor": 0.25}]},
    }
    out = validate(spec)
    assert enabled_types(out) == ["fire"]
    assert set(dispatchable_types(out)) == {"fire", "sleep"}


@pytest.mark.parametrize("bad,msg", [
    ([], "preview_types"),
    ({}, "preview_types"),
    ({"sleep": {}}, "models"),
    ({"sleep": {"models": [{"model_key": "k"}]}}, "bmodel"),
    ({"sleep": {"post_process": "nope", "models": [{"model_key": "k", "bmodel": "a"}]}}, "post_process"),
])
def test_validate_rejects_bad_preview_types(bad, msg):
    spec = _spec()
    spec["preview_types"] = bad
    with pytest.raises(TaskSpecError) as e:
        validate(spec)
    assert msg in str(e.value)


@pytest.mark.parametrize("mutate,msg", [
    (lambda s: s.pop("camera_id"), "camera_id"),
    (lambda s: s.update(camera_id="  "), "camera_id"),
    (lambda s: s.update(types={}), "types"),
    (lambda s: s.update(types={"fire": {}}), "models"),
    (lambda s: s.update(types={"fire": {"models": []}}), "models"),
    (lambda s: s.update(types={"fire": {"models": [{"bmodel": "a"}]}}), "model_key"),
    (lambda s: s.update(types={"fire": {"models": [{"model_key": "k"}]}}), "bmodel"),
    (lambda s: s.update(types={"fire": {"models": [{"model_key": "k", "bmodel": "a", "conf_floor": 2}]}}), "conf_floor"),
    (lambda s: s.update(types={"fire": {"models": [{"model_key": "k", "bmodel": "a", "classes": 1}]}}), "classes"),
    (lambda s: s.update(types={"fire": {"post_process": "nope",
                                       "models": [{"model_key": "k", "bmodel": "a"}]}}), "post_process"),
    (lambda s: s.update(decode=[]), "decode"),
])
def test_validate_rejects_bad_specs(mutate, msg):
    spec = _spec()
    mutate(spec)
    with pytest.raises(TaskSpecError) as e:
        validate(spec)
    assert msg in str(e.value)


def test_store_upsert_load_remove(tmp_path):
    store = TaskStore(str(tmp_path / "tasks"))
    store.upsert(_spec("cam-1"))
    store.upsert(_spec("cam-2"))
    assert sorted(store.all()) == ["cam-1", "cam-2"]
    assert store.get("cam-1")["types"].keys() == {"fire"}

    # 重启：从磁盘恢复
    reloaded = TaskStore(str(tmp_path / "tasks"))
    assert sorted(reloaded.load_all()) == ["cam-1", "cam-2"]

    # 覆盖更新不残留旧类型
    updated = _spec("cam-1", dtypes={"smoke": {"post_process": "yolo_relation",
                                               "models": [{"model_key": "k", "bmodel": "b.bmodel"}]}})
    store.upsert(updated)
    assert set(store.get("cam-1")["types"]) == {"smoke"}

    assert store.remove("cam-1") is True
    assert store.remove("cam-1") is False
    assert not os.path.exists(os.path.join(str(tmp_path / "tasks"), "cam-1.json"))


def test_store_sanitizes_filename_and_skips_broken_files(tmp_path):
    d = tmp_path / "tasks"
    store = TaskStore(str(d))
    store.upsert(_spec("cam/../weird:name 1"))
    files = os.listdir(str(d))
    assert len(files) == 1 and "/" not in files[0] and ".." not in files[0]

    (d / "broken.json").write_text("{not json", encoding="utf-8")
    (d / ".tmp-x.json").write_text("{}", encoding="utf-8")
    assert sorted(TaskStore(str(d)).load_all()) == ["cam/../weird:name 1"]


def test_store_leaves_no_temp_files(tmp_path):
    d = tmp_path / "tasks"
    store = TaskStore(str(d))
    for i in range(5):
        store.upsert(_spec(f"cam{i}"))
    assert not [f for f in os.listdir(str(d)) if f.startswith(".tmp-")]
    with open(os.path.join(str(d), "cam0.json"), encoding="utf-8") as f:
        assert json.load(f)["camera_id"] == "cam0"
from worker.taskspec import dispatchable_types
