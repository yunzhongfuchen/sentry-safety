"""分发包构建单测（纯标准库，Windows 可跑）。"""
import pathlib
import tarfile

from scripts.pack_worker_bundle import build_bundle, bundle_members


def test_bundle_contains_required_members(tmp_path):
    repo = str(pathlib.Path(__file__).resolve().parents[2])
    out = str(tmp_path / "b.tar.gz")
    build_bundle(repo, out)
    with tarfile.open(out) as tf:
        names = set(tf.getnames())
        version = tf.extractfile("VERSION").read().decode("utf-8")
    assert {"worker/agent.py", "worker/bmrt_runner.py", "worker/capture.py",
            "worker/detect.py", "worker/preprocess.py", "worker/postprocess.py",
            "worker/taskspec.py", "deploy/sentry-worker.service"} <= names
    assert "rev=" in version and "built_at=" in version


def test_bundle_members_all_exist():
    repo = str(pathlib.Path(__file__).resolve().parents[2])
    members = bundle_members(repo)
    assert "worker/agent.py" in members
    for rel in members:
        assert (pathlib.Path(repo) / rel).is_file()
