"""把 worker 侧代码打成一个离线分发包（节点无外网，靠 bmsec pf 推送）。

在 Windows 或主机上都能跑（只用标准库 tarfile）。
包内结构（解包到 /opt/sentry-worker 后即为运行目录）：
    worker/…            worker 代码（agent.py 是入口）
    deploy/sentry-worker.service
    config/worker.example.json
    VERSION             含 git 短 hash 与打包时间，便于节点侧核对版本
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import tarfile
import time
from typing import Iterable, List, Optional

MEMBERS = [
    "worker/agent.py",
    "worker/bmrt_runner.py",
    "worker/capture.py",
    "worker/detect.py",
    "worker/postprocess.py",
    "worker/preprocess.py",
    "worker/pose.py",
    "worker/taskspec.py",
    "worker/__init__.py",
    "deploy/sentry-worker.service",
]


def _git_rev(repo_root: str) -> str:
    try:
        out = subprocess.run(["git", "-C", repo_root, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return (out.stdout or "").strip() or "unknown"
    except Exception:
        return "unknown"


def bundle_members(repo_root: str) -> List[str]:
    """返回实际存在的待打包文件（相对仓库根）。"""
    members = []
    for rel in MEMBERS:
        path = os.path.join(repo_root, rel)
        if os.path.isfile(path):
            members.append(rel)
    return members


def build_bundle(repo_root: str, out_path: str, extra_files: Iterable[str] = ()) -> str:
    members = bundle_members(repo_root)
    required = {"worker/agent.py", "deploy/sentry-worker.service"}
    missing = required - set(members)
    if missing:
        raise FileNotFoundError(f"缺少必需文件: {sorted(missing)}")
    version = (
        f"rev={_git_rev(repo_root)}\n"
        f"built_at={time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"host={os.environ.get('COMPUTERNAME') or os.uname().nodename if hasattr(os, 'uname') else 'unknown'}\n"
    )
    with tarfile.open(out_path, "w:gz") as tf:
        for rel in members:
            tf.add(os.path.join(repo_root, rel), arcname=rel)
        for rel in extra_files:
            if os.path.isfile(rel):
                tf.add(rel, arcname=os.path.basename(rel))
        info = tarfile.TarInfo("VERSION")
        raw = version.encode("utf-8")
        info.size = len(raw)
        info.mtime = int(time.time())
        tf.addfile(info, io.BytesIO(raw))
    return out_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="打包 worker 离线分发包")
    parser.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--out", default="sentry-worker.tar.gz")
    parser.add_argument("--extra", nargs="*", default=[], help="额外文件（如已转好的 bmodel）")
    args = parser.parse_args(argv)
    path = build_bundle(args.repo, args.out, args.extra)
    size = os.path.getsize(path)
    print(f"[pack] {path} ({size} bytes) 成员:")
    with tarfile.open(path) as tf:
        for name in tf.getnames():
            print("   -", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
