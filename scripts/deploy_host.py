"""把 sentry-safety 源码部署到 SE8 主机（192.168.0.111）并可选重启主服务。

在**开发机**（Windows / Linux）上运行；主机侧用 paramiko 走 SFTP。

用法::

    # 密码从环境变量取（推荐）
    set SE8_PWD=...           # Windows
    python scripts/deploy_host.py --host 192.168.0.111 --user se8

    # 只同步文件、不重启服务
    python scripts/deploy_host.py --no-restart

    # 只做连通性与现状检查
    python scripts/deploy_host.py --check-only

说明：
- 幂等：可反复执行（覆盖同名文件、重启服务）。
- 只同步「源码/前端/启动脚本」；`config/*.json`（运行期，含 token）与 `data/`、`weights/`、`logs/`
  一律不动。首次部署的 `config/*.example.json` 可作为模板手动落地。
- 主服务以 `setsid ... backend/main_multi.py` 后台方式启动，日志 `/tmp/sentry-host.log`
  （spec §9 的 systemd vs nohup 尚未最终落定，这里沿用已验证的 nohup 方式）。
"""
from __future__ import annotations

import argparse
import io
import os
import posixpath
import sys

DEFAULT_HOST = "192.168.0.111"
DEFAULT_USER = "se8"
DEFAULT_REMOTE = "/home/se8/sentry"
VENV_PY = "/home/se8/opt/sentry-venv/bin/python"

# 同步的目录（相对仓库根）与其文件后缀白名单
INCLUDE_DIRS = {
    "backend": {".py"},
    "frontend/safety_detection": {".html", ".js", ".css"},
}
INCLUDE_FILES = ["start.sh", "requirements.txt"]
EXCLUDE_PARTS = {"__pycache__", ".pytest_cache"}


def iter_local_files(repo_root: str):
    for rel_dir, exts in INCLUDE_DIRS.items():
        base = os.path.join(repo_root, rel_dir)
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDE_PARTS]
            for fn in filenames:
                if os.path.splitext(fn)[1] in exts:
                    full = os.path.join(dirpath, fn)
                    yield os.path.relpath(full, repo_root).replace(os.sep, "/")
    for fn in INCLUDE_FILES:
        full = os.path.join(repo_root, fn)
        if os.path.isfile(full):
            yield fn


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="部署 sentry-safety 主服务到 SE8 主机")
    ap.add_argument("--host", default=DEFAULT_HOST)
    ap.add_argument("--port", type=int, default=22)
    ap.add_argument("--user", default=DEFAULT_USER)
    ap.add_argument("--password", default=os.environ.get("SE8_PWD"))
    ap.add_argument("--remote-dir", default=DEFAULT_REMOTE)
    ap.add_argument("--api-port", type=int, default=8111)
    ap.add_argument("--no-restart", action="store_true", help="只同步文件")
    ap.add_argument("--check-only", action="store_true", help="只检查连通性与现状")
    ap.add_argument("--prune", action="append", default=[],
                    help="远端可删除的陈旧文件（相对 remote-dir，可多次）")
    args = ap.parse_args(argv)

    if not args.password:
        print("缺少密码：设置环境变量 SE8_PWD 或传 --password", file=sys.stderr)
        return 2
    try:
        import paramiko
    except ImportError:
        print("需要 paramiko：pip install paramiko", file=sys.stderr)
        return 2

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(args.host, port=args.port, username=args.user, password=args.password, timeout=10)

    def run(cmd: str, timeout: int = 60) -> str:
        _in, out, err = cli.exec_command(cmd, timeout=timeout)
        return (out.read() + err.read()).decode("utf-8", "replace")

    def run_bg(cmd: str) -> None:
        """启动后台进程后立即返回：不读取 channel，避免后台任务的输出把会话挂住。"""
        ch = cli.get_transport().open_session()
        ch.exec_command(cmd)
        ch.close()

    print(f"[conn] {args.user}@{args.host} OK")

    if args.check_only:
        print(run(f"curl -s --max-time 4 http://127.0.0.1:{args.api_port}/system/mode || echo API_DOWN"))
        print(run('pgrep -af "main_multi[.]py" | grep -v "bash -c" || echo NO_SERVICE'))
        cli.close()
        return 0

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sftp = cli.open_sftp()

    def ensure_remote_dir(path: str):
        parts, cur = path.strip("/").split("/"), ""
        for p in parts:
            cur = posixpath.join(cur, p)
            try:
                sftp.stat("/" + cur if not cur.startswith("/") else cur)
            except IOError:
                try:
                    sftp.mkdir("/" + cur if not cur.startswith("/") else cur)
                except IOError:
                    pass

    files = sorted(set(iter_local_files(repo_root)))
    sent = 0
    for rel in files:
        remote = posixpath.join(args.remote_dir, rel)
        ensure_remote_dir(posixpath.dirname(remote))
        sftp.put(os.path.join(repo_root, rel), remote)
        sent += 1
    print(f"[sync] {sent} files -> {args.remote_dir}")

    for rel in args.prune:
        print(run(f"rm -f {posixpath.join(args.remote_dir, rel)} && echo pruned {rel}"))

    if not args.no_restart:
        # 语法自检（用主机 venv）
        chk = run(f"cd {args.remote_dir} && {VENV_PY} -m py_compile "
                  "backend/inference_engine.py backend/main_multi.py "
                  "backend/safety_detection/detector_core.py && echo COMPILE_OK")
        print("[compile]", chk.strip().splitlines()[-1] if chk.strip() else chk)
        if "COMPILE_OK" not in chk:
            print("编译失败，未重启服务", file=sys.stderr)
            cli.close()
            return 1
        run("mv -f /tmp/sentry-host.log /tmp/sentry-host.prev.log 2>/dev/null || true")
        # 自安全模式：命令自身文本是 "main_multi[.]py"，不会匹配正则 main_multi[.]py
        run('pkill -f "main_multi[.]py" 2>/dev/null; sleep 2; true')
        run_bg(f"cd {args.remote_dir} && "
               f"export PYTHONPATH={args.remote_dir}:{args.remote_dir}/backend && "
               f"setsid {VENV_PY} backend/main_multi.py </dev/null >/tmp/sentry-host.log 2>&1 &")
        import time
        time.sleep(15)
        print("[start]", run('pgrep -af "main_multi[.]py" | grep -v "bash -c" || echo NO_SERVICE').strip())
        print("[log]")
        print(run('grep -aE "Detection device|Using |Remote workers enabled|started on|Error|Traceback" '
                  "/tmp/sentry-host.log | head -12"))

    print("[verify] /system/mode:", run(f"curl -s --max-time 4 http://127.0.0.1:{args.api_port}/system/mode").strip())
    sftp.close()
    cli.close()
    print("[done]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
