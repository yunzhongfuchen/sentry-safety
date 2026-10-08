"""在 SE8 主机上把 worker 部署到 BM1684X 节点（通过 bmsec pf/run）。

用法（在主机上运行）：
    python3 scripts/deploy_worker.py --bundle /tmp/sentry-worker.tar.gz \
        --config /tmp/worker.json [--model /tmp/fire_smoke.bmodel] --node 1 [--node 2] [--node 3]

说明：
- 节点无外网，所有文件都走 `bmsec pf <id> <local> <remote>`；注意 **local 是「本机(=SE8 主机)」上的路径**，
  不是节点路径（bmsec 内部就是主机 → 节点的 rsync），因此需要先把 bundle 在主机侧解开当舞台目录；
- `bmsec run` 的退出码不可靠且输出带 "Core Id:" 前缀，因此这里按文本判定成功/失败；
- 幂等：可反复执行（重装 unit、重启服务、重新推模型）。
- 节点权限：节点用户 linaro 有**免密 sudo**（实测 `sudo -n id` → root），故特权步骤统一加 `sudo`;
  systemd 单元以 root 运行（单元文件与 /etc 配置均为 root 所有）。`--no-unit` 可只同步代码。
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time

REMOTE_ROOT = "/opt/sentry-worker"
REMOTE_CFG = "/etc/sentry-worker/worker.json"
REMOTE_TASKS = "/var/lib/sentry-worker/tasks"
REMOTE_UNIT = "/etc/systemd/system/sentry-worker.service"
REMOTE_MODELS = f"{REMOTE_ROOT}/models"


def sh(cmd, timeout=120):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def bmsec(*args, timeout=180):
    return sh(["bmsec", *[str(a) for a in args]], timeout=timeout)


_BMsec_FAIL = re.compile(r"command\s+/usr/bin/bmsec\s+\d+\s+error")


def run_on(node: int, cmd: str, timeout: int = 180, check: bool = True):
    """执行远端命令。bmsec run 的退出码不可靠（成功也常为 0/失败打印固定串），
    因此以 bmsec 包装器自己打印的失败标记 `command  /usr/bin/bmsec <rc> error` 为准。"""
    rc, out = bmsec("run", node, cmd, timeout=timeout)
    body = "\n".join(l for l in out.splitlines()
                     if not l.startswith("Core Id:") and not _BMsec_FAIL.search(l))
    if check and _BMsec_FAIL.search(out):
        raise RuntimeError(f"node{node} 执行失败: {cmd}\n{out}")
    return body


def push(node: int, local: str, remote: str, check: bool = True):
    rc, out = bmsec("pf", node, local, remote)
    if check and "rsync error" in out:
        # 例如目标目录 root 所有（/opt/sentry-worker/models），rsync 会说 xfr# 完成但 mkstemp 失败
        raise RuntimeError(f"node{node} 推送失败(rsync error): {local} -> {remote}\n{out}")
    if check and "Return Sucess" not in out and "xfr#" not in out and rc != 0:
        raise RuntimeError(f"node{node} 推送失败: {local} -> {remote}\n{out}")
    return out


def stage_bundle(bundle: str, stage: str) -> str:
    """在主机侧解开 bundle，作为后续单文件推送（unit 等）的舞台目录。"""
    import tarfile
    os.makedirs(stage, exist_ok=True)
    with tarfile.open(bundle) as tf:
        tf.extractall(stage)
    version = ""
    vpath = os.path.join(stage, "VERSION")
    if os.path.isfile(vpath):
        with open(vpath, "r", encoding="utf-8") as f:
            version = f.read().strip().replace("\n", "; ")
    print(f"[stage] {bundle} -> {stage} ({version})")
    return stage


def deploy_node(node: int, args) -> bool:
    print(f"\n=== node {node} ===")
    run_on(node, "sudo -n true && echo sudo-ok")
    run_on(node, f"sudo mkdir -p {REMOTE_ROOT} {REMOTE_MODELS} {REMOTE_TASKS} /etc/sentry-worker "
                 "&& sudo chmod 755 /etc/sentry-worker")
    push(node, args.bundle, "/tmp/sentry-worker.tar.gz")
    ver = run_on(node, f"sudo tar xzf /tmp/sentry-worker.tar.gz -C {REMOTE_ROOT} && cat {REMOTE_ROOT}/VERSION")
    print(f"[node {node}] 版本:\n{ver}")

    if args.config:
        push(node, args.config, "/tmp/worker.json")
        run_on(node, f"sudo cp /tmp/worker.json {REMOTE_CFG} && sudo chmod 600 {REMOTE_CFG} "
                     f"&& sudo grep -c . {REMOTE_CFG}")

    for model in (args.model or []):
        name = model.split("/")[-1].split("\\")[-1]
        # 模型目录是 root 所有（deploy 用 sudo 建），linaro 无法直接 rsync 写入 → 先落 /tmp 再 sudo mv
        push(node, model, f"/tmp/{name}")
        run_on(node, f"sudo mv -f /tmp/{name} {REMOTE_MODELS}/{name} "
                     f"&& sudo chmod 644 {REMOTE_MODELS}/{name} && ls -la {REMOTE_MODELS}/{name}")

    if not args.no_unit:
        unit_local = os.path.join(args.stage, "deploy", "sentry-worker.service")
        if not os.path.isfile(unit_local):
            raise FileNotFoundError(f"舞台目录里没有 unit 文件: {unit_local}")
        # /etc/systemd/system 对 linaro 不可写：先推到 /tmp 再 sudo cp
        push(node, unit_local, "/tmp/sentry-worker.service")
        run_on(node, f"sudo cp /tmp/sentry-worker.service {REMOTE_UNIT} && sudo chmod 644 {REMOTE_UNIT} "
                     f"&& ls -la {REMOTE_UNIT}")
        run_on(node, "sudo systemctl daemon-reload && sudo systemctl enable sentry-worker >/dev/null 2>&1; "
                     "sudo systemctl restart sentry-worker && sleep 3 && systemctl is-active sentry-worker")
    health = run_on(node, "curl -s --max-time 5 http://127.0.0.1:8700/health || echo HEALTH_FAILED", check=False)
    print(f"[node {node}] health: {health.strip()}")
    tail = run_on(node, "sudo journalctl -u sentry-worker -n 15 --no-pager | tail -15", check=False)
    print(f"[node {node}] 日志尾部:\n{tail}")
    return "HEALTH_FAILED" not in health


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="部署 sentry worker 到 BM1684X 节点")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--config", help="worker.json（token/host_url/port）")
    parser.add_argument("--model", action="append", help="额外推送的 bmodel（可多次）")
    parser.add_argument("--node", action="append", type=int, required=True)
    parser.add_argument("--no-unit", action="store_true", help="只推代码/模型/配置，不动 systemd")
    parser.add_argument("--stage", default="/tmp/sentry-worker-stage", help="主机侧舞台目录（放解包后的文件）")
    args = parser.parse_args(argv)
    stage_bundle(args.bundle, args.stage)
    results = {}
    for node in args.node:
        try:
            results[node] = deploy_node(node, args)
        except Exception as e:
            print(f"[node {node}] 部署失败: {e}")
            results[node] = False
    print("\n=== 汇总 ===")
    for node, ok in results.items():
        print(f"node{node}: {'OK' if ok else 'FAILED'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
