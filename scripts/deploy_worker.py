"""在 SE8 主机上把 worker 部署到 BM1684X 节点（通过 bmsec pf/run）。

用法（在主机上运行）：
    python3 scripts/deploy_worker.py --bundle /tmp/sentry-worker.tar.gz \
        --config /tmp/worker.json [--model /tmp/fire_smoke.bmodel] --node 1 [--node 2] [--node 3]

说明：
- 节点无外网，所有文件都走 `bmsec pf <id> <local> <remote>`；
- `bmsec run` 的退出码不可靠且输出带 "Core Id:" 前缀，因此这里按文本判定成功/失败；
- 幂等：可反复执行（重装 unit、重启服务、重新推模型）。
"""
from __future__ import annotations

import argparse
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


def run_on(node: int, cmd: str, timeout: int = 180, check: bool = True):
    rc, out = bmsec("run", node, cmd, timeout=timeout)
    body = "\n".join(l for l in out.splitlines() if not l.startswith("Core Id:"))
    ok = rc == 0 and "error" not in out.lower().split("Core Id:")[-1][:200].lower()
    if check and not ok:
        raise RuntimeError(f"node{node} 执行失败: {cmd}\n{out}")
    return body


def push(node: int, local: str, remote: str, check: bool = True):
    rc, out = bmsec("pf", node, local, remote)
    if check and "Return Sucess" not in out and "xfr#" not in out and rc != 0:
        raise RuntimeError(f"node{node} 推送失败: {local} -> {remote}\n{out}")
    return out


def deploy_node(node: int, args) -> bool:
    print(f"\n=== node {node} ===")
    run_on(node, f"mkdir -p {REMOTE_ROOT} {REMOTE_MODELS} {REMOTE_TASKS} /etc/sentry-worker")
    push(node, args.bundle, "/tmp/sentry-worker.tar.gz")
    run_on(node, f"tar xzf /tmp/sentry-worker.tar.gz -C {REMOTE_ROOT} && cat {REMOTE_ROOT}/VERSION")

    if args.config:
        push(node, args.config, "/tmp/worker.json")
        run_on(node, f"if [ -f {REMOTE_CFG} ] && [ -z \"$(grep -c __FORCE__ {REMOTE_CFG} 2>/dev/null)\" ]; then "
                     f"echo keep-existing-config; else cp /tmp/worker.json {REMOTE_CFG}; echo config-installed; fi")

    for model in (args.model or []):
        push(node, model, f"{REMOTE_MODELS}/{model.split('/')[-1] if '/' in model else model}")

    push(node, f"{REMOTE_ROOT}/deploy/sentry-worker.service", REMOTE_UNIT)
    run_on(node, "systemctl daemon-reload && systemctl enable sentry-worker >/dev/null 2>&1; "
                 "systemctl restart sentry-worker && sleep 2 && systemctl is-active sentry-worker")
    health = run_on(node, "curl -s --max-time 5 http://127.0.0.1:8700/health || echo HEALTH_FAILED", check=False)
    print(f"[node {node}] health: {health.strip()}")
    tail = run_on(node, "journalctl -u sentry-worker -n 15 --no-pager | tail -15", check=False)
    print(f"[node {node}] 日志尾部:\n{tail}")
    return "HEALTH_FAILED" not in health


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="部署 sentry worker 到 BM1684X 节点")
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--config", help="worker.json（token/host_url/port）")
    parser.add_argument("--model", action="append", help="额外推送的 bmodel（可多次）")
    parser.add_argument("--node", action="append", type=int, required=True)
    args = parser.parse_args(argv)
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
