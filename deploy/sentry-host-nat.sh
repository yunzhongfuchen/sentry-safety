#!/bin/bash
# Sentry 主机网络转发持久化：开启 ip_forward，并为 BM1684X 节点网段做出口 MASQUERADE。
# 用途：节点(172.16.140.0/24)需经主机访问 192.168.4.x 上的模拟器/摄像头源，重启后必须自动恢复。
# 幂等：重复执行不会产生重复规则。
set -euo pipefail

IFACE="${SENTRY_UPLINK_IFACE:-$(ip route show default | awk '{print $5; exit}')}"
NODE_NET="172.16.140.0/24"

if [ -z "$IFACE" ]; then
  echo "sentry-nat: no default route interface found" >&2
  exit 1
fi

sysctl -w net.ipv4.ip_forward=1 >/dev/null

if ! iptables -t nat -C POSTROUTING -s "$NODE_NET" -o "$IFACE" -j MASQUERADE 2>/dev/null; then
  iptables -t nat -A POSTROUTING -s "$NODE_NET" -o "$IFACE" -j MASQUERADE
  echo "sentry-nat: added MASQUERADE for $NODE_NET via $IFACE"
else
  echo "sentry-nat: MASQUERADE for $NODE_NET via $IFACE already present"
fi

# FORWARD 默认策略是 DROP（docker 会设成 DROP），只加 MASQUERADE 不生效：
# 节点发出的包在 filter 表就被丢掉。这里显式放行节点网段与 $IFACE 之间的转发。
if ! iptables -C FORWARD -s "$NODE_NET" -o "$IFACE" -j ACCEPT 2>/dev/null; then
  iptables -I FORWARD 1 -s "$NODE_NET" -o "$IFACE" -j ACCEPT
  echo "sentry-nat: added FORWARD ACCEPT for $NODE_NET -> $IFACE"
else
  echo "sentry-nat: FORWARD ACCEPT for $NODE_NET -> $IFACE already present"
fi

if ! iptables -C FORWARD -d "$NODE_NET" -i "$IFACE" -j ACCEPT 2>/dev/null; then
  iptables -I FORWARD 1 -d "$NODE_NET" -i "$IFACE" -j ACCEPT
  echo "sentry-nat: added FORWARD ACCEPT for $IFACE -> $NODE_NET"
else
  echo "sentry-nat: FORWARD ACCEPT for $IFACE -> $NODE_NET already present"
fi