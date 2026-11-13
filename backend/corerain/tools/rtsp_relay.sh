#!/bin/bash
# N460H 演示用的唯一信源：本地 RTSP 回放（mediamtx + ffmpeg 循环推流）
# 卡侧 host_stream 与后端相机都从这里拉流，避免各解各的文件造成相位漂移。
set -u
ROOT=/opt/rtsp
SRC=${SRC:-/root/corerain_work/huagong-h265.mp4}
URL=${URL:-rtsp://127.0.0.1:8554/live}

cat > "$ROOT/mediamtx.yml" <<'EOS'
logLevel: info
logDestinations: [file]
logFile: /opt/rtsp/mediamtx.log
rtsp: yes
rtspAddress: :8554
rtspTransports: [tcp, udp]
rtmp: no
hls: no
webrtc: no
srt: no
api: no
paths:
  all_others:
EOS

ensure_mtx() {
  pgrep -x mediamtx >/dev/null 2>&1 || {
    echo "$(date '+%F %T') start mediamtx" >> "$ROOT/watchdog.log"
    setsid nohup "$ROOT/mediamtx" "$ROOT/mediamtx.yml" >> "$ROOT/mtx.out" 2>&1 < /dev/null &
    sleep 2
  }
}

ensure_push() {
  local found=0
  for p in /proc/[0-9]*; do
    cmd=$(tr '\0' ' ' < "$p/cmdline" 2>/dev/null)
    case "$cmd" in *"ffmpeg"*"$URL"*) found=1; break;; esac
  done
  [ "$found" = 1 ] && return 0
  echo "$(date '+%F %T') start publisher" >> "$ROOT/watchdog.log"
  setsid nohup ffmpeg -nostdin -loglevel warning -re -stream_loop -1 -i "$SRC" \
    -c copy -f rtsp -rtsp_transport tcp "$URL" >> "$ROOT/push.log" 2>&1 < /dev/null &
  sleep 2
}

if [ "${1:-loop}" = "once" ]; then
  ensure_mtx; ensure_push; exit 0
fi

while true; do
  ensure_mtx
  ensure_push
  sleep 10
done
