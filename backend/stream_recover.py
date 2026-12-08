"""卡流自愈监控。

某路摄像头累计一段时间没有取到新帧（本地解码的 last_frame_ago / worker 上报的
frame_age_s 超过阈值），认为上游可能已停止推流；此时调用平台播放接口
`{url}/v1/camera/play/{camera_id}` 重新触发上游起播。

- 取帧恢复后自动清零计时；
- 平台受理（body code=0）后立刻重连该路 reader：旧连接是在流起来之前打开的，
  上游起播之后它也收不到新帧，只有重连才能把流吃进来；
- 远端托管相机没有本地 reader：平台受理后立刻补一次 /detect（force_remote_probe），
  抢在上游停推之前把流吃进来；

- 仍未恢复则按重试间隔再次触发；连续失败达阈值后按指数退避（封顶）；
- 新加入/刚启动的相机先经过一个"阈值"宽限期，避免启动瞬间误触发。
- 远端托管相机（本地解码挂起、帧龄来自 worker）另走一套阈值：默认 90 秒判定卡流、
  300 秒才补一次平台 play，且不重连本地 reader（远端本来就没有 reader）。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_CHECK_INTERVAL_S = 10.0
DEFAULT_HTTP_TIMEOUT_S = 5.0
# 同一路相机两次"重连 reader"的最小间隔：上游起播要十几秒，重连太勤会把
# 刚建立的 reader 反复打断，帧计数永远清零。
DEFAULT_RESTART_COOLDOWN_S = 120.0
# 远端托管相机（本地解码挂起）没有本地 reader，补流只能调平台接口；间隔要够长，
# 否则会在平台侧反复发 INVITE、把整条 RTP 推流一直拉起来白占带宽。
DEFAULT_REMOTE_STALE_S = 90.0
DEFAULT_REMOTE_PLAY_COOLDOWN_S = 300.0


class StreamRecoverMonitor:
    """周期性检查各相机是否长时间无帧，必要时调用平台播放接口触发上游起播。"""

    def __init__(self, camera_manager,
                 settings_provider: Callable[[], dict],
                 check_interval_s: float = DEFAULT_CHECK_INTERVAL_S,
                 http_timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
                 restart_cooldown_s: float = DEFAULT_RESTART_COOLDOWN_S,
                 session=None,
                 detector=None,
                 now_fn=time.time):
        self._camera_manager = camera_manager
        self._detector = detector
        self._settings_provider = settings_provider
        self._check_interval_s = max(1.0, float(check_interval_s))
        self._http_timeout_s = max(0.5, float(http_timeout_s))
        self._restart_cooldown_s = max(1.0, float(restart_cooldown_s))
        session = session or requests.Session()
        # 内网恢复请求不走系统代理（HTTP_PROXY/HTTPS_PROXY），避免本机代理工具劫持
        session.trust_env = False
        self._session = session
        self._now = now_fn
        self._first_seen: dict = {}
        self._last_trigger: dict = {}
        self._last_restart: dict = {}
        self._fail_count: dict = {}
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # -- 生命周期 -------------------------------------------------------
    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="stream-recover", daemon=True)
        self._thread.start()
        logger.info("StreamRecoverMonitor started (check every %.0fs)", self._check_interval_s)

    def stop(self) -> None:
        self._running = False
        self._stop.set()
        t = self._thread
        if t is not None:
            t.join(timeout=2.0)
        self._thread = None

    def _loop(self) -> None:
        while self._running:
            try:
                self.tick()
            except Exception as e:
                logger.warning("stream recover tick failed: %s", e)
            self._stop.wait(self._check_interval_s)

    # -- 核心逻辑 -------------------------------------------------------
    def tick(self) -> None:
        cfg = self._settings_provider() or {}
        if not cfg.get("stream_recover_enabled", True):
            return
        base = str(cfg.get("stream_recover_url") or "").strip().rstrip("/")
        if not base:
            return
        token = str(cfg.get("stream_recover_token") or "").strip()
        stale_s = _to_float(cfg.get("stream_recover_timeout_s"), 90.0)
        retry_s = _to_float(cfg.get("stream_recover_retry_s"), 60.0)
        fail_threshold = max(1, int(_to_float(cfg.get("stream_recover_fail_threshold"), 3.0)))
        max_backoff_s = _to_float(cfg.get("stream_recover_max_backoff_s"), 600.0)
        stale_s = max(1.0, stale_s)
        retry_s = max(1.0, retry_s)
        max_backoff_s = max(retry_s, max_backoff_s)
        # 远端托管相机单独一套阈值：本地没有 reader，只能调平台补流，
        # 所以判定更宽松（默认 90s）、补流更克制（默认 300s 一次）。
        remote_stale_s = max(
            1.0, _to_float(cfg.get("stream_recover_remote_stale_s"), DEFAULT_REMOTE_STALE_S))
        remote_cooldown_s = max(
            1.0, _to_float(cfg.get("stream_recover_remote_cooldown_s"), DEFAULT_REMOTE_PLAY_COOLDOWN_S))

        now = self._now()
        statuses = self._camera_manager.get_all_status() or []
        seen = set()
        for st in statuses:
            cid = st.get("camera_id")
            if not cid:
                continue
            seen.add(cid)
            if not st.get("enabled", True):
                continue
            if cid not in self._first_seen:
                self._first_seen[cid] = now
            # 远端托管的相机本地解码已挂起，last_frame_ago 来自 worker 上报的帧龄
            remote = st.get("local_decode", True) is False
            eff_stale_s = remote_stale_s if remote else stale_s
            age = st.get("last_frame_ago")
            if age is not None and age < eff_stale_s:
                # 取到新帧：清零计时与失败计数，下次卡流重新从头计算
                self._last_trigger.pop(cid, None)
                self._fail_count.pop(cid, None)
                continue
            # 宽限期：刚启动/刚加入的相机先等满一个阈值周期，避免误触发
            if now - self._first_seen.get(cid, now) < eff_stale_s:
                continue
            if remote:
                # 远端相机没有本地 reader 可重连：只按长冷却补一次平台 play，
                # 不做指数退避（避免平台侧被连续 INVITE 轰炸）。
                if now - self._last_trigger.get(cid, 0.0) < remote_cooldown_s:
                    continue
                self._last_trigger[cid] = now
                self._trigger(base, cid, token, restart_reader=False)
                continue
            # 连续失败达阈值后指数退避，封顶 max_backoff_s（不区分相机类型）
            fails = self._fail_count.get(cid, 0)
            eff_retry = retry_s
            if fails >= fail_threshold:
                exp = min(fails - fail_threshold + 1, 64)
                eff_retry = min(retry_s * (2.0 ** exp), max_backoff_s)
            if now - self._last_trigger.get(cid, 0.0) < eff_retry:
                continue
            self._last_trigger[cid] = now
            self._fail_count[cid] = fails + 1
            self._trigger(base, cid, token)

        # 清理已删除相机
        for cid in list(self._first_seen):
            if cid not in seen:
                self._first_seen.pop(cid, None)
                self._last_trigger.pop(cid, None)
                self._last_restart.pop(cid, None)
                self._fail_count.pop(cid, None)

    def _trigger(self, base: str, camera_id: str, token: str = "",
                 restart_reader: bool = True) -> None:
        url = f"{base}/v1/camera/play/{camera_id}"
        headers = {"Authorization": token} if token else None
        try:
            resp = self._session.get(url, timeout=self._http_timeout_s, headers=headers)
        except Exception as e:
            logger.warning("stream recover call failed for %s (%s): %s", camera_id, url, e)
            return
        accepted = _accepted(resp)
        logger.warning("stream recover: camera %s no frame, called %s -> HTTP %s%s",
                       camera_id, url, getattr(resp, "status_code", "?"),
                       "" if accepted else " (platform rejected)")
        # 平台只是"触发上游起播"，本地 reader 此时往往还挂着一条开工时打开的旧连接，
        # 拿不到新帧；重连一次才能把已经起播的流吃进来。
        # 远端托管的相机没有本地 reader（解码在 worker 侧按需拉），改为立刻补一次探测。
        if accepted:
            if restart_reader:
                self._restart_reader(camera_id)
            else:
                self._force_probe(camera_id)

    def _force_probe(self, camera_id: str) -> None:
        """远端相机：平台刚受理点播，立刻捅一次 /detect，抢在上游停推之前取帧。"""
        force = getattr(self._detector, "force_remote_probe", None)
        if not callable(force):
            return
        try:
            if force(camera_id):
                logger.warning("stream recover: camera %s probe forced after play", camera_id)
        except Exception as e:
            logger.warning("stream recover: force probe failed for %s: %s", camera_id, e)

    def _restart_reader(self, camera_id: str) -> None:
        stop = getattr(self._camera_manager, "stop_camera", None)
        start = getattr(self._camera_manager, "start_camera", None)
        if not callable(stop) or not callable(start):
            return
        now = self._now()
        if now - self._last_restart.get(camera_id, 0.0) < self._restart_cooldown_s:
            # 冷却期内只重发播放请求，不再打断 reader：上游起播本身要十几秒
            return
        self._last_restart[camera_id] = now
        try:
            stop(camera_id)
            start(camera_id)
            logger.warning("stream recover: camera %s reader restarted", camera_id)
        except Exception as e:
            logger.warning("stream recover: restart reader failed for %s: %s", camera_id, e)


def _to_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _accepted(resp) -> bool:
    """平台接口 HTTP 200 但业务码在 body（{"code":0,"ok":true}），只有 code=0 才算起播成功。"""
    if getattr(resp, "status_code", 0) != 200:
        return False
    json_fn = getattr(resp, "json", None)
    if not callable(json_fn):
        return True
    try:
        data = json_fn()
    except Exception:
        return True
    if not isinstance(data, dict) or "code" not in data:
        return True
    try:
        return int(data.get("code") or 0) == 0
    except (TypeError, ValueError):
        return False
