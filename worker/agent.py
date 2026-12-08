"""worker 常驻服务：HTTP 端点（stdlib ThreadingHTTPServer）+ 结果回传。

契约（见 Plan 2 D2/D3 与主机 backend/remote/remote_detector._run_detect）：
- `POST /task`      下发 TaskSpec（主机 push_task），落盘并开始采集该相机
- `POST /detect`    **立即 ack**；随后在后台线程里取最新帧、推理，并把结果
                    `POST {host_url}/api/worker/result` 回传给主机
- `GET  /health`    健康检查（无需 token）
- `POST /heartbeat` 心跳 ack
所有需要鉴权的端点校验 `X-Worker-Token`（hmac.compare_digest）。

为什么快速 ack：主机在 ack 成功后不再看响应体，只等 sink 把结果送回来；若 /detect 阻塞到推理结束，
主机侧 HTTP 超时会先清掉 pending，结果反而被丢弃（见 Plan 2 ledger 的 W1）。
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import threading
import time
import urllib.error
import urllib.request
import urllib.parse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, Optional, Tuple

from worker.capture import CameraCapture, OnDemandCapture
from worker.detect import WorkerDetector
from worker.taskspec import TaskSpecError, TaskStore, enabled_types

logger = logging.getLogger(__name__)

TOKEN_HEADER = "X-Worker-Token"
RESULT_PATH = "/api/worker/result"


class ResultPoster:
    """把检测结果 POST 给主机（stdlib urllib，零依赖；失败重试一次后记日志由主机租约兜底）。"""

    def __init__(self, host_url: str, token: str, timeout: float = 5.0, retries: int = 1):
        self.url = (host_url or "").rstrip("/") + RESULT_PATH
        self.token = token or ""
        self.timeout = float(timeout)
        self.retries = int(retries)

    def post(self, payload: dict) -> bool:
        if not self.url.startswith("http"):
            logger.error("host_url 未配置，无法回传结果")
            return False
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        attempt = 0
        while True:
            attempt += 1
            req = urllib.request.Request(
                self.url, data=data, method="POST",
                headers={"Content-Type": "application/json", TOKEN_HEADER: self.token})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    resp.read()
                return True
            except Exception as e:
                if attempt > self.retries:
                    logger.error("结果回传失败(已尝试 %d 次) request_id=%s: %s",
                                 attempt, payload.get("request_id"), e)
                    return False
                logger.warning("结果回传失败，重试: %s", e)
                time.sleep(0.2)


class WorkerHTTPServer(ThreadingHTTPServer):
    """stdlib 默认 listen backlog 只有 5；突发并发下 accept 队列满会触发 SYN 重传
    （表现为客户端 ack 延迟约 1s）甚至连接复位。调大 backlog 以吸收突发。"""

    request_queue_size = 128
    allow_reuse_address = True
    daemon_threads = True


class WorkerService:
    def __init__(self, config: dict, detector=None, capture_factory=None,
                 poster=None, store=None):
        self.cfg = dict(config or {})
        self.token = str(self.cfg.get("token", "") or "")
        self.host_url = str(self.cfg.get("host_url", "") or "")
        self.bind = str(self.cfg.get("bind", "0.0.0.0"))
        self.port = int(self.cfg.get("port", 8700))
        self.max_request_age_s = float(self.cfg.get("max_request_age_s", 5.0))
        self.jpeg_quality = int(self.cfg.get("jpeg_quality", 85))
        # 默认与 README / scripts/deploy_worker.py 的落点一致（REMOTE_TASKS）
        self.store = store if store is not None else TaskStore(
            self.cfg.get("task_dir", "/var/lib/sentry-worker/tasks")
        )
        self.detector = detector if detector is not None else WorkerDetector(
            jpeg_quality=self.jpeg_quality,
            model_dir=str(self.cfg.get("model_dir", "/opt/sentry-worker/models")))
        self._capture_factory = capture_factory
        self._capture_idle_close_s = float(self.cfg.get("capture_idle_close_s", 0.4))
        # 常连模式下刷新“最新帧”的节奏（秒）；<=0 表示退回旧的“每次检测读一帧”行为
        self._capture_read_interval_s = float(self.cfg.get("capture_read_interval_s", 1.0))
        # 真机主码流 RTSP 连接后需等 I 帧才能解码，默认给到 6s（相机 I 帧间隔建议 <=2s）
        self._acquire_timeout_s = float(self.cfg.get("acquire_timeout_s", 6.0))
        self.poster = poster if poster is not None else ResultPoster(self.host_url, self.token)
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, int(self.cfg.get("max_concurrency", 4))),
            thread_name_prefix="worker-detect")
        # 在途（排队 + 执行中）上限：超过则快速返回 busy，避免队列/内存无界增长
        self._max_inflight = max(2, int(self.cfg.get(
            "max_inflight", max(1, int(self.cfg.get("max_concurrency", 4))) * 2)))
        self._inflight = 0
        self._captures: Dict[str, object] = {}
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self._started_at = time.time()
        self.stats = {"detect": 0, "detect_error": 0, "no_frame": 0, "stale": 0,
                      "post_ok": 0, "post_fail": 0, "rejected_token": 0, "rejected_busy": 0}
        # 推理时延（毫秒）：滑动窗口 p50/p95/max + 进程累计均值
        self._lat = deque(maxlen=512)
        self._last_infer_ms: Optional[float] = None
        self._infer_n = 0
        self._infer_ms_total = 0.0

    # ------------------------------------------------------------ 生命周期
    def load_tasks(self) -> Dict[str, dict]:
        """启动时恢复已下发的相机（重启自愈）。"""
        specs = self.store.load_all()
        for spec in specs.values():
            self._ensure_capture(spec)
        logger.info("已恢复 %d 路相机配置: %s", len(specs), sorted(specs))
        return specs

    @staticmethod
    def _capture_mode(spec: dict) -> str:
        """TaskSpec.decode.mode：continuous（默认，常连）/ ondemand（只在检测窗口内连）。"""
        return str((spec.get("decode") or {}).get("mode") or "continuous").lower()

    def _build_capture(self, camera_id: str, source: str, spec: dict):
        if self._capture_factory is not None:
            return self._capture_factory(camera_id, source)
        if self._capture_mode(spec) == "ondemand":
            return OnDemandCapture(camera_id, source,
                                   idle_close_s=self._capture_idle_close_s,
                                   read_interval_s=self._capture_read_interval_s)
        # 平台点播窗口只有 5–25 秒：断流后必须快速重连才能抢到下一次窗口，
        # 所以重连退避封顶 3s、无帧判定 8s（默认 30s/20s 会整段错过窗口）。
        return CameraCapture(camera_id, source, reconnect_max=3.0, read_stale_s=8.0)

    def _ensure_capture(self, spec: dict):
        cam = spec["camera_id"]
        source = spec.get("source")
        mode = self._capture_mode(spec)
        with self._lock:
            existing = self._captures.get(cam)
            if existing is not None and getattr(existing, "source", None) == source \
                    and getattr(existing, "mode", None) == mode:
                return existing
            if existing is not None:
                try:
                    existing.stop()
                except Exception:
                    pass
            if source is None:
                self._captures.pop(cam, None)
                return None
            cap = self._build_capture(cam, source, spec)
            cap.mode = mode
            self._captures[cam] = cap
        cap.start()
        return cap

    def stop(self) -> None:
        with self._lock:
            caps, self._captures = list(self._captures.values()), {}
        for cap in caps:
            try:
                cap.stop()
            except Exception:
                pass
        self._executor.shutdown(wait=False)
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass
            self._server = None
        close = getattr(getattr(self.detector, "models", None), "close_all", None)
        if callable(close):
            close()

    # ------------------------------------------------------------ 处理器
    def check_token(self, token: Optional[str]) -> bool:
        ok = hmac.compare_digest(str(token or ""), self.token)
        if not ok:
            self.stats["rejected_token"] += 1
        return ok

    def _latency_summary(self) -> dict:
        with self._lock:
            vals = sorted(self._lat)
            n_all, total, last = self._infer_n, self._infer_ms_total, self._last_infer_ms
        if not vals:
            return {"count": n_all, "window": 0, "last": None,
                    "avg": None, "p50": None, "p95": None, "max": None}
        m = len(vals)

        def _p(q: float) -> float:
            return round(vals[min(m - 1, int(m * q))], 1)

        return {"count": n_all, "window": m,
                "last": round(last, 1) if last is not None else None,
                "avg": round(total / n_all, 1) if n_all else None,
                "p50": _p(0.5), "p95": _p(0.95), "max": round(vals[-1], 1)}

    def handle_health(self) -> Tuple[int, dict]:
        with self._lock:
            cams = list(self._captures.items())
        return 200, {
            "status": "ok",
            "uptime_s": round(time.time() - self._started_at, 1),
            "cameras": [{"camera_id": cid,
                         "connected": bool(getattr(cap, "is_connected", lambda: False)()),
                         "frame_seq": int(getattr(cap, "latest", lambda: (None, 0))()[1]),
                         "frame_age_s": (lambda a: None if a is None else round(a, 2))(
                             getattr(cap, "last_frame_age_s", lambda: None)())}
                        for cid, cap in cams],
            "loaded_models": list(getattr(getattr(self.detector, "models", None), "loaded", lambda: [])()),
            "stats": dict(self.stats),
            "latency_ms": self._latency_summary(),
            "tasks": sorted(self.store.all()),
        }

    def handle_heartbeat(self, payload: dict) -> Tuple[int, dict]:
        return 200, {"status": "ok", "ts": time.time()}

    def handle_task(self, payload: dict) -> Tuple[int, dict]:
        try:
            spec = self.store.upsert(payload)
        except TaskSpecError as e:
            logger.warning("TaskSpec 校验失败: %s", e)
            return 400, {"status": "error", "detail": str(e)}
        self._ensure_capture(spec)
        return 200, {"status": "ok", "camera_id": spec["camera_id"],
                     "types": enabled_types(spec)}

    def handle_remove_task(self, payload: dict) -> Tuple[int, dict]:
        """撤销相机任务：删除 TaskSpec 落盘并停止该相机采集（主机侧删除相机/转回本地）。"""
        cam = (payload or {}).get("camera_id")
        if not cam:
            return 400, {"status": "error", "detail": "缺少 camera_id"}
        removed = self.store.remove(cam)
        with self._lock:
            cap = self._captures.pop(cam, None)
        if cap is not None:
            try:
                cap.stop()
            except Exception:
                pass
        return 200, {"status": "ok", "camera_id": cam, "removed": removed}

    def handle_detect(self, payload: dict) -> Tuple[int, dict]:
        cam = payload.get("camera_id")
        dtypes = payload.get("types") or []
        rid = payload.get("request_id")
        if not cam or not isinstance(dtypes, list) or not rid:
            return 400, {"status": "error", "detail": "缺少 camera_id/types/request_id"}
        spec = self.store.get(cam)
        if spec is None:
            return 404, {"status": "error", "detail": f"未下发相机 {cam}"}
        ts = payload.get("ts")
        if ts is not None:
            try:
                age = time.time() - float(ts)
            except (TypeError, ValueError):
                age = 0.0
            if age > self.max_request_age_s:
                self.stats["stale"] += 1
                logger.info("丢弃过期请求 request_id=%s age=%.1fs", rid, age)
                return 200, {"status": "stale", "request_id": rid}
        with self._lock:
            cap = self._captures.get(cam)
        if cap is None:
            return 404, {"status": "error", "detail": f"相机 {cam} 无采集"}
        with self._lock:
            if self._inflight >= self._max_inflight:
                self.stats["rejected_busy"] += 1
                logger.info("worker 在途已达上限，返回 busy request_id=%s inflight=%d",
                            rid, self._inflight)
                return 200, {"status": "busy", "request_id": rid}
            self._inflight += 1
        self._executor.submit(self._do_detect, spec, cap, cam, list(dtypes), rid)
        return 200, {"status": "accepted", "request_id": rid}

    def _do_detect(self, spec: dict, cap, camera_id: str, dtypes: list, rid: str):
        try:
            self._do_detect_inner(spec, cap, camera_id, dtypes, rid)
        finally:
            with self._lock:
                self._inflight = max(0, self._inflight - 1)

    def _do_detect_inner(self, spec: dict, cap, camera_id: str, dtypes: list, rid: str):
        self.stats["detect"] += 1
        try:
            acquire = getattr(cap, "acquire", None)
            if callable(acquire):
                frame, seq = acquire(timeout=self._acquire_timeout_s)
            else:
                frame, seq = cap.latest()
            if frame is None:
                self.stats["no_frame"] += 1
                logger.info("相机 %s 暂无帧，跳过 request_id=%s", camera_id, rid)
                return
            payload = self.detector.run(camera_id, spec, dtypes, frame,
                                       frame_seq=seq, request_id=rid)
        except Exception as e:
            self.stats["detect_error"] += 1
            logger.error("检测失败 cam=%s request_id=%s: %s", camera_id, rid, e)
            return
        ms = payload.get("infer_ms")
        if ms is not None:
            try:
                ms = float(ms)
            except (TypeError, ValueError):
                ms = None
            if ms is not None:
                with self._lock:
                    self._lat.append(ms)
                    self._last_infer_ms = ms
                    self._infer_n += 1
                    self._infer_ms_total += ms
        if self.poster.post(payload):
            self.stats["post_ok"] += 1
        else:
            self.stats["post_fail"] += 1

    # ------------------------------------------------------------ HTTP
    def make_handler(self):
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "sentry-worker/1.0"

            def log_message(self, fmt, *args):  # 交给 logging（systemd/journald）
                logger.debug("%s - %s", self.address_string(), fmt % args)

            def _send(self, code: int, body: dict):
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def _body(self) -> dict:
                length = int(self.headers.get("Content-Length") or 0)
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except Exception:
                    return {}
                return data if isinstance(data, dict) else {}

            def do_GET(self):
                if self.path.split("?")[0] == "/health":
                    code, body = service.handle_health()
                    self._send(code, body)
                    return
                self._send(404, {"status": "error", "detail": "not found"})

            def do_POST(self):
                path = self.path.split("?")[0]
                token = self.headers.get(TOKEN_HEADER)
                if path == "/health":
                    code, body = service.handle_health()
                    self._send(code, body)
                    return
                handlers = {"/task": service.handle_task,
                            "/detect": service.handle_detect,
                            "/heartbeat": service.handle_heartbeat}
                handler = handlers.get(path)
                if handler is None:
                    self._send(404, {"status": "error", "detail": "not found"})
                    return
                if not service.check_token(token):
                    logger.warning("token 校验失败: %s from %s", path, self.address_string())
                    self._send(401, {"status": "error", "detail": "invalid token"})
                    return
                code, body = handler(self._body())
                self._send(code, body)

            def do_DELETE(self):
                path = self.path.split("?")[0]
                token = self.headers.get(TOKEN_HEADER)
                if not service.check_token(token):
                    logger.warning("token 校验失败: %s from %s", path, self.address_string())
                    self._send(401, {"status": "error", "detail": "invalid token"})
                    return
                if path != "/task":
                    self._send(404, {"status": "error", "detail": "not found"})
                    return
                query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                cam = (query.get("camera_id") or [None])[0]
                code, body = service.handle_remove_task({"camera_id": cam})
                self._send(code, body)

        return Handler

    def make_server(self) -> ThreadingHTTPServer:
        server = WorkerHTTPServer((self.bind, self.port), self.make_handler())
        server.daemon_threads = True
        self._server = server
        return server

    def serve_forever(self) -> None:
        server = self._server or self.make_server()
        logger.info("worker 服务启动: %s:%d host_url=%s", self.bind, self.port, self.host_url)
        server.serve_forever()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main(argv=None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="sentry-safety BM1684X worker")
    parser.add_argument("--config", default=os.environ.get("WORKER_CONFIG", "/etc/sentry-worker/worker.json"))
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    logging.basicConfig(
        level=getattr(logging, str(cfg.get("log_level", "INFO")).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s")
    service = WorkerService(cfg)
    service.load_tasks()
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        logger.info("收到中断，退出")
    finally:
        service.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
