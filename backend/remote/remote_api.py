"""worker -> 主机的回传端点（token 校验 + request_id 幂等）"""
import collections
import hmac
import logging
import threading
import time

from fastapi import APIRouter, Body, Header, HTTPException

logger = logging.getLogger(__name__)

router = APIRouter()


class ResultSink:
    def __init__(self, token: str, on_result, max_age_s: float = 300.0, max_entries: int = 10000):
        self._token = token
        self._on_result = on_result
        # request_id -> 首次见到的时间戳；OrderedDict 保持插入顺序，便于按龄/容量淘汰
        self._seen = collections.OrderedDict()
        self._max_age = max_age_s
        self._max_entries = max_entries
        self._lock = threading.Lock()

    def _check(self, token: str) -> None:
        if not hmac.compare_digest(str(token or ""), str(self._token or "")):
            raise PermissionError("invalid worker token")

    def _prune_expired_locked(self, now: float) -> None:
        """按龄裁剪过期 request_id（租约已界定重复可到的窗口）"""
        while self._seen:
            _rid, ts = next(iter(self._seen.items()))
            if now - ts > self._max_age:
                self._seen.popitem(last=False)
            else:
                break

    def handle_result(self, token: str, payload: dict) -> dict:
        self._check(token)
        rid = payload.get("request_id")
        now = time.time()
        with self._lock:
            self._prune_expired_locked(now)
            if rid is not None and rid in self._seen:
                return {"status": "duplicate"}
            if rid is not None:
                self._seen[rid] = now
                # 硬上限兜底：淘汰最旧条目，保证 _seen 恒定有界
                while len(self._seen) > self._max_entries:
                    self._seen.popitem(last=False)
        try:
            self._on_result(payload)
        except Exception as e:
            logger.error(f"on_result error for {rid}: {e}")
        return {"status": "ok"}

    def handle_heartbeat(self, token: str, payload: dict) -> dict:
        self._check(token)
        return {"status": "ok"}


_sink: ResultSink = None


def init_remote_api(result_sink: ResultSink) -> None:
    global _sink
    _sink = result_sink


def _require_sink() -> ResultSink:
    if _sink is None:
        raise HTTPException(status_code=503, detail="remote api not initialized")
    return _sink


@router.post("/api/worker/result")
def worker_result(payload: dict = Body(...), x_worker_token: str = Header(default="")):
    try:
        return _require_sink().handle_result(x_worker_token, payload)
    except PermissionError:
        raise HTTPException(status_code=401, detail="invalid token")


@router.post("/api/worker/heartbeat")
def worker_heartbeat(payload: dict = Body(...), x_worker_token: str = Header(default="")):
    try:
        return _require_sink().handle_heartbeat(x_worker_token, payload)
    except PermissionError:
        raise HTTPException(status_code=401, detail="invalid token")
