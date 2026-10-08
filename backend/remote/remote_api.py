"""worker -> 主机的回传端点（token 校验 + request_id 幂等）"""
import logging
import threading

from fastapi import APIRouter, Body, Header, HTTPException

logger = logging.getLogger(__name__)

router = APIRouter()


class ResultSink:
    def __init__(self, token: str, on_result):
        self._token = token
        self._on_result = on_result
        self._seen = {}
        self._lock = threading.Lock()

    def _check(self, token: str) -> None:
        if token != self._token:
            raise PermissionError("invalid worker token")

    def handle_result(self, token: str, payload: dict) -> dict:
        self._check(token)
        rid = payload.get("request_id")
        with self._lock:
            if rid is not None and rid in self._seen:
                return {"status": "duplicate"}
            if rid is not None:
                self._seen[rid] = True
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
