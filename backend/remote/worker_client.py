"""主机 -> worker 的 HTTP 客户端（纯 HTTP/JSON + 共享 token）"""
import logging
import time
from typing import Optional

import requests

logger = logging.getLogger(__name__)


class WorkerClient:
    def __init__(self, base_url: str, token: str, timeout_ms: int = 3000, session=None):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = max(0.1, timeout_ms / 1000.0)
        self._session = session or requests.Session()

    def _headers(self) -> dict:
        return {"X-Worker-Token": self.token}

    def push_task(self, spec: dict) -> bool:
        try:
            r = self._session.post(f"{self.base_url}/task", json=spec,
                                   timeout=self.timeout, headers=self._headers())
            r.raise_for_status()
            return True
        except Exception as e:
            logger.warning(f"push_task failed for {self.base_url}: {e}")
            return False

    def detect(self, camera_id: str, types: list, request_id: str) -> Optional[dict]:
        try:
            r = self._session.post(f"{self.base_url}/detect",
                                   json={"camera_id": camera_id, "types": types,
                                         "request_id": request_id, "ts": time.time()},
                                   timeout=self.timeout, headers=self._headers())
            r.raise_for_status()
            return r.json()
        except Exception as e:
            logger.warning(f"detect failed for {camera_id} on {self.base_url}: {e}")
            return None

    def health(self) -> bool:
        try:
            r = self._session.get(f"{self.base_url}/health", timeout=self.timeout, headers=self._headers())
            r.raise_for_status()
            return True
        except Exception:
            return False
