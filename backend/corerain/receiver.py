"""N460H（鲲云）加速卡检测结果接收端。

SoC 侧 soc_stream_service 会把每帧检测结果以 JSON POST 到
``/api/corerain/detections``，本模块只做缓存，不做任何推理。

payload 形如::

    {"stream_id": "1_1999281863", "seq": 1552, "ts_ms": 1794465370894,
     "boxes": [{"label": "no_vest", "score": 0.71,
                "x": 0.355, "y": 0.557, "w": 0.041, "h": 0.082}]}

其中 x/y/w/h 均为相对整帧的归一化坐标。
"""

import logging
import threading
import time
from typing import Dict, List, Optional, Tuple

from fastapi import APIRouter, Request

logger = logging.getLogger(__name__)

router = APIRouter()


class DetectionCache:
    """按 stream_id 保存最新一帧检测结果（只保留最新，天然抗积压）"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Dict[str, Tuple[float, List[dict]]] = {}
        self.received = 0
        self.last_error: Optional[str] = None

    def update(self, stream_id: str, boxes: List[dict]) -> None:
        with self._lock:
            self._latest[stream_id] = (time.time(), boxes)
            self.received += 1

    def peek(self, stream_id: str, max_age: float = 2.0) -> Optional[Tuple[float, List[dict]]]:
        """取最新检测框及其到达时间；stream_id 以 '*' 结尾时按前缀匹配
        （host_stream 的 stream_id 形如 ``1_1999281863``，末段每次启动都会变）"""
        now = time.time()
        prefix = stream_id[:-1] if stream_id.endswith("*") else None
        with self._lock:
            if prefix is None:
                item = self._latest.get(stream_id)
            else:
                item = None
                for key, value in self._latest.items():
                    if key.startswith(prefix):
                        if item is None or value[0] > item[0]:
                            item = value
        if item is None:
            return None
        ts, boxes = item
        if now - ts > max_age:
            return None
        return ts, boxes

    def get(self, stream_id: str, max_age: float = 2.0) -> Optional[List[dict]]:
        """取最新检测框（只要框，不要时间戳）"""
        item = self.peek(stream_id, max_age)
        return item[1] if item else None

    def snapshot(self, stream_id: str = "") -> dict:
        """调试用：返回各流最新一帧的原始检测框"""
        now = time.time()
        with self._lock:
            items = ([(k, v) for k, v in self._latest.items() if not stream_id or k.startswith(stream_id)]
                     if stream_id else list(self._latest.items()))
        result = {}
        for key, (ts, boxes) in items:
            result[key] = {"age": round(now - ts, 2), "boxes": boxes[:200]}
        return result

    def stats(self) -> dict:
        with self._lock:
            return {
                "received": self.received,
                "streams": {k: round(time.time() - v[0], 2) for k, v in self._latest.items()},
                "last_error": self.last_error,
            }


cache = DetectionCache()

# 由 bridge 注册，用于在同一处查看注入侧统计
extra_stats_provider = None


@router.post("/api/corerain/detections")
async def ingest_detections(request: Request):
    """接收 SoC 侧检测结果（高频调用，保持轻量）"""
    try:
        payload = await request.json()
    except Exception as exc:  # 坏包不应影响主流程
        cache.last_error = str(exc)
        return {"ok": False, "error": "bad json"}

    stream_id = str(payload.get("stream_id") or "")
    boxes = payload.get("boxes") or []
    if not stream_id:
        return {"ok": False, "error": "missing stream_id"}
    if not isinstance(boxes, list):
        boxes = []
    cache.update(stream_id, boxes)
    return {"ok": True}


@router.get("/api/corerain/stats")
async def corerain_stats():
    data = cache.stats()
    if extra_stats_provider is not None:
        try:
            data["bridge"] = extra_stats_provider()
        except Exception as exc:  # 统计失败不影响主链路
            data["bridge"] = {"error": str(exc)}
    return data


@router.get("/api/corerain/latest")
async def corerain_latest(stream_id: str = ""):
    """调试用：回看某一路最新一帧的原始检测框（归一化坐标）"""
    return cache.snapshot(stream_id)
