"""N460H（鲲云）加速卡检测结果接收端。

SoC 侧 soc_stream_service 会把每帧检测结果以 JSON POST 到
``/api/corerain/detections``，本模块只做缓存，不做任何推理。

payload 形如::

    {"stream_id": "1_1999281863", "seq": 1552, "ts_ms": 1794465370894,
     "boxes": [{"label": "no_vest", "score": 0.71,
                "x": 0.355, "y": 0.557, "w": 0.041, "h": 0.082}]}

其中 x/y/w/h 均为相对整帧的归一化坐标。
"""

import base64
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
        # (到达时刻, 框列表, 缩略图 (w, h, nv12 bytes) 或 None)
        self._latest: Dict[str, Tuple[float, List[dict], object]] = {}
        # 最近一封「带缩略图」的完整 payload。
        # 卡侧缩略图限频 200ms，而框是 25fps；如果只保留 _latest，
        # 后续不带图的封会把 thumb 冲成 None，判定就退回「后端解码帧 +
        # 猜延迟」的老路（实测 7/8 的记录都掉进去了）。这里单独留一份
        # 带图的封，保证「框 + 画」永远出自同一封。
        self._thumb_latest: Dict[str, Tuple[float, List[dict], object]] = {}
        # 卡侧 payload 里的 ts_ms（卡侧入队时刻）与本地接收时刻的差，
        # 用来判断上报链路有没有积压：正常应 < 100ms，上千 ms 说明队列在堆积
        self._lag_ms: Dict[str, float] = {}
        self.received = 0
        self.thumb_received = 0
        self.last_error: Optional[str] = None

    def update(self, stream_id: str, boxes: List[dict], ts_ms: Optional[float] = None,
               thumb: object = None) -> None:
        with self._lock:
            now = time.time()
            self._latest[stream_id] = (now, boxes, thumb)
            if ts_ms:
                self._lag_ms[stream_id] = now * 1000.0 - float(ts_ms)
            if thumb is not None:
                self._thumb_latest[stream_id] = (now, boxes, thumb)
                self.thumb_received += 1
            self.received += 1

    def _find(self, stream_id: str, table: Optional[Dict] = None):
        """按 stream_id 取值；以 '*' 结尾时前缀匹配（取到达时刻最新的）"""
        table = self._latest if table is None else table
        prefix = stream_id[:-1] if stream_id.endswith("*") else None
        with self._lock:
            if prefix is None:
                return table.get(stream_id)
            item = None
            for key, value in table.items():
                if key.startswith(prefix):
                    if item is None or value[0] > item[0]:
                        item = value
            return item

    def peek(self, stream_id: str, max_age: float = 2.0) -> Optional[Tuple[float, List[dict]]]:
        """取最新检测框及其到达时间；stream_id 以 '*' 结尾时按前缀匹配
        （host_stream 的 stream_id 形如 ``1_1999281863``，末段每次启动都会变）"""
        item = self._find(stream_id)
        if item is None:
            return None
        ts, boxes, _thumb = item
        if time.time() - ts > max_age:
            return None
        return ts, boxes

    def peek_full(self, stream_id: str, max_age: float = 2.0):
        """取「框 + 卡侧缩略图」，优先用最近一封**带图**的 payload。

        框和缩略图必须同属一封，否则又会变成「拿最新的框配旧的画」。
        带图的封每 200ms 才有一封（卡侧限频），这里直接以它为准；
        完全没有带图的封时才回退到最新一封（thumb 为 None，由调用方
        走延迟补偿的老路）。"""
        item = self._find(stream_id, self._thumb_latest)
        if item is None:
            item = self._find(stream_id)
        if item is None:
            return None
        ts, boxes, thumb = item
        # 缩略图是 5 次/秒，比框稀疏，过期阈值要放宽一点，
        # 否则一次抖动就把判定打回延迟补偿的路径
        limit = max(max_age, 0.8) if thumb is not None else max_age
        if time.time() - ts > limit:
            return None
        return ts, boxes, thumb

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
        for key, (ts, boxes, thumb) in items:
            result[key] = {
                "age": round(now - ts, 2),
                "boxes": boxes[:200],
                "thumb": bool(thumb),
            }
        return result

    def stats(self) -> dict:
        with self._lock:
            return {
                "received": self.received,
                "thumb_received": self.thumb_received,
                "streams": {k: round(time.time() - v[0], 2) for k, v in self._latest.items()},
                "report_lag_ms": {k: round(v) for k, v in self._lag_ms.items()},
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

    thumb = None
    raw_thumb = payload.get("thumb")
    if raw_thumb:
        try:
            thumb_w = int(payload.get("thumb_w") or 0)
            thumb_h = int(payload.get("thumb_h") or 0)
            data = base64.b64decode(raw_thumb)
            if thumb_w > 0 and thumb_h > 0 and len(data) >= thumb_w * thumb_h * 3 // 2:
                thumb = (thumb_w, thumb_h, data)
        except Exception as exc:  # 缩略图坏了不影响框
            logger.debug("corerain thumb decode failed: %s", exc)

    cache.update(stream_id, boxes, payload.get("ts_ms"), thumb)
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


@router.get("/api/corerain/thumb/{stream_id:path}")
async def corerain_thumb(stream_id: str):
    """调试用：回传卡侧缩略图（NV12 -> JPEG）。

    这张图与同一封 payload 里的检测框**严格同帧**，是排查「框和画面
    是否同步」的唯一可靠基准：把它和 ``/cameras/{id}/stream`` 的画面
    做内容比对，就能量出框相对画面滞后（或超前）了多少。
    响应头 ``X-Arrival-Ts`` 是本机收到该封的时刻。
    """
    from fastapi import Response

    item = cache.peek_full(stream_id, max_age=10.0)
    if item is None:
        return {"error": "no payload"}
    ts, boxes, thumb = item
    if not thumb:
        return {"error": "no thumb in payload"}
    try:
        import cv2
        import numpy as np

        w, h, data = thumb
        need = w * h * 3 // 2
        if w <= 0 or h <= 0 or len(data) < need:
            return {"error": "bad thumb size"}
        arr = np.frombuffer(data[:need], dtype=np.uint8).reshape(h * 3 // 2, w)
        bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return {"error": "encode failed"}
    except Exception as exc:  # 调试端点，失败不影响主链路
        return {"error": f"decode failed: {exc}"}
    return Response(content=buf.tobytes(), media_type="image/jpeg",
                    headers={"X-Arrival-Ts": f"{ts:.3f}", "X-Age": f"{time.time() - ts:.3f}"})
