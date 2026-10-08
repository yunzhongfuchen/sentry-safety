"""远端检测适配器：in-flight 守卫 + 复用 _judge/_handle_standard_detection"""
import base64
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from backend.detection_registry import registry
from backend.remote.result import rebuild_raw_by_path, pose_result_from_subjects

logger = logging.getLogger(__name__)


class RemoteDetector:
    def __init__(self, multi_detector, remote_manager, safety_detector, max_workers: int = 8):
        self.multi_detector = multi_detector
        self.remote_manager = remote_manager
        self.safety_detector = safety_detector
        self._inflight = {}          # (camera_id, dtype) -> request_id
        self._pending = {}           # request_id -> (camera_id, [dtypes])
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="remote-detect")

    # -- lifecycle -----------------------------------------------------
    def start(self) -> None:
        logger.info("RemoteDetector started")

    def stop(self) -> None:
        self._executor.shutdown(wait=False)

    # -- guards --------------------------------------------------------
    def is_remote(self, camera_id: str) -> bool:
        return self.remote_manager.is_remote(camera_id)

    def is_busy(self, camera_id: str, dtype: str) -> bool:
        with self._lock:
            return (camera_id, dtype) in self._inflight

    def register_pending(self, camera_id: str, dtypes: list):
        with self._lock:
            free = [d for d in dtypes if (camera_id, d) not in self._inflight]
            if not free:
                return None
            rid = str(uuid.uuid4())
            for d in free:
                self._inflight[(camera_id, d)] = rid
            self._pending[rid] = (camera_id, free)
            return rid

    def _clear(self, rid: str):
        with self._lock:
            entry = self._pending.pop(rid, None)
            if entry:
                camera_id, dtypes = entry
                for d in dtypes:
                    self._inflight.pop((camera_id, d), None)
        return entry

    def on_error(self, request_id: str) -> None:
        self._clear(request_id)

    # -- dispatch ------------------------------------------------------
    def submit_detect(self, camera_id: str, dtypes: list) -> None:
        rid = self.register_pending(camera_id, dtypes)
        if rid is None:
            return
        client = self.remote_manager.client_for(camera_id)
        if client is None:
            self._clear(rid)
            return
        with self._lock:
            pending = list(self._pending.get(rid, (None, []))[1])
        self._executor.submit(self._run_detect, client, camera_id, pending, rid)

    def _run_detect(self, client, camera_id, dtypes, rid):
        payload = client.detect(camera_id, dtypes, rid)
        if payload is None:
            self.on_error(rid)
        # 成功时由 /api/worker/result 触发 on_worker_result（含帧），此处不处理

    # -- result --------------------------------------------------------
    def on_worker_result(self, payload: dict) -> None:
        rid = payload.get("request_id")
        entry = self._clear(rid)
        if entry is None:
            return
        camera_id, dtypes = entry
        frame = self._decode_frame(payload.get("frame_jpeg_b64"))
        if frame is None:
            logger.warning(f"remote result for {camera_id} has no decodable frame")
            return
        worker_types = payload.get("types") or {}
        now = time.time()
        for dtype in dtypes:
            schedule = self.multi_detector._schedules.get(camera_id, {}).get(dtype)
            if schedule is None:
                continue
            with self.multi_detector._lock:
                if self.multi_detector.is_in_cooldown(camera_id, dtype, now):
                    continue
                result = self._build_result(camera_id, dtype, worker_types, frame, schedule, payload)
                schedule.last_sample_seq = -1
                try:
                    self.multi_detector._handle_standard_detection(camera_id, dtype, frame, result, schedule, now=now)
                except Exception as e:
                    logger.error(f"remote result handling error [{camera_id}/{dtype}]: {e}")

    def _build_result(self, camera_id, dtype, worker_types, frame, schedule, payload) -> dict:
        type_def = registry.get(dtype) or {}
        if type_def.get("post_process") == "yolo_pose":
            return pose_result_from_subjects(type_def, (worker_types.get(dtype) or {}).get("pose_subjects"))
        raw = rebuild_raw_by_path(worker_types, dtype)
        roi_map = {dtype: (schedule.roi, schedule.roi_invert)} if schedule.roi else None
        results = self.safety_detector.judge([dtype], raw, frame, roi_map)
        result = results.get(dtype) or {"detected": False}
        if payload.get("roi_applied"):
            result["roi_applied"] = True
        return result

    @staticmethod
    def _decode_frame(jpeg_b64):
        if not jpeg_b64:
            return None
        try:
            buf = np.frombuffer(base64.b64decode(jpeg_b64), np.uint8)
            return cv2.imdecode(buf, cv2.IMREAD_COLOR)
        except Exception:
            return None
