"""远端检测适配器：in-flight 守卫(带租约超时) + 复用 _judge/_handle_standard_detection"""
import base64
import logging
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional

import cv2
import numpy as np

from backend.detection_registry import registry
from backend.remote.result import rebuild_raw_by_path, pose_result_from_subjects

logger = logging.getLogger(__name__)

# 租约在 HTTP 超时之上额外宽限的秒数：worker 在 HTTP 截止点附近才返回的结果仍
# 会被接受（HTTP 客户端可能恰好在超时边界成功）；只有超过「HTTP 超时 + 宽限」
# 才判为真正超时并复位采样进度。该宽限不改变 HTTP 超时本身。
LEASE_GRACE_S = 1.0


class RemoteDetector:
    def __init__(self, multi_detector, remote_manager, safety_detector,
                 max_workers: int = 8, request_timeout_ms: float = 3000.0,
                 lease_grace_s: float = LEASE_GRACE_S, display_lease_s: float = 5.0):
        self.multi_detector = multi_detector
        self.remote_manager = remote_manager
        self.safety_detector = safety_detector
        self._timeout = max(0.1, request_timeout_ms / 1000.0)
        # 租约严格大于 HTTP 超时，保证边界到达的结果仍能落库（spec §6）
        self._lease = self._timeout + max(0.0, lease_grace_s)
        # (camera_id, dtype) -> (request_id, deadline)
        self._inflight = {}
        # request_id -> (camera_id, [dtypes])
        self._pending = {}
        # 监控主画面专用账本：与告警采样隔离，request_id -> (camera_id, [dtypes], callback, deadline)
        self._display_pending = {}
        self._display_lease = max(1.0, float(display_lease_s))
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
        now = time.time()
        with self._lock:
            expired = self._prune_expired_locked(now)
            busy = (camera_id, dtype) in self._inflight
        self._reset_expired(expired)
        return busy

    def register_pending(self, camera_id: str, dtypes: list):
        now = time.time()
        with self._lock:
            expired = self._prune_expired_locked(now)
            free = [d for d in dtypes if (camera_id, d) not in self._inflight]
            rid = None
            if free:
                rid = str(uuid.uuid4())
                deadline = now + self._lease
                for d in free:
                    self._inflight[(camera_id, d)] = (rid, deadline)
                self._pending[rid] = (camera_id, free)
        self._reset_expired(expired)
        return rid

    def _prune_expired_locked(self, now):
        """返回已超时的 [(camera_id, dtype, request_id), ...]；调用方释放 self._lock 后再做 reset"""
        expired = []
        for (cid, dtype), (rid, deadline) in list(self._inflight.items()):
            if now >= deadline:
                expired.append((cid, dtype, rid))
                self._inflight.pop((cid, dtype), None)
        for _cid, _dtype, rid in expired:
            entry = self._pending.get(rid)
            if entry:
                cid, dtypes = entry
                if not any(
                    (cid, d) in self._inflight and self._inflight[(cid, d)][0] == rid
                    for d in dtypes
                ):
                    self._pending.pop(rid, None)
        return expired

    def _reset_missed(self, camera_id, dtypes):
        """把失败/超时按『本轮未命中』处理：复位采样进度并推后下次尝试（spec §6）"""
        md = self.multi_detector
        with md._lock:
            for dtype in dtypes:
                schedule = md._schedules.get(camera_id, {}).get(dtype)
                if schedule is None:
                    continue
                md._reset_detection_progress(camera_id, dtype, schedule)
                schedule.last_run = time.time()

    def _reset_expired(self, expired):
        by_cam = {}
        for cid, dtype, _rid in expired:
            by_cam.setdefault(cid, []).append(dtype)
        for cid, dtypes in by_cam.items():
            self._reset_missed(cid, dtypes)

    def _clear(self, rid: str):
        with self._lock:
            entry = self._pending.pop(rid, None)
            if entry:
                camera_id, dtypes = entry
                for d in dtypes:
                    cur = self._inflight.get((camera_id, d))
                    if cur is not None and cur[0] == rid:
                        self._inflight.pop((camera_id, d), None)
        return entry

    def on_error(self, request_id: str) -> None:
        entry = self._clear(request_id)
        if entry:
            camera_id, dtypes = entry
            self._reset_missed(camera_id, dtypes)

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
        try:
            payload = client.detect(camera_id, dtypes, rid)
        except Exception as e:
            logger.warning(f"remote detect raised for {camera_id}: {e}")
            payload = None
        if payload is None:
            self.on_error(rid)
        # 成功时由 /api/worker/result 触发 on_worker_result（含帧），此处不处理

    # -- 监控主画面（只画框）-----------------------------------------
    def submit_display_detect(self, camera_id: str, dtypes: list, callback) -> Optional[str]:
        """为监控主画面提交一次远端检测，仅用于叠加检测框（不告警、不落库）。

        复用 worker 的 /detect 契约（fast-ack + 结果经 /api/worker/result 回传），
        但使用独立的 _display_pending 账本，避免污染告警采样的 in-flight 守卫、
        采样进度与冷却状态。callback 签名: (camera_id, results, frame_size)。
        返回 request_id；未派发（相机非远端/无客户端/类型为空）返回 None。
        """
        if not dtypes or not self.is_remote(camera_id):
            return None
        client = self.remote_manager.client_for(camera_id)
        if client is None:
            return None
        now = time.time()
        rid = str(uuid.uuid4())
        with self._lock:
            self._prune_display_locked(now)
            self._display_pending[rid] = (camera_id, list(dtypes), callback, now + self._display_lease)
            # 硬上限兜底：只画框的请求即使结果长期不达也不允许无界增长
            while len(self._display_pending) > 32:
                self._display_pending.pop(next(iter(self._display_pending)))
        self._executor.submit(self._run_display_detect, client, camera_id, list(dtypes), rid)
        return rid

    def remote_types_for(self, camera_id: str) -> set:
        """该相机已下发到 worker 的检测类型（主画面据此裁剪请求，避免下发不支持的类型）。"""
        return self.remote_manager.types_for(camera_id)

    def _prune_display_locked(self, now: float) -> None:
        for rid, entry in list(self._display_pending.items()):
            if now >= entry[3]:
                self._display_pending.pop(rid, None)

    def _run_display_detect(self, client, camera_id: str, dtypes: list, rid: str) -> None:
        try:
            payload = client.detect(camera_id, dtypes, rid)
        except Exception as e:
            logger.warning(f"remote display detect raised for {camera_id}: {e}")
            payload = None
        # 只有 worker 真正受理（accepted）才会走 /result 回传；否则立即释放账本
        if not payload or payload.get("status") != "accepted":
            with self._lock:
                entry = self._display_pending.pop(rid, None)
            # worker 未受理（busy/过期/HTTP 失败）时不会再有 /result 回传：立即通知
            # 调用方释放在途占位，否则主画面要空等整个租约才重试，表现为“框很久不刷新”。
            if entry is not None:
                callback = entry[2]
                try:
                    callback(camera_id, None, None)
                except Exception as e:
                    logger.warning(f"remote display release callback error for {camera_id}: {e}")

    def _handle_display_result(self, entry: tuple, payload: dict) -> None:
        camera_id, dtypes, callback = entry[0], entry[1], entry[2]
        frame = self._decode_frame(payload.get("frame_jpeg_b64"))
        if frame is None:
            return
        worker_types = payload.get("types") or {}
        results: Dict[str, dict] = {}
        for dtype in dtypes:
            type_def = registry.get(dtype) or {}
            try:
                if type_def.get("post_process") == "yolo_pose":
                    results[dtype] = pose_result_from_subjects(
                        type_def, (worker_types.get(dtype) or {}).get("pose_subjects"))
                else:
                    raw = rebuild_raw_by_path(worker_types, dtype)
                    results[dtype] = self.safety_detector.judge([dtype], raw, frame, None).get(dtype)
            except Exception as e:
                logger.error(f"remote display result build error [{camera_id}/{dtype}]: {e}")
        logger.info("display-path %s %s", camera_id,
                    {d: (bool((r or {}).get("detected")), round(float((r or {}).get("max_confidence") or 0.0), 3), len((r or {}).get("boxes") or [])) for d, r in results.items() if r})
        frame_size = (int(frame.shape[1]), int(frame.shape[0]))
        try:
            callback(camera_id, results, frame_size)
        except Exception as e:
            logger.error(f"remote display callback error for {camera_id}: {e}")

    # -- result --------------------------------------------------------
    def on_worker_result(self, payload: dict) -> None:
        rid = payload.get("request_id")
        with self._lock:
            display_entry = self._display_pending.pop(rid, None)
        if display_entry is not None:
            self._handle_display_result(display_entry, payload)
            return
        entry = self._clear(rid)
        if entry is None:
            return
        camera_id, dtypes = entry
        frame = self._decode_frame(payload.get("frame_jpeg_b64"))
        if frame is None:
            logger.warning(f"remote result for {camera_id} has no decodable frame")
            self._reset_missed(camera_id, dtypes)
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
                logger.info("alarm-path %s %s detected=%s conf=%.3f boxes=%d",
                            camera_id, dtype, result.get("detected"),
                            float(result.get("max_confidence") or 0.0),
                            len(result.get("boxes") or []))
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
