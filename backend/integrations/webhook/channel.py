"""
自定义 Webhook 告警推送通道实现

把告警报文以 JSON POST 发送到用户配置的任意 HTTP 接收地址。
报文结构规范：外层信封 {event, event_id, sent_at, data}，data 为报警业务数据。
成功判定：HTTP 200；若响应体是含 code 字段的 JSON，则要求 code == 0。
"""

import json
import logging
import time
from typing import Optional

import requests

from backend.detection_registry import registry
from backend.integrations.base import AlarmPushChannel

logger = logging.getLogger(__name__)


class WebhookChannel(AlarmPushChannel):
    """自定义 Webhook 通道：推送告警到用户配置的 HTTP 接口。

    types：订阅的检测类型列表；None 表示全部类型（含以后新增）。
    """

    name = "webhook"

    def __init__(self, url: str, types=None, timeout: float = 5.0, log=None, token: str = ""):
        self.url = url
        self.types = types
        self.timeout = timeout
        # 接收方要求的访问令牌，非空时以 Authorization 头透传（国经平台用）
        self.token = token
        self._log = log or (lambda msg, level="info": getattr(logger, level, logger.info)(msg))

    def build_event(
        self,
        event: str,
        record: dict,
        snapshot_b64: Optional[str],
        frames_b64: list,
    ) -> dict:
        """组装协议报文。alarm.created 带图片，alarm.reviewed 不带。"""
        type_def = registry.get(record.get("detection_type", "")) or {}
        data = {
            "id": record.get("id"),
            "camera_id": record.get("camera_id"),
            "detection_type": record.get("detection_type"),
            "detection_label": type_def.get("label", record.get("detection_type")),
            "level": record.get("level"),
            "status": record.get("status"),
            "time": record.get("time"),
            "confidence": record.get("confidence"),
            "reason": record.get("reason"),
            "small_model": record.get("small_model"),
            "vlm_review": record.get("vlm_review"),
            "source": record.get("source", "small_model"),
            "frame_count": record.get("frame_count", 0),
        }
        if event == "alarm.created":
            data["snapshot"] = snapshot_b64 or ""
            data["frames"] = frames_b64

        return {
            "event": event,
            "event_id": f"{record.get('id')}_{event.split('.')[-1]}",
            "sent_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
            "data": data,
        }

    def _post(self, payload: dict) -> bool:
        event_id = payload.get("event_id", "?")
        headers = {"Content-Type": "application/json; charset=utf-8"}
        if self.token:
            headers["Authorization"] = self.token
        try:
            # 内网 webhook 不走系统代理（HTTP_PROXY/HTTPS_PROXY），避免本机代理工具劫持
            with requests.Session() as session:
                session.trust_env = False
                resp = session.post(
                    self.url,
                    data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                    headers=headers,
                    timeout=self.timeout,
                )
        except Exception as e:
            self._log(f"Alarm push {event_id} to {self.url} failed: {e}", "error")
            return False

        if resp.status_code != 200:
            self._log(f"Alarm push {event_id} to {self.url} failed: HTTP {resp.status_code}", "error")
            return False

        # 接收方返回含 code 字段的 JSON 时按约定要求 code == 0；非 JSON 响应视为成功
        try:
            body = resp.json()
        except ValueError:
            body = None
        if isinstance(body, dict) and "code" in body and body["code"] != 0:
            self._log(f"Alarm push {event_id} to {self.url} rejected: body={resp.text[:200]}", "error")
            return False

        self._log(f"Alarm push {event_id} to {self.url} succeeded", "info")
        return True

    def send_created(self, record: dict, snapshot_b64: Optional[str], frames_b64: list) -> bool:
        return self._post(self.build_event("alarm.created", record, snapshot_b64, frames_b64))

    def send_reviewed(self, record: dict) -> bool:
        return self._post(self.build_event("alarm.reviewed", record, None, []))
