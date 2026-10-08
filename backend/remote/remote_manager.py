"""worker 节点管理：加载配置、静态分配、下发 TaskSpec、健康状态"""
import json
import logging
from pathlib import Path
from typing import Optional

from backend.remote.assignment import assign_cameras
from backend.remote.task_spec import build_task_spec
from backend.remote.worker_client import WorkerClient

logger = logging.getLogger(__name__)

CONFIG_FILE = Path(__file__).parent.parent.parent / "config" / "workers.json"


class RemoteManager:
    def __init__(self, config: dict):
        self.config = config
        self.token = config.get("shared_token", "")
        self.timeout_ms = config.get("request_timeout_ms", 3000)
        self.enabled = bool(config.get("enabled", False))
        self.nodes = [n for n in config.get("nodes", []) if n.get("enabled", True)]
        self._camera_to_node = {}
        self._clients = {}

    @classmethod
    def from_config(cls) -> Optional["RemoteManager"]:
        if not CONFIG_FILE.exists():
            return None
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                return cls(json.load(f))
        except Exception as e:
            logger.warning(f"workers.json load failed: {e}")
            return None

    def start(self, camera_configs: list) -> None:
        if not self.enabled or not self.nodes:
            return
        node_ids = [n["id"] for n in self.nodes]
        bypass = {n["id"]: n["base_url"] for n in self.nodes}
        camera_ids = [c["camera_id"] for c in camera_configs]
        assigned = assign_cameras(camera_ids, node_ids)
        self._clients = {nid: WorkerClient(url, self.token, self.timeout_ms) for nid, url in bypass.items()}
        specs = {c["camera_id"]: c for c in camera_configs}
        self._camera_to_node = {}
        for nid, cams in assigned.items():
            for cid in cams:
                cam = specs.get(cid)
                if cam is None:
                    continue
                # I2：相机级关闭不激活（本地本就 inert，remote 分支会绕过该检查）
                if not cam.get("enabled", True):
                    logger.info(f"camera {cid} disabled, keeping local path")
                    continue
                enabled_types = {
                    dt for dt, cfg in (cam.get("detection_types") or {}).items()
                    if cfg.get("enabled", False)
                }
                if not enabled_types:
                    logger.info(f"camera {cid} has no enabled detection types, keeping local path")
                    continue
                spec = build_task_spec(cam)
                if spec is None:
                    logger.warning(f"camera {cid} has no convertible types, keeping local path")
                    continue
                # I3：相机级原子性——只要有一个 enabled 类型缺 bmodel，整机保留本地路径，
                # 既避免未转换类型被静默丢弃，也让 §13.1-4 的 CPU 回退在混合相机上生效
                missing = enabled_types - set(spec.get("types", {}).keys())
                if missing:
                    logger.warning(
                        f"camera {cid} enabled types {sorted(missing)} lack a converted bmodel; "
                        f"keeping the whole camera on the local path (per-camera atomicity)"
                    )
                    continue
                if not self._clients[nid].push_task(spec):
                    logger.warning(f"camera {cid} task push to {nid} failed, keeping local path")
                    continue
                self._camera_to_node[cid] = nid
        if not self._camera_to_node:
            logger.warning("RemoteManager: no camera has a convertible task; remote stays off")
            self._clients = {}
            return
        logger.info(f"RemoteManager started: {len(self._camera_to_node)} cameras on {len(node_ids)} nodes")

    def stop(self) -> None:
        self._camera_to_node = {}
        self._clients = {}

    def is_remote(self, camera_id: str) -> bool:
        return self.enabled and camera_id in self._camera_to_node

    def client_for(self, camera_id: str) -> Optional[WorkerClient]:
        nid = self._camera_to_node.get(camera_id)
        return self._clients.get(nid) if nid else None
