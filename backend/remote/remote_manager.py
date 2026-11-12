"""worker 节点管理：加载配置、静态分配、下发 TaskSpec、健康状态"""
import json
import logging
import threading
import time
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
        self.capture_mode = str(config.get("capture_mode", "continuous") or "continuous").lower()
        self.capture_idle_close_s = float(config.get("capture_idle_close_s", 3.0))
        self._camera_to_node = {}
        self._clients = {}
        self._camera_types = {}
        self.health_interval_s = float(config.get("health_interval_s", 5.0))
        self._health = {}
        self._health_lock = threading.Lock()
        self._health_thread = None
        self._health_stop = threading.Event()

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
        camera_ids = [c["camera_id"] for c in camera_configs]
        assigned = assign_cameras(camera_ids, node_ids)
        self._clients = self._build_clients()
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
                spec = build_task_spec(cam, capture_mode=self.capture_mode,
                                       capture_idle_close_s=self.capture_idle_close_s)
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
                self._camera_types[cid] = self._dispatchable_types(spec)
        if not self._camera_to_node:
            logger.warning("RemoteManager: no camera has a convertible task; remote stays off")
            self._clients = {}
            return
        logger.info(f"RemoteManager started: {len(self._camera_to_node)} cameras on {len(node_ids)} nodes")
        self._start_health_polling()

    def stop(self) -> None:
        self._health_stop.set()
        self._camera_to_node = {}
        self._clients = {}
        self._camera_types = {}

    def is_remote(self, camera_id: str) -> bool:
        return self.enabled and camera_id in self._camera_to_node

    def client_for(self, camera_id: str) -> Optional[WorkerClient]:
        nid = self._camera_to_node.get(camera_id)
        return self._clients.get(nid) if nid else None

    def types_for(self, camera_id: str) -> set:
        """该相机 worker 可推理的类型集合（已启用 + 仅预览），未走远端时为空的 set。"""
        return set(self._camera_types.get(camera_id, set()))

    def camera_health(self, camera_id: str) -> Optional[dict]:
        """该相机所在节点最近一次 GET /health 中的相机条目
        （含 connected/frame_seq/frame_age_s）；未轮询到/节点不可达返回 None。"""
        nid = self._camera_to_node.get(camera_id)
        if not nid:
            return None
        with self._health_lock:
            entry = self._health.get(nid)
        if not entry:
            return None
        return entry["cameras"].get(camera_id)

    def node_health_ts(self, node_id: str) -> Optional[float]:
        """节点最近一次 /health 的采集时间戳；从未采集返回 None。"""
        with self._health_lock:
            entry = self._health.get(node_id)
        return entry["ts"] if entry else None

    def _start_health_polling(self) -> None:
        if self._health_thread is not None and self._health_thread.is_alive():
            return
        self._health_stop.clear()
        self._health_thread = threading.Thread(
            target=self._health_loop, daemon=True, name="remote-health"
        )
        self._health_thread.start()

    def _health_loop(self) -> None:
        while not self._health_stop.wait(self.health_interval_s):
            try:
                self._poll_health_once()
            except Exception as e:
                logger.warning(f"remote health poll failed: {e}")

    def _poll_health_once(self) -> None:
        """轮询各节点 /health，缓存每路相机的 connected/frame_seq/frame_age_s。"""
        for nid, client in list(self._clients.items()):
            payload = client.fetch_health()
            cams = {}
            if payload:
                for c in payload.get("cameras", []) or []:
                    cid = c.get("camera_id")
                    if not cid:
                        continue
                    cams[cid] = {
                        "connected": bool(c.get("connected")),
                        "frame_seq": c.get("frame_seq"),
                        "frame_age_s": c.get("frame_age_s"),
                    }
            with self._health_lock:
                self._health[nid] = {"ts": time.time(), "cameras": cams}


    # ------------------------------------------------------------ 运行时热更新
    @staticmethod
    def _dispatchable_types(spec: dict) -> set:
        """worker 能跑的全部类型 = types ∪ preview_types（与 worker.detect 的口径一致）。"""
        return set(spec.get("types", {})) | set(spec.get("preview_types", {}))

    def _build_clients(self) -> dict:
        return {n["id"]: WorkerClient(n["base_url"], self.token, self.timeout_ms)
                for n in self.nodes}

    def _ensure_clients(self) -> None:
        # start() 在"无任何可转换相机"时会清空 _clients；运行时又出现可下发的相机时需重建
        if not self._clients:
            self._clients = self._build_clients()

    def _pick_node(self) -> Optional[str]:
        """给运行时新增的远端相机挑一个负载最轻的节点（并列时按配置顺序）。"""
        if not self._clients:
            return None
        load = {nid: 0 for nid in self._clients}
        for nid in self._camera_to_node.values():
            if nid in load:
                load[nid] += 1
        return min(load, key=lambda nid: load[nid])

    def on_camera_config_changed(self, camera_config: dict) -> None:
        """相机配置变更后按需重新下发/撤销 TaskSpec。

        与 start() 一致地做相机级/类型级原子性判断：只要有 enabled 类型缺 bmodel，
        整机保留本地路径并撤销已有远端任务；否则下发最新 spec。
        """
        if not self.enabled or not self.nodes:
            return
        cid = (camera_config or {}).get("camera_id")
        if not cid:
            return
        self._ensure_clients()
        enabled_types = {
            dt for dt, cfg in (camera_config.get("detection_types") or {}).items()
            if cfg.get("enabled", False)
        }
        spec = None
        if camera_config.get("enabled", True):
            spec = build_task_spec(
                camera_config,
                capture_mode=self.capture_mode,
                capture_idle_close_s=self.capture_idle_close_s,
            )
        spec_types = set(spec.get("types", {}).keys()) if spec else set()
        if enabled_types - spec_types:
            logger.warning(
                f"camera {cid} enabled types {sorted(enabled_types - spec_types)} lack a converted "
                f"bmodel; reverting to the local path (per-camera atomicity)"
            )
            spec = None
            spec_types = set()

        old_node = self._camera_to_node.get(cid)
        if spec is None:
            client = self._clients.get(old_node) if old_node else None
            if client is not None:
                client.remove_task(cid)
            self._camera_to_node.pop(cid, None)
            self._camera_types.pop(cid, None)
            return

        node_id = old_node if old_node in self._clients else self._pick_node()
        client = self._clients.get(node_id) if node_id else None
        if client is None or not client.push_task(spec):
            logger.warning(f"camera {cid} task push failed, reverting to the local path")
            if client is not None:
                client.remove_task(cid)
            self._camera_to_node.pop(cid, None)
            self._camera_types.pop(cid, None)
            return
        self._camera_to_node[cid] = node_id
        self._camera_types[cid] = self._dispatchable_types(spec)
