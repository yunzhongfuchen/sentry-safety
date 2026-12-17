"""独立资源监控日志。

每 30 秒向 logs/resources.log 写一行 JSON，记录系统资源与运行状态。
不修改业务状态；GPU 查询失败时安全降级，绝不影响主服务。
"""

import json
import logging
import logging.handlers
import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path

try:
    import psutil
except ImportError:  # 依赖缺失时仍可启动，明确记录不可用
    psutil = None

logger = logging.getLogger("backend.resources")


def parse_nvidia_smi(output: str) -> dict:
    """解析 nvidia-smi 的单行 CSV 指标。"""
    try:
        util, used, total, temperature, name = output.strip().split(",", 4)
        result = {"name": name.strip()}
        for key, raw in (
            ("utilization_percent", util),
            ("memory_used_mb", used),
            ("memory_total_mb", total),
            ("temperature_c", temperature),
        ):
            try:
                result[key] = float(raw)
            except (TypeError, ValueError):
                if key == "utilization_percent":
                    return {}
        return result
    except (ValueError, AttributeError):
        return {}


def _hidden_subprocess(command, timeout):
    kwargs = {"capture_output": True, "text": True, "timeout": timeout}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(command, **kwargs)


class GPUProbe:
    """NVIDIA 指标采样；非 NVIDIA 或工具缺失时返回不可用。"""

    def __init__(self):
        self._executable = shutil.which("nvidia-smi")
        self._retry_after = 0.0
        self._last_error = None

    def sample(self) -> dict:
        if not self._executable:
            return {"available": False, "error": "nvidia-smi not found"}
        if time.monotonic() < self._retry_after:
            return {"available": False, "error": self._last_error}
        try:
            result = _hidden_subprocess(
                [
                    self._executable,
                    "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,name",
                    "--format=csv,noheader,nounits",
                ],
                timeout=3,
            )
            if result.returncode != 0:
                raise RuntimeError((result.stderr or "nvidia-smi failed").strip()[:200])
            metrics = parse_nvidia_smi(result.stdout)
            if not metrics:
                raise RuntimeError("invalid nvidia-smi output")
            self._retry_after = 0.0
            return {"available": True, **metrics}
        except Exception as exc:
            self._last_error = str(exc)[:200]
            self._retry_after = time.monotonic() + 300
            return {"available": False, "error": self._last_error}


def get_gpu_info() -> list:
    """启动时读取 Windows 显卡名称与驱动版本，仅执行一次。"""
    if os.name != "nt":
        return []
    command = (
        "Get-CimInstance Win32_VideoController | "
        "Select-Object Name,DriverVersion,DriverDate | ConvertTo-Json -Compress"
    )
    try:
        result = _hidden_subprocess(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
            timeout=10,
        )
        if result.returncode != 0:
            return []
        data = json.loads(result.stdout or "[]")
        return data if isinstance(data, list) else [data]
    except Exception:
        return []


def _safe_call(callback, default):
    try:
        return callback()
    except Exception as exc:
        logger.warning("resource probe failed: %s", exc)
        if isinstance(default, dict):
            return {**default, "error": str(exc)[:200]}
        return default


def get_torch_cuda_memory() -> dict:
    """读取当前 PyTorch 进程实际分配与缓存保留的 CUDA 显存（MB）。"""
    try:
        import torch
    except ImportError:
        return {"available": False, "error": "torch not installed"}
    if not torch.cuda.is_available():
        return {"available": False, "error": "CUDA unavailable"}
    return {
        "available": True,
        "allocated_mb": round(torch.cuda.memory_allocated() / 1024 ** 2, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 1024 ** 2, 1),
    }


def collect_snapshot(camera_manager=None, vlm_queue=None, loop_guard=None, gpu_probe=None) -> dict:
    """采集一次资源快照；所有探测均隔离异常。"""
    snapshot = {
        "event": "heartbeat",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "system": {},
        "process": {},
        "cameras": {},
        "gpu": {},
    }
    if psutil is None:
        snapshot["system"]["error"] = "psutil not installed"
    else:
        snapshot["cpu_percent"] = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        snapshot["memory"] = {
            "total_mb": round(memory.total / 1024 ** 2, 1),
            "used_mb": round((memory.total - memory.available) / 1024 ** 2, 1),
            "available_mb": round(memory.available / 1024 ** 2, 1),
            "percent": memory.percent,
        }
        disk_path = str(Path(__file__).resolve().parent.parent)
        disk = psutil.disk_usage(disk_path)
        snapshot["disk"] = {
            "path": disk_path,
            "total_gb": round(disk.total / 1024 ** 3, 1),
            "free_gb": round(disk.free / 1024 ** 3, 1),
            "percent": disk.percent,
        }
        process = psutil.Process()
        snapshot["process"] = {
            "pid": process.pid,
            "rss_mb": round(process.memory_info().rss / 1024 ** 2, 1),
            "threads": process.num_threads(),
        }
        snapshot["process"]["cuda_memory"] = _safe_call(
            get_torch_cuda_memory, {"available": False}
        )

    if camera_manager is not None:
        statuses = _safe_call(camera_manager.get_all_status, [])
        backends = {}
        for status in statuses:
            backend = status.get("decoder_backend", "cpu")
            backends[backend] = backends.get(backend, 0) + 1
        snapshot["cameras"] = {
            "total": len(statuses),
            "online": sum(1 for status in statuses if status.get("status") == "connected"),
            "offline_ids": [
                status.get("camera_id", "?")
                for status in statuses
                if status.get("status") != "connected"
            ],
            "decoder_backends": backends,
        }

    if vlm_queue is not None:
        snapshot["vlm_queue"] = _safe_call(lambda: vlm_queue.queue_depth, {})
    if loop_guard is not None:
        snapshot["event_loop_lag_seconds"] = round(_safe_call(loop_guard.lag, None) or 0.0, 3)

    if gpu_probe is not None:
        snapshot["gpu"] = _safe_call(gpu_probe.sample, {"available": False})
    return snapshot


def _warning_reasons(snapshot: dict) -> list:
    reasons = []
    if snapshot.get("cpu_percent", 0) >= 90:
        reasons.append("cpu>=90%")
    if snapshot.get("memory", {}).get("percent", 0) >= 90:
        reasons.append("memory>=90%")
    if snapshot.get("disk", {}).get("percent", 0) >= 90:
        reasons.append("disk>=90%")
    if snapshot.get("event_loop_lag_seconds", 0) >= 5:
        reasons.append("event_loop_lag>=5s")
    gpu = snapshot.get("gpu", {})
    if gpu.get("memory_total_mb") and gpu.get("memory_used_mb", 0) / gpu["memory_total_mb"] >= 0.95:
        reasons.append("gpu_memory>=95%")
    return reasons


class ResourceMonitor:
    """后台资源采样线程。独立 handler，不向 backend.log 重复输出。"""

    def __init__(
        self,
        log_path,
        interval_seconds=30,
        camera_manager=None,
        vlm_queue=None,
        loop_guard=None,
        gpu_probe=None,
    ):
        self.log_path = Path(log_path)
        self.interval_seconds = max(1.0, float(interval_seconds))
        self.camera_manager = camera_manager
        self.vlm_queue = vlm_queue
        self.loop_guard = loop_guard
        self.gpu_probe = gpu_probe or GPUProbe()
        self._stop_event = threading.Event()
        self._thread = None
        self._logger = logging.getLogger(f"backend.resources.{id(self)}")
        self._logger.setLevel(logging.INFO)
        self._logger.propagate = False
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        retention = int(os.getenv("LOG_RETENTION_DAYS", "14"))
        self._handler = logging.handlers.TimedRotatingFileHandler(
            self.log_path,
            when="midnight",
            backupCount=retention,
            encoding="utf-8",
        )
        self._handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
        self._logger.addHandler(self._handler)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="resource-monitor", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        self._write("stopped", {"event": "stopped"})
        self._handler.flush()
        self._logger.removeHandler(self._handler)
        self._handler.close()

    def is_alive(self):
        return bool(self._thread and self._thread.is_alive())

    def _write(self, event, payload):
        payload["event"] = event
        reasons = _warning_reasons(payload)
        if reasons:
            payload["warnings"] = reasons
        self._logger.log(logging.WARNING if reasons else logging.INFO, json.dumps(payload, ensure_ascii=False))

    def _run(self):
        self._write(
            "startup",
            {
                "event": "startup",
                "system": {
                    "platform": platform.platform(),
                    "python": platform.python_version(),
                    "gpu_info": _safe_call(get_gpu_info, []),
                },
            },
        )
        while not self._stop_event.is_set():
            snapshot = collect_snapshot(
                camera_manager=self.camera_manager,
                vlm_queue=self.vlm_queue,
                loop_guard=self.loop_guard,
                gpu_probe=self.gpu_probe,
            )
            self._write("heartbeat", snapshot)
            self._stop_event.wait(self.interval_seconds)
