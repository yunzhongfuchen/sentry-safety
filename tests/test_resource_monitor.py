"""资源监控日志测试：不依赖真实 GPU / Windows。"""

import json
import logging
import time

from backend import resource_monitor as rm


class _Memory:
    total = 16 * 1024 ** 3
    available = 8 * 1024 ** 3
    percent = 50.0


class _Disk:
    total = 100 * 1024 ** 3
    free = 40 * 1024 ** 3
    percent = 60.0


class _Process:
    pid = 1234

    def memory_info(self):
        return type("Mem", (), {"rss": 256 * 1024 ** 2})()

    def num_threads(self):
        return 12


class _CameraManager:
    def get_all_status(self):
        return [
            {"camera_id": "cam-1", "status": "connected", "decoder_backend": "cpu"},
            {"camera_id": "cam-2", "status": "error", "decoder_backend": "gpu"},
        ]


class _VLMQueue:
    queue_depth = {"p0": 1, "p1": 2}


class _LoopGuard:
    def lag(self):
        return 0.25


class _GPUProbe:
    def __init__(self, result=None, error=None):
        self.result = result or {}
        self.error = error

    def sample(self):
        if self.error:
            raise OSError(self.error)
        return self.result


def test_parse_nvidia_csv():
    output = "45, 1024, 8192, 55, NVIDIA GeForce RTX 4060\n"
    result = rm.parse_nvidia_smi(output)
    assert result == {
        "utilization_percent": 45.0,
        "memory_used_mb": 1024.0,
        "memory_total_mb": 8192.0,
        "temperature_c": 55.0,
        "name": "NVIDIA GeForce RTX 4060",
    }


def test_parse_nvidia_csv_rejects_bad_data():
    assert rm.parse_nvidia_smi("N/A, [N/A], [N/A], [N/A], unknown\n") == {}
    assert rm.parse_nvidia_smi("") == {}


def test_collect_snapshot_contains_resources_and_runtime(monkeypatch):
    monkeypatch.setattr(rm.psutil, "cpu_percent", lambda interval=None: 23.5)
    monkeypatch.setattr(rm.psutil, "virtual_memory", lambda: _Memory())
    monkeypatch.setattr(rm.psutil, "disk_usage", lambda path: _Disk())
    monkeypatch.setattr(rm.psutil, "Process", lambda: _Process())
    monkeypatch.setattr(
        rm,
        "get_torch_cuda_memory",
        lambda: {"available": True, "allocated_mb": 1024.0, "reserved_mb": 2048.0},
    )

    snapshot = rm.collect_snapshot(
        camera_manager=_CameraManager(),
        vlm_queue=_VLMQueue(),
        loop_guard=_LoopGuard(),
        gpu_probe=_GPUProbe({"utilization_percent": 40.0}),
    )

    assert snapshot["cpu_percent"] == 23.5
    assert snapshot["memory"]["used_mb"] == 8192.0
    assert snapshot["disk"]["free_gb"] == 40.0
    assert snapshot["process"]["rss_mb"] == 256.0
    assert snapshot["process"]["threads"] == 12
    assert snapshot["process"]["cuda_memory"] == {
        "available": True,
        "allocated_mb": 1024.0,
        "reserved_mb": 2048.0,
    }
    assert snapshot["cameras"] == {
        "total": 2,
        "online": 1,
        "offline_ids": ["cam-2"],
        "decoder_backends": {"cpu": 1, "gpu": 1},
    }
    assert snapshot["vlm_queue"] == {"p0": 1, "p1": 2}
    assert snapshot["event_loop_lag_seconds"] == 0.25
    assert snapshot["gpu"]["utilization_percent"] == 40.0


def test_monitor_writes_independent_json_lines(tmp_path):
    path = tmp_path / "resources.log"
    monitor = rm.ResourceMonitor(
        log_path=path,
        interval_seconds=0.02,
        gpu_probe=_GPUProbe(),
    )
    monitor.start()
    try:
        deadline = time.time() + 2
        while time.time() < deadline:
            if path.exists() and "heartbeat" in path.read_text(encoding="utf-8"):
                break
            time.sleep(0.02)
    finally:
        monitor.stop()

    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line]
    records = [json.loads(line.split(" | ", 1)[1]) for line in lines]
    assert records[0]["event"] == "startup"
    assert any(record["event"] == "heartbeat" for record in records)
    assert records[-1]["event"] == "stopped"
    assert not monitor.is_alive()


def test_gpu_probe_failure_does_not_break_snapshot():
    snapshot = rm.collect_snapshot(gpu_probe=_GPUProbe(error="GPU unavailable"))
    assert snapshot["gpu"] == {"available": False, "error": "GPU unavailable"}


def test_collect_snapshot_handles_unavailable_cuda(monkeypatch):
    monkeypatch.setattr(rm.psutil, "cpu_percent", lambda interval=None: 1.0)
    monkeypatch.setattr(rm.psutil, "virtual_memory", lambda: _Memory())
    monkeypatch.setattr(rm.psutil, "disk_usage", lambda path: _Disk())
    monkeypatch.setattr(rm.psutil, "Process", lambda: _Process())
    monkeypatch.setattr(rm, "get_torch_cuda_memory", lambda: {"available": False, "error": "CUDA unavailable"})

    snapshot = rm.collect_snapshot()

    assert snapshot["process"]["cuda_memory"] == {"available": False, "error": "CUDA unavailable"}


def test_collect_snapshot_handles_cuda_probe_failure(monkeypatch):
    monkeypatch.setattr(rm.psutil, "cpu_percent", lambda interval=None: 1.0)
    monkeypatch.setattr(rm.psutil, "virtual_memory", lambda: _Memory())
    monkeypatch.setattr(rm.psutil, "disk_usage", lambda path: _Disk())
    monkeypatch.setattr(rm.psutil, "Process", lambda: _Process())

    def fail():
        raise RuntimeError("CUDA query failed")

    monkeypatch.setattr(rm, "get_torch_cuda_memory", fail)

    snapshot = rm.collect_snapshot()

    assert snapshot["process"]["cuda_memory"]["available"] is False
    assert snapshot["process"]["cuda_memory"]["error"] == "CUDA query failed"
