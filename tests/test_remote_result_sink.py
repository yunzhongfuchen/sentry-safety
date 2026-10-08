import pytest
import time
from backend.remote.remote_api import ResultSink


def test_valid_result_calls_back():
    seen = []
    sink = ResultSink("tok", on_result=seen.append)
    out = sink.handle_result("tok", {"request_id": "r1", "camera_id": "cam1"})
    assert out == {"status": "ok"}
    assert len(seen) == 1


def test_duplicate_request_id_ignored():
    seen = []
    sink = ResultSink("tok", on_result=seen.append)
    sink.handle_result("tok", {"request_id": "r1"})
    out = sink.handle_result("tok", {"request_id": "r1"})
    assert out == {"status": "duplicate"}
    assert len(seen) == 1


def test_bad_token_rejected():
    sink = ResultSink("tok", on_result=lambda p: None)
    with pytest.raises(PermissionError):
        sink.handle_result("bad", {"request_id": "r1"})


def test_heartbeat():
    sink = ResultSink("tok", on_result=lambda p: None)
    assert sink.handle_heartbeat("tok", {"node_id": "n1"}) == {"status": "ok"}


def test_seen_pruned_by_age():
    sink = ResultSink("tok", on_result=lambda p: None, max_age_s=0.05, max_entries=1000)
    sink.handle_result("tok", {"request_id": "r1"})
    time.sleep(0.1)
    sink.handle_result("tok", {"request_id": "r2"})
    assert "r1" not in sink._seen
    assert "r2" in sink._seen


def test_seen_hard_cap_backstop():
    sink = ResultSink("tok", on_result=lambda p: None, max_age_s=1000.0, max_entries=3)
    for i in range(5):
        sink.handle_result("tok", {"request_id": f"r{i}"})
    assert len(sink._seen) == 3
    assert "r0" not in sink._seen
    assert "r4" in sink._seen
