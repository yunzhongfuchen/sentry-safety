import pytest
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
