import backend.remote.remote_manager as rm


class _FakeClient:
    instances = []
    push_ok = True

    def __init__(self, base_url, token, timeout_ms=3000, session=None):
        self.base_url = base_url
        self.pushed = []
        self.__class__.instances.append(self)

    def push_task(self, spec):
        self.pushed.append(spec)
        return self.__class__.push_ok


def _setup(monkeypatch, assigned, specs_map, push_ok=True):
    _FakeClient.instances = []
    _FakeClient.push_ok = push_ok
    monkeypatch.setattr(rm, "assign_cameras", lambda cams, nodes: assigned)
    monkeypatch.setattr(rm, "build_task_spec", lambda cfg, chip="bm1684x": specs_map.get(cfg["camera_id"]))
    monkeypatch.setattr(rm, "WorkerClient", _FakeClient)
    return rm.RemoteManager({
        "enabled": True,
        "shared_token": "t",
        "nodes": [{"id": "n1", "base_url": "http://n1"}, {"id": "n2", "base_url": "http://n2"}],
    })


def test_unconvertible_camera_stays_local(monkeypatch):
    cams = [{"camera_id": "a"}, {"camera_id": "b"}]
    mgr = _setup(monkeypatch, {"n1": ["a", "b"], "n2": []}, {"a": {"camera_id": "a"}})
    mgr.start(cams)
    assert mgr.is_remote("a") is True
    assert mgr.client_for("a").base_url == "http://n1"
    assert mgr.is_remote("b") is False
    assert mgr.client_for("b") is None
    assert [s["camera_id"] for s in _FakeClient.instances[0].pushed] == ["a"]


def test_all_unconvertible_leaves_remote_off(monkeypatch):
    mgr = _setup(monkeypatch, {"n1": ["a"]}, {})
    mgr.start([{"camera_id": "a"}])
    assert mgr.is_remote("a") is False
    assert mgr.client_for("a") is None


def test_push_failure_stays_local(monkeypatch):
    mgr = _setup(monkeypatch, {"n1": ["a"]}, {"a": {"camera_id": "a"}}, push_ok=False)
    mgr.start([{"camera_id": "a"}])
    assert mgr.is_remote("a") is False


def test_disabled_manager_starts_nothing(monkeypatch):
    mgr = rm.RemoteManager({"enabled": False, "nodes": [{"id": "n1", "base_url": "http://n1"}]})
    mgr.start([{"camera_id": "a"}])
    assert mgr.is_remote("a") is False


def test_client_for_only_returns_assigned_node(monkeypatch):
    mgr = _setup(monkeypatch, {"n1": [], "n2": ["a"]}, {"a": {"camera_id": "a"}})
    mgr.start([{"camera_id": "a"}])
    assert mgr.client_for("a").base_url == "http://n2"
    assert mgr.client_for("missing") is None
