import backend.remote.remote_manager as rm


class _FakeClient:
    instances = []
    push_ok = True
    remove_ok = True

    def __init__(self, base_url, token, timeout_ms=3000, session=None):
        self.base_url = base_url
        self.pushed = []
        self.removed = []
        self.__class__.instances.append(self)

    def push_task(self, spec):
        self.pushed.append(spec)
        return self.__class__.push_ok

    def remove_task(self, camera_id):
        self.removed.append(camera_id)
        return self.__class__.remove_ok


def _cam(cid, enabled=True, types=("fire",)):
    return {
        "camera_id": cid,
        "enabled": enabled,
        "detection_types": {dt: {"enabled": True} for dt in types},
    }


def _spec(cid, types=("fire",), preview=()):
    spec = {"camera_id": cid, "types": {dt: {} for dt in types}}
    if preview:
        spec["preview_types"] = {dt: {} for dt in preview}
    return spec


def _setup(monkeypatch, assigned, specs_map, push_ok=True):
    _FakeClient.instances = []
    _FakeClient.push_ok = push_ok
    _FakeClient.remove_ok = True
    monkeypatch.setattr(rm, "assign_cameras", lambda cams, nodes: assigned)
    monkeypatch.setattr(rm, "build_task_spec", lambda cfg, chip="bm1684x", **kw: specs_map.get(cfg["camera_id"]))
    monkeypatch.setattr(rm, "WorkerClient", _FakeClient)
    return rm.RemoteManager({
        "enabled": True,
        "shared_token": "t",
        "nodes": [{"id": "n1", "base_url": "http://n1"}, {"id": "n2", "base_url": "http://n2"}],
    })


def test_unconvertible_camera_stays_local(monkeypatch):
    cams = [_cam("a"), _cam("b")]
    mgr = _setup(monkeypatch, {"n1": ["a", "b"], "n2": []}, {"a": _spec("a")})
    mgr.start(cams)
    assert mgr.is_remote("a") is True
    assert mgr.client_for("a").base_url == "http://n1"
    assert mgr.is_remote("b") is False
    assert mgr.client_for("b") is None
    assert [s["camera_id"] for s in _FakeClient.instances[0].pushed] == ["a"]


def test_all_unconvertible_leaves_remote_off(monkeypatch):
    mgr = _setup(monkeypatch, {"n1": ["a"]}, {})
    mgr.start([_cam("a")])
    assert mgr.is_remote("a") is False
    assert mgr.client_for("a") is None


def test_push_failure_stays_local(monkeypatch):
    mgr = _setup(monkeypatch, {"n1": ["a"]}, {"a": _spec("a")}, push_ok=False)
    mgr.start([_cam("a")])
    assert mgr.is_remote("a") is False


def test_disabled_manager_starts_nothing(monkeypatch):
    mgr = rm.RemoteManager({"enabled": False, "nodes": [{"id": "n1", "base_url": "http://n1"}]})
    mgr.start([_cam("a")])
    assert mgr.is_remote("a") is False


def test_client_for_only_returns_assigned_node(monkeypatch):
    mgr = _setup(monkeypatch, {"n1": [], "n2": ["a"]}, {"a": _spec("a")})
    mgr.start([_cam("a")])
    assert mgr.client_for("a").base_url == "http://n2"
    assert mgr.client_for("missing") is None


def test_disabled_camera_not_remote_and_not_pushed(monkeypatch):
    mgr = _setup(monkeypatch, {"n1": ["a"]}, {"a": _spec("a")})
    mgr.start([_cam("a", enabled=False)])
    assert mgr.is_remote("a") is False
    assert mgr.client_for("a") is None
    assert _FakeClient.instances[0].pushed == []


def test_mixed_camera_stays_fully_local(monkeypatch):
    # fire 已转换、sleep 无 bmodel → 整机保留本地（相机级原子性）
    mgr = _setup(monkeypatch, {"n1": ["a"]}, {"a": _spec("a", types=("fire",))})
    mgr.start([_cam("a", types=("fire", "sleep"))])
    assert mgr.is_remote("a") is False
    assert mgr.client_for("a") is None
    assert _FakeClient.instances[0].pushed == []

# ----------------------------------------------------------- 运行时配置热更新
def test_runtime_add_type_repushes_new_spec(monkeypatch):
    # 相机原本只有 fire 上远端；运行时新增「明火2」，TaskSpec 需重下发（同一节点）
    specs = {"a": _spec("a", types=("fire",))}
    mgr = _setup(monkeypatch, {"n1": ["a"]}, specs)
    mgr.start([_cam("a", types=("fire",))])
    client = mgr.client_for("a")
    assert mgr.types_for("a") == {"fire"}

    specs["a"] = _spec("a", types=("fire", "\u660e\u706b2"))
    mgr.on_camera_config_changed(_cam("a", types=("fire", "\u660e\u706b2")))

    assert mgr.is_remote("a") is True
    assert mgr.client_for("a") is client  # 不换节点
    assert mgr.types_for("a") == {"fire", "\u660e\u706b2"}
    assert len(client.pushed) == 2
    assert set(client.pushed[-1]["types"]) == {"fire", "\u660e\u706b2"}
    assert client.removed == []


def test_runtime_enable_on_local_camera_pushes_to_least_loaded(monkeypatch):
    # a、b 已在 n1；c 起初不可转换留本地，配置可转换后应挑负载最轻的 n2
    specs = {"a": _spec("a"), "b": _spec("b")}
    mgr = _setup(monkeypatch, {"n1": ["a", "b"], "n2": []}, specs)
    mgr.start([_cam("a"), _cam("b"), _cam("c")])
    assert mgr.is_remote("c") is False

    specs["c"] = _spec("c")
    mgr.on_camera_config_changed(_cam("c"))

    assert mgr.is_remote("c") is True
    assert mgr.client_for("c").base_url == "http://n2"
    assert mgr.types_for("c") == {"fire"}


def test_runtime_disable_all_types_removes_task(monkeypatch):
    specs = {"a": _spec("a")}
    mgr = _setup(monkeypatch, {"n1": ["a"]}, specs)
    mgr.start([_cam("a")])
    client = mgr.client_for("a")

    specs.clear()  # 无 enabled 类型时 build_task_spec 返回 None
    mgr.on_camera_config_changed(_cam("a", types=()))

    assert mgr.is_remote("a") is False
    assert mgr.client_for("a") is None
    assert mgr.types_for("a") == set()
    assert client.removed == ["a"]
    assert len(client.pushed) == 1


def test_runtime_missing_bmodel_reverts_to_local(monkeypatch):
    specs = {"a": _spec("a", types=("fire", "sleep"))}
    mgr = _setup(monkeypatch, {"n1": ["a"]}, specs)
    mgr.start([_cam("a", types=("fire", "sleep"))])
    client = mgr.client_for("a")

    # 新增类型缺 bmodel 时只下发得出一半 → 整机回退本地
    specs["a"] = _spec("a", types=("fire",))
    mgr.on_camera_config_changed(_cam("a", types=("fire", "sleep")))

    assert mgr.is_remote("a") is False
    assert client.removed == ["a"]
    assert len(client.pushed) == 1


def test_runtime_disabled_camera_removes_task(monkeypatch):
    mgr = _setup(monkeypatch, {"n1": ["a"]}, {"a": _spec("a")})
    mgr.start([_cam("a")])
    client = mgr.client_for("a")

    mgr.on_camera_config_changed(_cam("a", enabled=False))

    assert mgr.is_remote("a") is False
    assert client.removed == ["a"]


def test_runtime_push_failure_reverts_to_local(monkeypatch):
    specs = {"a": _spec("a")}
    mgr = _setup(monkeypatch, {"n1": ["a"]}, specs)
    mgr.start([_cam("a")])
    client = mgr.client_for("a")

    specs["a"] = _spec("a", types=("fire", "sleep"))
    _FakeClient.push_ok = False
    mgr.on_camera_config_changed(_cam("a", types=("fire", "sleep")))

    assert mgr.is_remote("a") is False
    assert mgr.client_for("a") is None
    assert client.removed == ["a"]


def test_runtime_noop_when_disabled_or_missing_camera_id(monkeypatch):
    disabled = rm.RemoteManager({"enabled": False, "nodes": [{"id": "n1", "base_url": "http://n1"}]})
    disabled.on_camera_config_changed(_cam("a"))  # 不抛异常即可

    mgr = _setup(monkeypatch, {"n1": ["a"]}, {"a": _spec("a")})
    mgr.start([_cam("a")])
    mgr.on_camera_config_changed({})
    assert mgr.is_remote("a") is True

# ------------------------------------------------- 预览类型（preview_types，B 方案）
def test_preview_types_are_dispatchable_but_not_alarm_types(monkeypatch):
    # sleep 未启用但已转换 → 进 preview_types：worker 能跑、监控页能画框，但不属于告警 types
    specs = {"a": _spec("a", types=("fire",), preview=("sleep",))}
    mgr = _setup(monkeypatch, {"n1": ["a"]}, specs)
    mgr.start([_cam("a", types=("fire",))])

    client = mgr.client_for("a")
    assert mgr.is_remote("a") is True
    assert set(client.pushed[-1]["types"]) == {"fire"}
    assert set(client.pushed[-1]["preview_types"]) == {"sleep"}
    # 显示路径据此放宽到「可推理集合」
    assert mgr.types_for("a") == {"fire", "sleep"}


def test_preview_does_not_mask_enabled_type_atomicity(monkeypatch):
    # enabled 的 sleep 缺 bmodel：即使 preview 里有同名可转换类型也不得放行（整机回退）
    specs = {"a": _spec("a", types=("fire",), preview=("sleep",))}
    mgr = _setup(monkeypatch, {"n1": ["a"]}, specs)
    mgr.start([_cam("a", types=("fire",))])
    client = mgr.client_for("a")

    mgr.on_camera_config_changed(_cam("a", types=("fire", "sleep")))

    assert mgr.is_remote("a") is False
    assert client.removed == ["a"]


def test_runtime_preview_types_refresh_display_set(monkeypatch):
    specs = {"a": _spec("a", types=("fire",))}
    mgr = _setup(monkeypatch, {"n1": ["a"]}, specs)
    mgr.start([_cam("a", types=("fire",))])
    assert mgr.types_for("a") == {"fire"}

    specs["a"] = _spec("a", types=("fire",), preview=("sleep",))
    mgr.on_camera_config_changed(_cam("a", types=("fire",)))
    assert mgr.types_for("a") == {"fire", "sleep"}
    assert mgr.is_remote("a") is True
