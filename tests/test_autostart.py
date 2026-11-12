"""开机自启（Windows 计划任务）模块与接口测试"""

from unittest.mock import patch, MagicMock

import backend.autostart as autostart


def _ok_run(args, **_):
    return MagicMock(returncode=0, stdout="成功".encode("gbk"), stderr=b"")


def _fail_run(args, **_):
    return MagicMock(returncode=1, stdout="错误: 拒绝访问。".encode("gbk"), stderr=b"")


def _missing_run(args, **_):
    return MagicMock(returncode=1, stdout="错误: 系统找不到指定的文件。".encode("gbk"), stderr=b"")


class TestAutostartModule:
    def test_unsupported_on_non_windows(self):
        with patch.object(autostart.sys, "platform", "linux"):
            assert autostart.supported() is False
            assert autostart.is_enabled() is False
            ok, msg = autostart.enable()
            assert ok is False and "不支持" in msg
            ok, msg = autostart.disable()
            assert ok is False and "不支持" in msg

    def test_is_enabled_true_when_task_exists(self):
        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart.subprocess, "run", side_effect=_ok_run):
            assert autostart.is_enabled() is True

    def test_is_enabled_false_when_task_missing(self):
        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart.subprocess, "run", side_effect=_missing_run):
            assert autostart.is_enabled() is False

    def test_is_enabled_true_when_query_access_denied(self):
        """普通用户查询 SYSTEM 任务被"拒绝访问"，拒绝本身即证明任务存在"""
        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart.subprocess, "run", side_effect=_fail_run):
            assert autostart.is_enabled() is True

    def test_is_system_task_registered_falls_back_to_marker(self, tmp_path):
        """查询被拒时，以注册成功时留下的标记判定 SYSTEM 任务"""
        marker = tmp_path / "autostart_task.state"
        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "STATE_PATH", marker), \
             patch.object(autostart.subprocess, "run", side_effect=_fail_run):
            assert autostart._is_system_task_registered() is False
            marker.write_text(autostart._STATE_SYSTEM_ONSTART + "\n", encoding="utf-8")
            assert autostart._is_system_task_registered() is True

    def test_is_system_task_registered_parses_xml_principal(self):
        """能查 XML 时直接解析 UserId"""
        xml = "<Task><Principals><Principal><UserId>SYSTEM</UserId></Principal></Principals></Task>"

        def xml_run(args, **_):
            return MagicMock(returncode=0, stdout=xml.encode("gbk"), stderr=b"")

        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart.subprocess, "run", side_effect=xml_run):
            assert autostart._is_system_task_registered() is True

    def test_enable_registers_onstart_task(self, tmp_path):
        calls = []
        launcher = tmp_path / "autostart_run.bat"

        def tracking_run(args, **_):
            calls.append(args)
            return MagicMock(returncode=0, stdout=b"OK", stderr=b"")

        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "_is_admin", return_value=True), \
             patch.object(autostart, "LAUNCHER_PATH", launcher), \
             patch.object(autostart, "STATE_PATH", tmp_path / "autostart_task.state"), \
             patch.object(autostart.subprocess, "run", side_effect=tracking_run):
            ok, msg = autostart.enable()

        assert ok is True and "无需登录" in msg
        create_calls = [c for c in calls if "/Create" in c]
        assert len(create_calls) == 1
        assert "ONSTART" in create_calls[0]
        # 回归断言：必须以 SYSTEM 身份注册，否则无人值守开机时任务不会运行
        assert "/RU" in create_calls[0] and "SYSTEM" in create_calls[0]
        # SYSTEM 注册成功留下状态标记
        assert (tmp_path / "autostart_task.state").exists()
        # 启动器内嵌当前 python 路径与项目目录
        content = launcher.read_text(encoding="gbk")
        assert autostart.sys.executable in content
        assert "backend\\main_multi.py" in content

    def test_enable_skips_uac_when_system_task_already_registered(self, tmp_path):
        """SYSTEM 免登录任务已存在（如手动注册过）：幂等成功，不再弹 UAC"""
        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "LAUNCHER_PATH", tmp_path / "autostart_run.bat"), \
             patch.object(autostart, "_is_system_task_registered", return_value=True), \
             patch.object(autostart, "_elevate_and_create") as mock_elevate, \
             patch.object(autostart, "_is_admin") as mock_admin:
            ok, msg = autostart.enable()
        assert ok is True and "无需登录" in msg
        mock_elevate.assert_not_called()
        mock_admin.assert_not_called()

    def test_enable_elevates_via_uac_when_not_admin(self, tmp_path):
        """非管理员：走 UAC 弹窗提权注册，用户点"是"后任务以 SYSTEM 注册即成功"""
        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "_is_admin", return_value=False), \
             patch.object(autostart, "_is_system_task_registered", return_value=False), \
             patch.object(autostart, "LAUNCHER_PATH", tmp_path / "autostart_run.bat"), \
             patch.object(autostart, "_elevate_and_create", return_value=(True, "")) as mock_elevate:
            ok, msg = autostart.enable()
        assert ok is True and "无需登录" in msg
        mock_elevate.assert_called_once()

    def test_enable_falls_back_to_onlogon_when_uac_cancelled(self, tmp_path):
        """UAC 弹窗被取消后降级为登录时启动"""
        calls = []

        def run_side_effect(args, **_):
            calls.append(args)
            return MagicMock(returncode=0, stdout=b"OK", stderr=b"")

        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "_is_admin", return_value=False), \
             patch.object(autostart, "_is_system_task_registered", return_value=False), \
             patch.object(autostart, "LAUNCHER_PATH", tmp_path / "autostart_run.bat"), \
             patch.object(autostart, "_elevate_and_create", return_value=(False, "UAC 提权弹窗未获批准")), \
             patch.object(autostart.subprocess, "run", side_effect=run_side_effect):
            ok, msg = autostart.enable()

        assert ok is True and "登录时运行" in msg
        assert len(calls) == 1
        assert "ONLOGON" in calls[0]

    def test_enable_reports_failure_when_all_paths_fail(self, tmp_path):
        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "_is_admin", return_value=False), \
             patch.object(autostart, "_is_system_task_registered", return_value=False), \
             patch.object(autostart, "LAUNCHER_PATH", tmp_path / "autostart_run.bat"), \
             patch.object(autostart, "_elevate_and_create", return_value=(False, "提权注册被拒绝")), \
             patch.object(autostart.subprocess, "run", side_effect=_fail_run):
            ok, msg = autostart.enable()
        assert ok is False and "失败" in msg
        # 失败消息应带上提权路径的真实原因，而不是只有降级分支的输出
        assert "提权注册被拒绝" in msg

    def test_elevate_and_create_uses_powershell_runas(self, tmp_path):
        """UAC 提权通过 PowerShell Start-Process -Verb RunAs 拉起注册脚本，
        成败以 bat 写入日志的 SENTRY_RESULT 标记为准（不依赖非提权查询）"""
        register_bat = tmp_path / "autostart_register.bat"
        register_log = tmp_path / "autostart_register.log"
        state_marker = tmp_path / "autostart_task.state"
        ps_calls = []

        def run_side_effect(args, **_):
            if args[0] == "powershell":
                # 此刻注册 bat 尚未自清理，校验其内容必须带 /RU SYSTEM
                bat_text = register_bat.read_text(encoding="gbk")
                assert "/RU SYSTEM" in bat_text
                # 模拟提权执行成功：bat 写入 schtasks 输出与结果标记
                register_log.write_text(
                    "成功: 成功创建计划任务\r\nSENTRY_RESULT=OK\r\n", encoding="gbk")
                ps_calls.append(args)
                return MagicMock(returncode=0, stdout=b"", stderr=b"")
            return MagicMock(returncode=0, stdout=b"OK", stderr=b"")

        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "LAUNCHER_PATH", tmp_path / "autostart_run.bat"), \
             patch.object(autostart, "REGISTER_BAT_PATH", register_bat), \
             patch.object(autostart, "REGISTER_LOG_PATH", register_log), \
             patch.object(autostart, "STATE_PATH", state_marker), \
             patch.object(autostart.subprocess, "run", side_effect=run_side_effect):
            ok, detail = autostart._elevate_and_create()

        assert ok is True and detail == ""
        assert state_marker.exists()
        assert len(ps_calls) == 1
        ps_cmd = ps_calls[0][-1]
        assert "-Verb RunAs" in ps_cmd and "-Wait" in ps_cmd
        # 注册脚本已自清理
        assert not register_bat.exists()

    def test_elevate_and_create_returns_false_when_uac_cancelled(self, tmp_path):
        """用户取消 UAC：注册脚本未执行，无结果日志 → False 并附带原因"""

        def run_side_effect(args, **_):
            if args[0] == "powershell":
                return MagicMock(returncode=1, stdout=b"", stderr="操作已被用户取消".encode("gbk"))
            return MagicMock(returncode=1, stdout=b"", stderr=b"")

        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "LAUNCHER_PATH", tmp_path / "autostart_run.bat"), \
             patch.object(autostart, "REGISTER_BAT_PATH", tmp_path / "autostart_register.bat"), \
             patch.object(autostart, "REGISTER_LOG_PATH", tmp_path / "autostart_register.log"), \
             patch.object(autostart, "STATE_PATH", tmp_path / "autostart_task.state"), \
             patch.object(autostart.subprocess, "run", side_effect=run_side_effect):
            ok, detail = autostart._elevate_and_create()

        assert ok is False and detail

    def test_disable_deletes_task_and_launcher(self, tmp_path):
        launcher = tmp_path / "autostart_run.bat"
        launcher.write_text("x", encoding="gbk")
        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "LAUNCHER_PATH", launcher), \
             patch.object(autostart, "STATE_PATH", tmp_path / "autostart_task.state"), \
             patch.object(autostart.subprocess, "run", side_effect=_ok_run):
            ok, msg = autostart.disable()
        assert ok is True
        assert not launcher.exists()

    def test_disable_elevates_when_direct_delete_denied(self, tmp_path):
        """直接删除被拒且非管理员 → 走 UAC 提权删除，成功后任务不存在"""
        ps_called = []

        def run_side_effect(args, **_):
            if args[0] == "powershell":
                ps_called.append(args)
                return MagicMock(returncode=0, stdout=b"", stderr=b"")
            if "/Delete" in args:
                return _fail_run(args)
            # 提权删除后 Query 查不到任务
            return _missing_run(args)

        with patch.object(autostart.sys, "platform", "win32"), \
             patch.object(autostart, "_is_admin", return_value=False), \
             patch.object(autostart, "LAUNCHER_PATH", tmp_path / "autostart_run.bat"), \
             patch.object(autostart, "REGISTER_BAT_PATH", tmp_path / "autostart_register.bat"), \
             patch.object(autostart, "STATE_PATH", tmp_path / "autostart_task.state"), \
             patch.object(autostart.subprocess, "run", side_effect=run_side_effect):
            ok, msg = autostart.disable()
        assert ok is True
        assert ps_called, "应当触发了 UAC 提权删除"


class TestAutostartEndpoints:
    def test_get_status(self):
        from fastapi.testclient import TestClient
        from backend.main_multi import app

        with patch("backend.autostart.supported", return_value=True), \
             patch("backend.autostart.is_enabled", return_value=False):
            client = TestClient(app)
            resp = client.get("/autostart")
        assert resp.status_code == 200
        assert resp.json() == {"supported": True, "enabled": False}

    def test_post_enable_success(self):
        from fastapi.testclient import TestClient
        from backend.main_multi import app

        with patch("backend.autostart.supported", return_value=True), \
             patch("backend.autostart.enable", return_value=(True, "已开启开机自启")) as mock_enable, \
             patch("backend.autostart.is_enabled", return_value=True):
            client = TestClient(app)
            resp = client.post("/autostart", json={"enabled": True})
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True and data["enabled"] is True
        mock_enable.assert_called_once()

    def test_post_disable_success(self):
        from fastapi.testclient import TestClient
        from backend.main_multi import app

        with patch("backend.autostart.supported", return_value=True), \
             patch("backend.autostart.disable", return_value=(True, "已关闭开机自启")) as mock_disable, \
             patch("backend.autostart.is_enabled", return_value=False):
            client = TestClient(app)
            resp = client.post("/autostart", json={"enabled": False})
        assert resp.status_code == 200
        mock_disable.assert_called_once()

    def test_post_unsupported_returns_400(self):
        from fastapi.testclient import TestClient
        from backend.main_multi import app

        with patch("backend.autostart.supported", return_value=False):
            client = TestClient(app)
            resp = client.post("/autostart", json={"enabled": True})
        assert resp.status_code == 400
        assert resp.json()["ok"] is False

    def test_post_enable_failure_returns_400_with_message(self):
        from fastapi.testclient import TestClient
        from backend.main_multi import app

        with patch("backend.autostart.supported", return_value=True), \
             patch("backend.autostart.enable", return_value=(False, "注册计划任务失败：拒绝访问")):
            client = TestClient(app)
            resp = client.post("/autostart", json={"enabled": True})
        assert resp.status_code == 400
        assert "拒绝访问" in resp.json()["error"]
