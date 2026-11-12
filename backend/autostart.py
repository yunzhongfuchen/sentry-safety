# -*- coding: utf-8 -*-
"""Windows 开机自启管理（计划任务方式）

- 优先注册"系统启动时"任务（ONSTART，无需登录，需管理员权限）
- 权限不足时降级为"用户登录时"任务（ONLOGON，普通用户可注册）
- 启动器脚本 autostart_run.bat 在开启时生成，内嵌当前后端进程的 python 路径，
  避免 SYSTEM 账户环境下 %USERPROFILE% 指向错误导致找不到解释器
"""

import re
import subprocess
import sys
from pathlib import Path
from typing import Tuple

TASK_NAME = "SentrySafetyDetection"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LAUNCHER_PATH = PROJECT_ROOT / "autostart_run.bat"
REGISTER_BAT_PATH = PROJECT_ROOT / "autostart_register.bat"
REGISTER_LOG_PATH = PROJECT_ROOT / "autostart_register.log"
# SYSTEM 任务注册成功时留下的标记：普通用户无权查询 SYSTEM 任务，状态判定以此为据
STATE_PATH = PROJECT_ROOT / "autostart_task.state"
_STATE_SYSTEM_ONSTART = "SYSTEM ONSTART"


def supported() -> bool:
    return sys.platform == "win32"


def _is_admin() -> bool:
    """当前进程是否具有管理员权限"""
    if not supported():
        return False
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _run(args: list) -> Tuple[int, str]:
    """执行 schtasks，返回 (退出码, 输出)。中文系统输出为 GBK。"""
    proc = subprocess.run(args, capture_output=True, timeout=15)
    out = (proc.stdout or b"").decode("gbk", errors="replace")
    err = (proc.stderr or b"").decode("gbk", errors="replace")
    return proc.returncode, (out + err).strip()


def _fast_startup_note() -> str:
    """快速启动开启时给出提醒：关机再开机不会触发 ONSTART 任务（重启不受影响）"""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"SYSTEM\CurrentControlSet\Control\Session Manager\Power") as k:
            val, _ = winreg.QueryValueEx(k, "HiberbootEnabled")
        if int(val) == 1:
            return ("；注意：本机已开启『快速启动』，关机再开机不会触发自启（重启可以），"
                    "如需断电后自动恢复，请在电源设置中关闭快速启动")
    except Exception:
        pass
    return ""


def _is_access_denied(out: str) -> bool:
    return "拒绝访问" in out or "access is denied" in out.lower()


def is_enabled() -> bool:
    if not supported():
        return False
    code, out = _run(["schtasks", "/Query", "/TN", TASK_NAME])
    if code == 0:
        return True
    # 普通用户查询 SYSTEM/管理员创建的任务会被"拒绝访问"；拒绝本身即证明任务存在
    # （任务不存在时报的是"系统找不到指定的文件"）
    return _is_access_denied(out)


def _write_state_marker() -> None:
    try:
        STATE_PATH.write_text(_STATE_SYSTEM_ONSTART + "\n", encoding="utf-8")
    except OSError:
        pass


def _clear_state_marker() -> None:
    try:
        STATE_PATH.unlink(missing_ok=True)
    except OSError:
        pass


def _is_system_task_registered() -> bool:
    """任务已注册且以 SYSTEM 身份运行（只有这种配置才真正免登录自启）。

    能查 XML 时直接解析 <UserId>；普通用户查询被拒时依据注册成功时留下的标记判断。
    """
    code, out = _run(["schtasks", "/Query", "/TN", TASK_NAME, "/XML"])
    if code == 0:
        m = re.search(r"<UserId>([^<]+)</UserId>", out)
        return bool(m) and m.group(1).strip().upper() in ("SYSTEM", "NT AUTHORITY\\SYSTEM", "S-1-5-18")
    if _is_access_denied(out):
        try:
            return STATE_PATH.read_text(encoding="utf-8").strip() == _STATE_SYSTEM_ONSTART
        except OSError:
            return False
    return False


def _write_launcher() -> None:
    content = (
        "@echo off\r\n"
        f'cd /d "{PROJECT_ROOT}"\r\n'
        "if not exist logs mkdir logs\r\n"
        f'"{sys.executable}" backend\\main_multi.py >> logs\\main_multi.log 2>&1\r\n'
    )
    LAUNCHER_PATH.write_text(content, encoding="gbk")


def _create_onstart_task() -> Tuple[int, str]:
    """直接注册"系统启动时"任务（当前进程有管理员权限时才能成功）

    必须指定 /RU SYSTEM：缺省时任务以注册用户的 InteractiveToken 运行
    （"仅在该用户登录时运行"），无人值守开机时会被直接跳过。
    """
    return _run([
        "schtasks", "/Create", "/TN", TASK_NAME,
        "/TR", f'"{LAUNCHER_PATH}"',
        "/SC", "ONSTART", "/RU", "SYSTEM", "/RL", "HIGHEST", "/F",
    ])


def _elevate_and_create() -> Tuple[bool, str]:
    """触发 UAC 授权弹窗，以管理员权限注册 ONSTART 任务。返回 (是否成功, 失败详情)。

    把注册命令写入临时 bat，用 PowerShell Start-Process -Verb RunAs 拉起：
    用户在 UAC 弹窗点"是"则 bat 以管理员身份执行；点"否"/取消则不执行。
    结果判定不依赖事后的 schtasks /Query —— 普通用户无权查询 SYSTEM 任务会得到
    "拒绝访问"而误判失败。改为 bat 内用 %errorlevel% 把成败标记写进日志文件。
    """
    register_cmd = (
        "@echo off\r\n"
        f'schtasks /Create /TN {TASK_NAME} /TR "\\"{LAUNCHER_PATH}\\"" '
        f'/SC ONSTART /RU SYSTEM /RL HIGHEST /F > "{REGISTER_LOG_PATH}" 2>&1\r\n'
        f'if %errorlevel%==0 (echo SENTRY_RESULT=OK>>"{REGISTER_LOG_PATH}") '
        f'else (echo SENTRY_RESULT=FAIL>>"{REGISTER_LOG_PATH}")\r\n'
    )
    try:
        REGISTER_BAT_PATH.write_text(register_cmd, encoding="gbk")
    except OSError:
        return False, "生成提权注册脚本失败"
    try:
        REGISTER_LOG_PATH.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f'Start-Process -FilePath "{REGISTER_BAT_PATH}" -Verb RunAs -Wait'],
            capture_output=True, timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, "UAC 授权弹窗 120 秒未处理（弹窗可能出现在其他已断开的远程桌面会话中）"
    except Exception:
        return False, "UAC 提权弹窗未获批准"
    finally:
        try:
            REGISTER_BAT_PATH.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        log_text = REGISTER_LOG_PATH.read_text(encoding="gbk", errors="replace").strip()
    except OSError:
        log_text = ""
    if "SENTRY_RESULT=OK" in log_text:
        _write_state_marker()
        try:
            REGISTER_LOG_PATH.unlink(missing_ok=True)
        except OSError:
            pass
        return True, ""
    detail = log_text.replace("SENTRY_RESULT=FAIL", "").strip()
    return False, detail or "UAC 提权弹窗未获批准"


def enable() -> Tuple[bool, str]:
    if not supported():
        return False, "当前系统不支持开机自启（仅支持 Windows）"
    try:
        _write_launcher()
    except OSError as e:
        return False, f"生成启动脚本失败：{e}"

    # 0. SYSTEM 免登录任务已存在（如已在服务器上手动注册）：幂等成功，不再弹 UAC
    if _is_system_task_registered():
        return True, "已开启开机自启（系统启动时运行，无需登录）" + _fast_startup_note()

    # 1. 当前进程有管理员权限：直接注册，无弹窗
    if _is_admin():
        code, out = _create_onstart_task()
        if code == 0:
            _write_state_marker()
            return True, "已开启开机自启（系统启动时运行，无需登录）" + _fast_startup_note()
        return False, f"注册计划任务失败：{out}"

    # 2. 无管理员权限：弹 UAC 授权框，用户同意后以管理员身份注册
    ok, detail = _elevate_and_create()
    if ok:
        return True, "已开启开机自启（系统启动时运行，无需登录）" + _fast_startup_note()

    # 3. 用户取消授权或提权失败：降级为当前用户登录时启动（无需管理员）
    reason = detail or "管理员授权已取消"
    code, out = _run([
        "schtasks", "/Create", "/TN", TASK_NAME,
        "/TR", f'"{LAUNCHER_PATH}"',
        "/SC", "ONLOGON", "/F",
    ])
    if code == 0:
        return True, (f"已开启自启（当前用户登录时运行；免登录注册未完成：{reason}，"
                      "如需免登录自启请重试并在弹窗中点击『是』）")
    return False, f"注册计划任务失败：{out}（免登录注册：{reason}）"


def disable() -> Tuple[bool, str]:
    if not supported():
        return False, "当前系统不支持开机自启（仅支持 Windows）"
    code, out = _run(["schtasks", "/Delete", "/TN", TASK_NAME, "/F"])
    if code != 0 and not _is_admin():
        # 系统级任务删除需要管理员权限，走 UAC 弹窗
        register_cmd = f'@echo off\r\nschtasks /Delete /TN {TASK_NAME} /F\r\n'
        try:
            REGISTER_BAT_PATH.write_text(register_cmd, encoding="gbk")
            subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 f'Start-Process -FilePath "{REGISTER_BAT_PATH}" -Verb RunAs -Wait'],
                capture_output=True, timeout=120,
            )
        except Exception:
            pass
        finally:
            try:
                REGISTER_BAT_PATH.unlink(missing_ok=True)
            except OSError:
                pass
        if is_enabled():
            return False, "删除计划任务失败：需要管理员权限，请在弹窗中点击『是』"
        code = 0
    if code == 0:
        try:
            LAUNCHER_PATH.unlink(missing_ok=True)
        except OSError:
            pass
        _clear_state_marker()
        return True, "已关闭开机自启"
    return False, f"删除计划任务失败：{out}"
