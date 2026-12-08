"""统一日志初始化。

用法（在 main_multi.py 最顶部、任何业务导入之前调用一次）：
    from log_setup import setup_logging
    setup_logging()

设计：
  * 控制台 + 按天轮转文件（logs/backend.log，保留 14 天，UTF-8）双输出；
  * 项目自身模块（不带点的短名 logger + backend.* / worker.*）默认 INFO，
    第三方库默认 WARNING，避免噪音也保住排查信息；
  * 格式含线程名与行号，方便定位检测线程与具体代码位置；
  * 级别、目录、保留天数均可用环境变量覆盖：
      LOG_LEVEL          项目模块级别（默认 INFO）
      LIB_LOG_LEVEL      第三方库级别（默认 WARNING）
      LOG_DIR            日志目录（默认 ./logs）
      LOG_RETENTION_DAYS 文件保留天数（默认 14）
"""

import logging
import logging.handlers
import os
import sys
from pathlib import Path

_CONFIGURED = False

_FORMAT = (
    "%(asctime)s.%(msecs)03d | %(levelname)-7s | %(threadName)-14s | "
    "%(name)s:%(lineno)d | %(message)s"
)
_DATEFMT = "%Y-%m-%d %H:%M:%S"


def _is_project_logger(name: str) -> bool:
    return "." not in name or name.startswith(("backend.", "worker."))


def setup_logging() -> None:
    """初始化根 logger。重复调用安全（只生效一次）。"""
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    project_level = getattr(
        logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO
    )
    lib_level = getattr(
        logging, os.getenv("LIB_LOG_LEVEL", "WARNING").upper(), logging.WARNING
    )
    log_dir = Path(os.getenv("LOG_DIR", "logs"))
    retention_days = int(os.getenv("LOG_RETENTION_DAYS", "14"))

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)  # 交给 handler/filter 分级
    for h in list(root.handlers):
        root.removeHandler(h)

    formatter = logging.Formatter(_FORMAT, datefmt=_DATEFMT)

    # 控制台：项目模块按 LOG_LEVEL，第三方按 LIB_LOG_LEVEL
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG)
    console.setFormatter(formatter)
    console.addFilter(_LevelFilter(project_level, lib_level))
    root.addHandler(console)

    # 文件：按天轮转，保留 N 天；项目模块同样分级
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.TimedRotatingFileHandler(
            log_dir / "backend.log",
            when="midnight",
            backupCount=retention_days,
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(_LevelFilter(project_level, lib_level))
        root.addHandler(file_handler)
    except OSError as e:
        # 文件不可用时保底：至少控制台能看
        logging.getLogger(__name__).warning("log file disabled: %s", e)

    # 关键第三方库显式压制（即使 LIB_LOG_LEVEL 放开也不刷屏）
    for noisy in ("PIL", "matplotlib", "urllib3", "httpx", "hpack"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


class _LevelFilter(logging.Filter):
    """单 handler 内按"是否项目 logger"应用不同级别。"""

    def __init__(self, project_level: int, lib_level: int):
        super().__init__()
        self.project_level = project_level
        self.lib_level = lib_level

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        if _is_project_logger(record.name):
            return record.levelno >= self.project_level
        return record.levelno >= self.lib_level
