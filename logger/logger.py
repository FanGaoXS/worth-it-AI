import logging
import sys

from environment.environment import Env

DEFAULT_FORMAT = "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d) - %(message)s"


class WorthItLogger(logging.Logger):
    def agent_thought(self, agent_name: str, thought: str, *args, **kwargs):
        if self.isEnabledFor(logging.INFO):
            msg = f"🧠 [{agent_name}] 正在思考: {thought}"
            self._log(logging.INFO, msg, args, **kwargs)


logging.setLoggerClass(WorthItLogger)

Logger = WorthItLogger

_root_logger = logging.getLogger()


def _configure_handlers(logger: logging.Logger):
    if logger.handlers:
        return
    formatter = logging.Formatter(fmt=DEFAULT_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")

    # 控制台
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 第三方依赖降噪
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("asyncpg").setLevel(logging.WARNING)


_configure_handlers(_root_logger)


def new(env: Env) -> WorthItLogger:
    level = logging.DEBUG if env.verbose else logging.INFO
    _root_logger.setLevel(level)
    # 强制进行类型转换提示，让 IDE（如 PyCharm/Trae）能完美识别
    return _root_logger  # type: ignore
