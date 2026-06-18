import os
from dataclasses import dataclass
from enum import Enum

from dotenv import load_dotenv


class LLMMode(Enum):
    OPENAI = 1
    DASHSCOPE = 2
    DEEPSEEK = 3


class SearchMode(Enum):
    NOOP = 0
    TAVILY = 1
    GOOGLE = 2


@dataclass(frozen=True)
class Env:
    verbose: bool
    log_level: str

    rest_host: str
    rest_port: int
    dsn: str

    llm_mode: LLMMode
    llm_api_key: str
    llm_model_id: str
    llm_base_url: str

    embd_api_key: str
    embd_model_id: str
    embd_distance_threshold: float

    search_mode: SearchMode
    tavily_api_key: str


# 在模块加载时，只执行一次 load_dotenv，天然线程安全
load_dotenv()


def _init_env():
    return Env(
        verbose=os.getenv("VERBOSE", "true").upper() == "TRUE",
        log_level=os.getenv("LOG_LEVEL", "info").upper(),
        rest_host=os.getenv("REST_HOST", "localhost"),
        rest_port=int(os.getenv("REST_PORT", "8000")),
        dsn=os.getenv("DSN", "postgres://postgres@localhost:5432/worth-it?sslmode=disable"),
        llm_mode=LLMMode[os.getenv("LLM_MODE", "openai").upper()],
        llm_api_key=os.getenv("LLM_API_KEY", ""),
        llm_model_id=os.getenv("LLM_MODEL_ID", ""),
        llm_base_url=os.getenv("LLM_BASE_URL", ""),
        embd_api_key=os.getenv("EMBD_API_KEY", ""),
        embd_model_id=os.getenv("EMBD_MODEL_ID", ""),
        embd_distance_threshold=float(os.getenv("EMBD_DISTANCE_THRESHOLD", "0.4")),
        search_mode=SearchMode[os.getenv("SEARCH_MODE", "noop").upper()],
        tavily_api_key=os.getenv("TAVILY_API_KEY", ""),
    )


_env = _init_env()


def get() -> Env:
    return _env
