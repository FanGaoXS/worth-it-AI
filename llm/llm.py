from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from environment.environment import Env, LLMMode


def new(env: Env) -> BaseChatModel:
    if env.llm_mode is not LLMMode.OPENAI:
        raise NotImplementedError("not supported llm mode")

    return ChatOpenAI(
        model=env.llm_model_id,
        api_key=env.llm_api_key,
        base_url=env.llm_base_url,
    )
