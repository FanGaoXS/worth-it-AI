from langchain_community.embeddings import DashScopeEmbeddings
from langchain_core.embeddings import Embeddings

from environment.environment import Env


def new(env: Env) -> Embeddings:
    return DashScopeEmbeddings(
        dashscope_api_key=env.embd_api_key,
        model=env.embd_model_id,
    )
