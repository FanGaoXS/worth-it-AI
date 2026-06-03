from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from environment.environment import Env
from tool.search import Search

SYSTEM_PROMPT_TEMPLATE = """
你是一个挑剔的避坑专家。
请结合已知的历史背景，以及本轮最新的联网引用数据，列举出这个选择可能存在的潜在风险、全网高频吐槽点。
字数控制在100字以内，客观中立。

{summary_block}
{search_block}
"""


class ScoutAgent:
    """舆情避坑专家"""
    _llm: BaseChatModel
    _search: Search

    def __init__(self, env: Env, search: Search):
        self._llm = ChatOpenAI(
            model=env.llm_model_id,
            api_key=env.llm_api_key,
            base_url=env.llm_base_url,
            temperature=0.4,
        )
        self._search = search

    def invoke(self, query: str, history_messages: list, summary: str = "") -> AIMessage:
        search_response = self._search.search(f"{query} 缺点 吐槽 风险 避坑")

        summary_block = f"\n[前情提要（长效记忆）]:\n{summary}\n" if summary else ""
        search_block = f"\n[全网实时动态引用数据]:\n{search_response}" if search_response else ""
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            summary_block=summary_block,
            search_block=search_block,
        )

        messages = [SystemMessage(content=system_prompt)] + history_messages
        response = self._llm.invoke(messages)
        return AIMessage(
            content=f"【避坑风险报告】:\n{response.content}",
            name="scout"
        )
