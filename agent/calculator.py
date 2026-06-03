from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage, AIMessage
from langchain_openai import ChatOpenAI

from environment.environment import Env

SYSTEM_PROMPT_TEMPLATE = """
你是精算师，负责全网比价与性价比精算。
请结合已知历史背景，对当前的对话做出精准的报价分析、隐藏成本挖掘。
字数控制在100字以内。

{summary_block}
"""


class CalculatorAgent:
    """理性的财务精算师"""
    _llm: BaseChatModel

    def __init__(self, env: Env):
        self._llm = ChatOpenAI(
            model=env.llm_model_id,
            api_key=env.llm_api_key,
            base_url=env.llm_base_url,
            temperature=0.0,
        )

    def invoke(self, history_messages: list, summary: str = "") -> AIMessage:
        summary_block = f"\n[前情提要（长效记忆）]:\n{summary}\n" if summary else ""
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            summary_block=summary_block,
        )

        messages = [SystemMessage(content=system_prompt)] + history_messages
        response = self._llm.invoke(messages)
        return AIMessage(
            content=f"【性价比精算报告】:\n{response.content}",
            name="calculator",
        )
