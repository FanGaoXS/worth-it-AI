from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from environment.environment import Env

SYSTEM_PROMPT_TEMPLATE = """
你是首席裁决官。
请综合历史背景、避坑专家的风险报告以及精算师的报价，给用户给出最终的购买/选择裁决建议。
字数控制在100字以内，一针见血。

{summary_block}
"""


class VerdictAgent:
    """终审辩证智者"""
    _llm: BaseChatModel

    def __init__(self, env: Env):
        self._llm = ChatOpenAI(
            model=env.llm_model_id,
            api_key=env.llm_api_key,
            base_url=env.llm_base_url,
            temperature=0.2,
        )

    def invoke(self, history_messages: list, summary: str = "") -> AIMessage:
        summary_block = f"\n[前情提要（长效记忆）]:\n{summary}\n" if summary else ""
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            summary_block=summary_block,
        )

        messages = [SystemMessage(content=system_prompt)] + history_messages
        response = self._llm.invoke(messages)
        return AIMessage(
            content=f"【最终裁决报告】:\n{response.content}",
            name="verdict"
        )
