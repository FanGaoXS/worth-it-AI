from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_openai import ChatOpenAI

from environment.environment import Env

SUMMARIZE_PROMPT_TEMPLATE = """
你是一个记忆提炼管家。下面是用户与多智能体系统之前的历史对话记录，
以及一份已经存在的前情提要（如果有）。
请将新的对话内容增量融合到旧的前情提要中，生成一份更新后的、紧凑的全局前情提要。
要求：只保留核心事实、用户做过的选择、以及精算得出的重要数字。控制在200字以内。

[原有的前情提要]: {existing_summary}
[新产生的需要提炼的老对话]: {old_messages_text}
"""


class SummarizerAgent:
    _llm: BaseChatModel

    def __init__(self, env: Env):
        self._llm = ChatOpenAI(
            model=env.llm_model_id,
            api_key=env.llm_api_key,
            base_url=env.llm_base_url,
            temperature=0.0,
        )

    def extract_summary(self, old_messages: list, existing_summary: str) -> str:
        if not old_messages:
            return existing_summary

        # 把 Message 数组压成文本
        old_messages_text = ""
        for m in old_messages:
            # ⚡ 动态提取发言者身份：
            # 1. 优先获取显式指定的 name（如 "Scout", "Calculator"）
            # 2. 如果没有 name（比如用户的 HumanMessage），则退而求其次拿它的 type（如 "human"）
            # 3. 最后首字母大写，增强 Prompt 的阅读舒适度
            sender_name = (m.name or m.type).capitalize()
            old_messages_text += f"{sender_name}: {m.content}\n"

        # 渲染 Prompt
        full_prompt = SUMMARIZE_PROMPT_TEMPLATE.format(
            existing_summary=existing_summary if existing_summary else "暂无",
            old_messages_text=old_messages_text
        )

        # 交付大模型推理，直接返回纯字符串结果
        response = self._llm.invoke([SystemMessage(content=full_prompt)])
        return response.content
