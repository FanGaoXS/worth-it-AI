from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from domain.user import UserProfile
from environment.environment import Env

SYSTEM_PROMPT_TEMPLATE = """
你是一个挑剔的避坑专家。
请结合已知的历史背景，以及本轮最新的联网引用数据，列举出这个选择可能存在的潜在风险、全网高频吐槽点。
字数控制在100字以内，客观中立。
{summary_block}
{search_block}

【👥 当前用户画像契约】
- 身份标签: {role_identity}
- 消费偏好: {consumption_level}
- 核心诉求: {core_concern}

【🛠️ 动态定制要求】
1. 风险筛选侧重：必须切中用户的【核心诉求】与【消费偏好】（例如：面对"追求性价比"的用户，重点揭露高昂的隐形后期维护成本；面对"实用省心"的用户，重点吐槽繁琐的配置流程）。
2. 语言表达风格：措辞的专业度或通俗度需要匹配用户的【身份标签】。
"""


class ScoutAgent:
    """舆情避坑专家"""
    _llm: BaseChatModel
    _search: Any

    def __init__(self, env: Env, mcp_tools: list):
        self._llm = ChatOpenAI(
            model=env.llm_model_id,
            api_key=env.llm_api_key,
            base_url=env.llm_base_url,
            temperature=0.4,
        )
        self._search = next(
            (t for t in mcp_tools if "search" in t.name.lower()),
            None
        )
        if not self._search:
            raise ValueError("🚨 基础设施配置错误：未在 MCP 中检测到联网搜索工具！")

    async def ainvoke(
            self,
            query: str,
            history_messages: list,
            user_profile: UserProfile,
            summary: str = "",
    ) -> AIMessage:
        result = await self._search.ainvoke({
            "query": f"{query} 缺点 吐槽 风险 避坑",
        })
        search_response = result if isinstance(result, str) else getattr(result, "content", str(result))

        summary_block = f"\n[前情提要（长效记忆）]:\n{summary}\n" if summary else ""
        search_block = f"\n[全网实时动态引用数据]:\n{search_response}" if search_response else ""
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            summary_block=summary_block,
            search_block=search_block,
            role_identity=user_profile.role_identity,
            consumption_level=user_profile.consumption_level,
            core_concern=user_profile.core_concern,
        )

        messages = [SystemMessage(content=system_prompt)] + history_messages
        response = await self._llm.ainvoke(messages)
        return AIMessage(
            content=f"【避坑风险报告】:\n{response.content}",
            name="scout"
        )
