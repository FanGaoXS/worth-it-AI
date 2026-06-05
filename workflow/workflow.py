from typing import (
    TypedDict,
    Annotated,
    Sequence,
)

from langchain_core.messages import (
    BaseMessage,
    RemoveMessage,
    HumanMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import (
    StateGraph,
    START,
    END,
    add_messages,
)
from langgraph.graph.state import CompiledStateGraph
from psycopg import Connection
from psycopg_pool import ConnectionPool

from agent.calculator import CalculatorAgent
from agent.scout import ScoutAgent
from agent.summarizer import SummarizerAgent
from agent.verdict import VerdictAgent
from domain.user import UserProfile
from environment.environment import Env


class AgentStatePatch(TypedDict, total=False):
    # 👈 核心：Annotated[..., add_messages] 告诉 LangGraph：
    # 当 Node 返回一个新的 message 列表时，不要覆盖旧的，请自动追加（Append）到末尾！
    messages: Annotated[Sequence[BaseMessage], add_messages]
    summary: str


# 1. 定义图的状态（State）
# 状态在所有 Agent 节点之间流转，每个 Agent 都可以读取并往里追加内容
class AgentState(AgentStatePatch):
    query: str
    user_profile: dict


class Workflow:
    _pool: ConnectionPool
    _conn: Connection

    _scout_agent: ScoutAgent
    _calculator_agent: CalculatorAgent
    _verdict_agent: VerdictAgent
    _summarizer_agent: SummarizerAgent

    def __init__(
            self,
            env: Env,
            pool: ConnectionPool,
            scout_agent: ScoutAgent,
            calculator_agent: CalculatorAgent,
            verdict_agent: VerdictAgent,
            summarizer_agent: SummarizerAgent,
    ):
        self._pool = pool
        self._conn = self._pool.getconn()
        self._conn.autocommit = True

        self._scout_agent = scout_agent
        self._calculator_agent = calculator_agent
        self._verdict_agent = verdict_agent
        self._summarizer_agent = summarizer_agent

    def _setup_pg_checkpointer(self) -> PostgresSaver:
        checkpointer = PostgresSaver(self._conn)
        checkpointer.setup()

        return checkpointer

    def compile(self) -> CompiledStateGraph:
        graph = StateGraph(AgentState)

        graph.add_node("scout", self._scout_node)
        graph.add_node("calculator", self._calculator_node)
        graph.add_node("verdict", self._verdict_node)
        graph.add_node("summarizer", self._summarizer_node)

        graph.add_edge(START, "scout")
        graph.add_edge("scout", "calculator")
        graph.add_edge("calculator", "verdict")
        graph.add_edge("verdict", "summarizer")
        graph.add_edge("summarizer", END)

        return graph.compile(checkpointer=MemorySaver())

    def close(self):
        if self._conn:
            self._pool.putconn(self._conn)

    # 2. 定义各个 Agent 的节点（Nodes）
    async def _scout_node(self, state: AgentState) -> AgentStatePatch:
        user_profile = UserProfile.model_validate(state.get("user_profile"))
        ai_message = await self._scout_agent.ainvoke(
            query=state["query"],
            history_messages=state["messages"],
            user_profile=user_profile,
            summary=state.get("summary", "")
        )
        return {"messages": [ai_message]}

    def _calculator_node(self, state: AgentState) -> AgentStatePatch:
        ai_message = self._calculator_agent.invoke(
            history_messages=state["messages"],
            summary=state.get("summary", "")
        )
        return {"messages": [ai_message]}

    def _verdict_node(self, state: AgentState) -> AgentStatePatch:
        ai_message = self._verdict_agent.invoke(
            history_messages=state["messages"],
            summary=state.get("summary", "")
        )
        return {"messages": [ai_message]}

    def _summarizer_node(self, state: AgentState) -> AgentStatePatch:
        """记忆管家：检查消息队列，动态提取摘要，并把老消息从内存中‘抹去’"""
        messages = state.get("messages", [])

        # ⚡ 核心魔法：从后往前遍历，寻找最新一轮用户提问的索引位置
        last_human_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if isinstance(messages[i], HumanMessage):
                last_human_idx = i
                break

        # 💡 边界防御：如果找不到 HumanMessage，或者它排在第一位（索引为0）
        # 说明整个生命周期只有当前这一轮对话，根本没有老历史需要提炼，直接放行
        if last_human_idx <= 0:
            return {}

        # 1. 拆分边界
        old_messages = messages[:last_human_idx]
        existing_summary = state.get("summary", "")

        # 2. 🏋️ 脑力活外包给专业 Agent：拿回干干净净的新摘要字符串
        new_summary_text = self._summarizer_agent.extract_summary(
            old_messages=old_messages,
            existing_summary=existing_summary
        )

        # 3. 🛠️ 脏活累活留给 Node：组装 LangGraph 特有的 RemoveMessage 数组
        delete_patches = [RemoveMessage(id=m.id) for m in old_messages if m.id is not None]

        # 4. 返回状态补丁
        return {
            "summary": new_summary_text,
            "messages": delete_patches
        }


def new(
        env: Env,
        pool: ConnectionPool,
        scout: ScoutAgent,
        calculator: CalculatorAgent,
        verdict: VerdictAgent,
        summarizer: SummarizerAgent,
) -> Workflow:
    wf = Workflow(
        env,
        pool,
        scout,
        calculator,
        verdict,
        summarizer,
    )
    return wf
