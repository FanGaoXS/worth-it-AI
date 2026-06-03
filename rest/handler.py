from fastapi import HTTPException
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph

from environment.environment import Env
from rest.model.model import ChatRequest, ChatResponse


class Handler:
    _agent: CompiledStateGraph

    def __init__(self, agent: CompiledStateGraph):
        self._agent = agent

    @staticmethod
    async def ping():
        return "pong"

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """
        处理智能体决策流的 HTTP 请求
        """
        # 1. 关键：将客户端传来的 thread_id 包装进 LangGraph 的运行时配置中
        # 这样底层的 BaseCheckpointSaver (MemorySaver) 就能自动识别并加载该用户的历史上下文
        config = {"configurable": {"thread_id": request.thread_id}}

        # 2. 初始化图的状态，只塞入用户的原始问题
        initial_state = {
            "query": request.query,
            "messages": [HumanMessage(content=request.query)]
        }

        try:
            # 3. 异步触发图的流转：scout -> calculator -> verdict
            # ainvoke 会自动在节点间传递 state，并在每个节点结束后自动 merge 你的 AgentStatePatch
            final_state = self._agent.invoke(initial_state, config=config)
            final_messages = final_state.get("messages", [])

            # 4. 逆序优雅提取：大模型在最后一轮吐出的热乎报告一定是排在消息流最末尾的。
            # 我们通过 Python 的 reversed 逆序扫描，能以最快、最稳的方式捕获报告。
            scout_rep = next((m.content for m in reversed(final_messages) if "【避坑风险报告】" in m.content), None)
            calc_rep = next((m.content for m in reversed(final_messages) if "【性价比精算报告】" in m.content), None)
            verdict_rep = next((m.content for m in reversed(final_messages) if "【最终裁决报告】" in m.content), None)

            # 5. 组装响应回传给前端
            return ChatResponse(
                status="success",
                scout_report=scout_rep,
                calculator_report=calc_rep,
                final_verdict=verdict_rep
            )


        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"智能体多轮对话流转中断: {str(e)}"
            )


def new(env: Env, agent: CompiledStateGraph) -> Handler:
    return Handler(agent)
