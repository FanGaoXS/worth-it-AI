from fastapi import HTTPException
from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from starlette import status

from domain.user import UserProfile
from environment.environment import Env
from rest.model import model
from storage.storage import Storage


class Handler:
    _agent: CompiledStateGraph
    _storage: Storage

    def __init__(
            self,
            env: Env,
            agent: CompiledStateGraph,
            storage: Storage,
    ):
        self._agent = agent
        self._storage = storage

    @staticmethod
    async def ping():
        return "pong"

    async def register_user(
            self,
            req: model.RegisterUserRequest,
    ) -> model.Response[model.RegisterUserResponse]:
        profile = UserProfile(
            user_id=req.user_id,
            consumption_level=req.consumption_level,
            core_concern=req.core_concern,
            role_identity=req.role_identity,
        )
        await self._storage.save_profile(profile)
        return model.Response(
            code=status.HTTP_201_CREATED,
            message="success",
            data=model.RegisterUserResponse(
                user_id=req.user_id,
            )
        )

    async def chat(
            self,
            req: model.ChatRequest,
    ) -> model.Response[model.ChatResponse]:
        """
        处理智能体决策流的 HTTP 请求
        """

        user_profile = await self._storage.get_profile(req.user_id)
        if user_profile is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="user not found",
            )

        # 1. 关键：将客户端传来的 user_id和thread_id 包装进 LangGraph 的运行时配置中
        # 这样底层的 Checkpointer 就能自动识别并加载该用户的历史上下文
        thread_id = "-".join(["chat", req.user_id, req.thread_id])
        config = {"configurable": {
            "thread_id": thread_id,
        }}

        # 2. 初始化图的状态，只塞入用户的原始问题
        initial_state = {
            "query": req.query,
            "messages": [HumanMessage(content=req.query)],
            "user_profile": user_profile.model_dump(),
        }

        try:
            # 3. 异步触发图的流转：scout -> calculator -> verdict
            # ainvoke 会自动在节点间传递 state，并在每个节点结束后自动 merge 你的 AgentStatePatch
            final_state = await self._agent.ainvoke(initial_state, config=config)
            final_messages = final_state.get("messages", [])

            # 4. 逆序优雅提取：大模型在最后一轮吐出的热乎报告一定是排在消息流最末尾的。
            # 我们通过 Python 的 reversed 逆序扫描，能以最快、最稳的方式捕获报告。
            scout_rep = next((m.content for m in reversed(final_messages) if "【避坑风险报告】" in m.content), None)
            calc_rep = next((m.content for m in reversed(final_messages) if "【性价比精算报告】" in m.content), None)
            verdict_rep = next((m.content for m in reversed(final_messages) if "【最终裁决报告】" in m.content), None)

            # 5. 组装响应回传给前端
            return model.Response(
                code=status.HTTP_201_CREATED,
                message="success",
                data=model.ChatResponse(
                    scout_report=scout_rep,
                    calculator_report=calc_rep,
                    final_verdict=verdict_rep,
                ),
            )


        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"智能体多轮对话流转中断: {str(e)}"
            )


def new(
        env: Env,
        agent: CompiledStateGraph,
        storage: Storage,
) -> Handler:
    return Handler(env, agent, storage)
