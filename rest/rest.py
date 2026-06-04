from fastapi import FastAPI
from starlette import status
from starlette.middleware.cors import CORSMiddleware

from environment.environment import Env
from rest.handler import Handler
from rest.model import model


class RestServer:
    _s: FastAPI
    _handler: Handler

    def __init__(self, handler: Handler):
        s = FastAPI(
            title="WorthIt AI - Multi-Agent RESTful API",
            description="通过 HTTP 接口调用多 Agent 决策系统",
            version="1.0.0"
        )
        # 允许跨域（前端或其它微服务调用必备）
        s.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
        self._s = s
        self._handler = handler

        # 在初始化时就直接把路由注册好
        self._register_handlers()

    def _register_handlers(self):
        self._s.get("/ping")(self._handler.ping)

        self._s.post(
            "/api/v1/user/register",
            response_model=model.Response[model.RegisterUserResponse],
            status_code=status.HTTP_201_CREATED,
            summary="注册用户"
        )(self._handler.register_user)

        self._s.post(
            "/api/v1/chat",
            response_model=model.Response[model.ChatResponse],
            status_code=status.HTTP_201_CREATED,
            summary="智能体对话"
        )(self._handler.chat)

    @property
    def app(self) -> FastAPI:
        """对外暴露内部的 FastAPI 实例，供 Uvicorn 识别"""
        return self._s


def new(env: Env, handler: Handler) -> RestServer:
    return RestServer(handler)
