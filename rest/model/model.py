from typing import TypeVar, Optional, Generic

from pydantic import BaseModel, Field

T = TypeVar('T')


class RegisterUserRequest(BaseModel):
    """
    用户注册/录入画像 请求体 (DTO)
    完全面向前端契约，字段可根据接口对前端的要求设为必填或选填
    """
    # user_id 是必填的，必须有值
    user_id: str = Field(
        ...,
        description="用户唯一标识 ID，由前端生成或通过 Auth 系统获取",
        examples=["user_backend_dev_001"]
    )

    # 画像标签设为可选 (str)，允许前端不传或传 null
    consumption_level: str = Field(
        default="",
        description="消费偏好等级 (选填)",
        examples=["追求性价比", "高预算", "极客发烧友"]
    )

    core_concern: str = Field(
        default="",
        description="核心诉求/关注点 (选填)",
        examples=["实用省心", "技术极客", "极致性能"]
    )

    role_identity: str = Field(
        default="",
        description="角色/身份标签 (选填)",
        examples=["职场新人", "资深架构师", "独立开发者"]
    )


class RegisterUserResponse(BaseModel):
    """用户注册/更新画像 响应体"""
    user_id: str = Field(..., description="当前成功处理的用户 ID")


class ChatRequest(BaseModel):
    user_id: str = Field(..., description="用户的ID")
    # 客户端必须传 query
    query: str = Field(..., description="用户的提问或分析需求", example="Vision Pro 到底值不值买？")
    # 选传，如果要维持多轮对话记忆，必须传同一个 thread_id
    thread_id: Optional[str] = Field(default="default_thread_123", description="会话线程ID，用于隔离和追踪上下文")


class ChatResponse(BaseModel):
    """智能体对话 响应体"""
    scout_report: Optional[str] = Field(None, description="舆情避坑报告")
    calculator_report: Optional[str] = Field(None, description="性价比计算报告")
    final_verdict: Optional[str] = Field(None, description="最终裁决报告")


class Response(BaseModel, Generic[T]):
    """全局统一 JSON 返回格式"""
    code: int = Field(200, description="业务状态码")
    message: str = Field("success", description="响应消息")
    data: T | None = Field(None, description="具体的业务数据")
