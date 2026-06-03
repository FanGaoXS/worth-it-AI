from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    # 客户端必须传 query
    query: str = Field(..., description="用户的提问或分析需求", example="Vision Pro 到底值不值买？")
    # 选传，如果要维持多轮对话记忆，必须传同一个 thread_id
    thread_id: Optional[str] = Field(default="default_thread_123", description="会话线程ID，用于隔离和追踪上下文")


class ChatResponse(BaseModel):
    status: str = Field("success", description="状态码")
    scout_report: Optional[str] = Field(None, description="舆情避坑报告")
    calculator_report: Optional[str] = Field(None, description="性价比计算报告")
    final_verdict: Optional[str] = Field(None, description="最终裁决报告")
