from pydantic import BaseModel, Field
from typing import List, Optional

from app.schemas.context import ChatContext


class ChatRequest(BaseModel):
    query: str = Field(..., description="用户查询")
    top_k: int = Field(20, description="召回文档数量")
    provider: Optional[str] = Field(None, description="LLM provider，可覆盖默认配置")
    context: Optional[ChatContext] = None


class SummaryRequest(BaseModel):
    query: str
    doc_ids: Optional[List[str]] = None
    top_k: int = 10
    provider: Optional[str] = None

    def to_chat_request(self, summarize: bool = False) -> ChatRequest:
        if summarize:
            q = f"请对以下内容做摘要：{self.query}"
        else:
            q = self.query
        return ChatRequest(query=q, top_k=self.top_k, provider=self.provider)


class ExtractRequest(BaseModel):
    query: str
    top_k: int = 20
    provider: Optional[str] = None
    # 将来可以扩展 type=glossary/entity/relations 等


class WorkflowRequest(BaseModel):
    query: str
    mode: str = "auto"  # auto / qa / summary / extract
    provider: Optional[str] = None
