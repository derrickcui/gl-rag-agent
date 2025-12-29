# app/schemas/response.py

from typing import List, Any, Optional
from pydantic import BaseModel, Field


class DocChunk(BaseModel):
    id: str
    title: str | None = None
    content: str
    score: float | None = None


class Citation(BaseModel):
    """
    回答中用到的证据信息（支持前端做精准高亮）。
    """
    answer_span: str              # 回答中被引用的文本片段
    chunk_id: str                 # 使用的 chunk id
    doc_id: Optional[str] = None  # 对应文档 doc_id（可选）
    reason: Optional[str] = None  # LLM 给出的简短说明（可选）
    doc_title: Optional[str] = None

    # 对齐后的位置（可选）：answer 中该 span 的起止索引
    start: Optional[int] = None
    end: Optional[int] = None


class ChatResponse(BaseModel):
    answer: str
    documents: List[DocChunk] = Field(default_factory=list)
    citations: List[Citation] = Field(default_factory=list)
    confidence: Optional[str] = Field(
        default=None,
        description="检索整体置信度：HIGH / LOW"
    )

    confidence_reason: Optional[str] = Field(
        default=None,
        description="置信度判定原因（如 SCORE_TOO_CLOSE / TOO_FEW_CHUNKS 等）"
    )

class ExtractItem(BaseModel):
    term: str
    definition: str | None = None
    source_id: str | None = None


class ExtractResponse(BaseModel):
    items: List[ExtractItem]
    raw_answer: str | None = None


class WorkflowResponse(BaseModel):
    mode: str
    result: Any
