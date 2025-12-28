from typing import List, Optional, Literal
from pydantic import BaseModel


class ChatContext(BaseModel):
    """
    上下文约束，用于控制 RAG / Search / Retrieval 行为
    """

    # ⭐ 文档级约束（最关键）
    doc_ids: Optional[List[str]] = None

    # ⭐ RAG 模式（预留，先不强制用）
    mode: Literal[
        "GLOBAL",       # 全库
        "DOC_STRICT",   # 只在 doc_ids 内
        "DOC_BOOST",    # doc_ids 优先
    ] = "GLOBAL"

    # ⭐ 是否严格（STRICT 时不允许 fallback）
    strict: bool = False
