# app/tools/retrieve_tool.py

from __future__ import annotations

from typing import List, Dict, Any, Optional, Union, cast
import httpx

from app.config.settings import settings
from app.tools.embedding_tool import embed_text
from app.context.rag_context import rag_confidence, rag_confidence_reason
from app.schemas.context import ChatContext
from app.config.log import logger


ContextLike = Union[ChatContext, Dict[str, Any]]


def normalize_context(context: Optional[ContextLike]) -> Optional[ChatContext]:
    """
    LangGraph state 里 context 很可能是 dict（可 JSON 序列化）
    这里统一转成 ChatContext，避免 AttributeError。
    """
    if context is None:
        return None

    if isinstance(context, ChatContext):
        return context

    if isinstance(context, dict):
        try:
            # pydantic v2
            return ChatContext.model_validate(context)
        except Exception as e:
            logger.warning("[retrieve_tool] invalid context dict, ignore. err=%s, context=%s", e, context)
            return None

    # 兜底：不认识的类型直接丢弃
    logger.warning("[retrieve_tool] unknown context type=%s, ignore", type(context))
    return None


def build_rag_payload(context: Optional[ChatContext]) -> Optional[Dict[str, Any]]:
    """
    UI -> RAG 使用 context
    RAG -> Java retrieval service 使用 rag
    """
    if not context:
        return None

    # 你现在 UI 传的是 doc_ids: [] 也没问题；Java 端可自行决定如何处理空数组
    return {
        "mode": context.mode,
        # Java 侧字段建议用 docIds（camelCase）
        "docIds": context.doc_ids or [],
        # 如果你 Java 端支持 strict，也可以带过去（可选）
        "strict": getattr(context, "strict", False),
    }


async def retrieve_chunks(
    query: str,
    top_k: int = 20,
    context: Optional[ContextLike] = None,
) -> List[Dict[str, Any]]:
    # ---------- defensive defaults ----------
    rag_confidence.set("LOW")
    rag_confidence_reason.set("UNKNOWN")

    # ---------- normalize context ----------
    ctx = normalize_context(context)

    # ---------- embedding ----------
    vector = await embed_text(query)

    payload: Dict[str, Any] = {
        "query": query,
        "topK": top_k,
        "embedding": {
            "model": settings.EMBEDDING_MODEL,
            "provider": settings.EMBEDDING_PROVIDER,
            "dimension": len(vector),
            "values": vector,
        },
        "rag": build_rag_payload(ctx),
    }

    # =========================================================
    # ⭐ DOC-AWARE RETRIEVAL（核心）
    # =========================================================
    if ctx:
        logger.info(
            "[RAG->JAVA] context.mode=%s, doc_ids=%s, strict=%s",
            ctx.mode,
            ctx.doc_ids,
            ctx.strict,
        )
        logger.info("[RAG->JAVA] payload.rag=%s", payload["rag"])

    # ---------- call retrieval service ----------
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(settings.RETRIEVAL_SERVICE_URL, json=payload)
        resp.raise_for_status()
        data = resp.json()

    rag_confidence.set(data.get("confidence", "LOW"))
    rag_confidence_reason.set(data.get("reason", "UNKNOWN"))

    results: List[Dict[str, Any]] = []
    for c in data.get("chunks", []):
        results.append(
            {
                "chunk_id": c.get("chunkId") or c.get("chunk_id"),
                "document_id": c.get("documentId") or c.get("document_id"),
                "parent_id": c.get("parentId") or c.get("parent_id"),

                # 这就是你后面要显示 title 的关键字段（优先 documentTitle）
                "title": c.get("documentTitle") or c.get("title"),

                "chunk_index": c.get("chunkIndex") or c.get("chunk_index"),
                "content": c.get("chunkContent") or c.get("content"),
                "score": c.get("score", 0.0),
            }
        )

    return results
