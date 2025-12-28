from typing import List, Dict, Any, Optional
import httpx

from app.config.settings import settings
from app.tools.embedding_tool import embed_text
from app.context.rag_context import rag_confidence, rag_confidence_reason
from app.schemas.context import ChatContext
from app.config.log import logger

def build_rag_payload(context: Optional[ChatContext]) -> Optional[Dict[str, Any]]:
    """
    UI -> RAG 使用 context
    RAG -> Java retrieval service 使用 rag
    """
    if not context:
        return None

    return {
        "mode": context.mode,
        # ⚠️ Java 侧字段建议用 docIds（camelCase）
        "docIds": context.doc_ids or [],
    }

async def retrieve_chunks(
    query: str,
    top_k: int = 20,
    context: Optional[ChatContext] = None,
) -> List[Dict[str, Any]]:

    # ---------- defensive defaults ----------
    rag_confidence.set("LOW")
    rag_confidence_reason.set("UNKNOWN")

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
        "rag": build_rag_payload(context),
    }

    # =========================================================
    # ⭐ DOC-AWARE RETRIEVAL（核心）
    # =========================================================
    if context:
        logger.info(
            "[RAG->JAVA] context.mode=%s, doc_ids=%s",
            context.mode,
            context.doc_ids,
        )
        logger.info(
            "[RAG->JAVA] payload.rag=%s",
            payload["rag"],
        )

    # ---------- call retrieval service ----------
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            settings.RETRIEVAL_SERVICE_URL,
            json=payload
        )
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
                "title": c.get("documentTitle") or c.get("title"),
                "chunk_index": c.get("chunkIndex") or c.get("chunk_index"),
                "content": c.get("chunkContent") or c.get("content"),
                "score": c.get("score", 0.0),
            }
        )

    #logger.info(f"result: {results}")
    return results
