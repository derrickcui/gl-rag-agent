from typing import Dict, Any, List
from app.config.log import logger


async def post_llm_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Post-LLM enhance node
    - Ground citations / evidence to retrieve-time metadata
    - No LLM, no IO, deterministic only
    """

    chunks: List[Dict[str, Any]] = state.get("chunks", [])
    citations: List[Dict[str, Any]] = state.get("citations", [])
    evidence: List[Dict[str, Any]] = state.get("evidence", [])

    if not chunks:
        logger.warning("[post_llm] no chunks found, skip enrich")
        return state

    # -----------------------------------------
    # 1️⃣ 建索引：chunk_id / document_id → meta
    # -----------------------------------------
    chunk_map: Dict[str, Dict[str, Any]] = {}
    doc_map: Dict[str, Dict[str, Any]] = {}

    for c in chunks:
        chunk_id = c.get("chunk_id")
        document_id = c.get("document_id")   # ✅ 修正字段名

        if chunk_id:
            chunk_map[chunk_id] = c

        if document_id and document_id not in doc_map:
            doc_map[document_id] = {
                "document_id": document_id,
                "doc_title": c.get("title"),
                "parent_id": c.get("parent_id"),
            }

    # -----------------------------------------
    # 2️⃣ enrich helper
    # -----------------------------------------
    def enrich(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        enriched = []

        for item in items:
            new_item = dict(item)

            chunk_id = item.get("chunk_id")
            document_id = item.get("document_id") or item.get("doc_id")

            # ✅ 优先用 chunk 对齐（最可靠）
            if chunk_id and chunk_id in chunk_map:
                c = chunk_map[chunk_id]

                new_item["document_id"] = c.get("document_id")
                new_item["doc_title"] = c.get("title")
                new_item["chunk_index"] = c.get("chunk_index")
                new_item["parent_id"] = c.get("parent_id")

            # fallback：doc 对齐
            elif document_id and document_id in doc_map:
                d = doc_map[document_id]
                new_item["doc_title"] = d.get("doc_title")
                new_item["parent_id"] = d.get("parent_id")

            enriched.append(new_item)

        return enriched

    # -----------------------------------------
    # 3️⃣ 回写 state（⚠️ 顺序很重要）
    # -----------------------------------------
    if citations:
        enriched_citations = enrich(citations)
        state["citations"] = enriched_citations
        #logger.info("citations(enriched)=%s", enriched_citations)

    if evidence:
        enriched_evidence = enrich(evidence)
        state["evidence"] = enriched_evidence
        #logger.info("evidence(enriched)=%s", enriched_evidence)

    logger.info(
        "[post_llm] enriched citations=%d, evidence=%d",
        len(state.get("citations", [])),
        len(state.get("evidence", [])),
    )

    return state
