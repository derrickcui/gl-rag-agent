from typing import List, Dict, Any


def build_evidence_from_citations(
    citations: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    将“已对齐 citation”转换为可审计的 evidence（原文证据）
    """

    # 建 chunk_id → chunk 映射
    chunk_map = {
        c.get("chunk_id"): c
        for c in chunks
        if c.get("chunk_id")
    }

    evidence: List[Dict[str, Any]] = []

    for c in citations or []:
        chunk_id = c.get("chunk_id")
        if not chunk_id or chunk_id not in chunk_map:
            continue

        chunk = chunk_map[chunk_id]
        content = chunk.get("content") or ""

        start = c.get("start")
        end = c.get("end")

        quote = ""

        # 1️⃣ 优先：用 alignment 后的 start / end
        if isinstance(start, int) and isinstance(end, int):
            if 0 <= start < end <= len(content):
                quote = content[start:end].strip()

        # 2️⃣ fallback：用 answer_span 在 chunk 中找
        if not quote:
            span = (c.get("answer_span") or "").strip()
            if span and span in content:
                idx = content.find(span)
                quote = content[idx : idx + len(span)]

        # 3️⃣ 最终兜底：截一小段（保证 evidence 不为空）
        if not quote:
            quote = content[:200]

        evidence.append(
            {
                "claim": c.get("answer_span") or "",
                "chunk_id": chunk_id,
                "doc_id": c.get("doc_id"),
                "parent_id": c.get("parent_id"),
                "quote": quote,
            }
        )

    return evidence
