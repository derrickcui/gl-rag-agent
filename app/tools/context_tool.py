# app/tools/context_tool.py

from __future__ import annotations

from collections import defaultdict
from typing import List, Dict, Any


def _get_doc_key(chunk: Dict[str, Any]) -> str:
    """
    从 chunk 里抽取一个可用的 document 唯一 id.
    兼容多种字段名，优先顺序：
    document_id -> doc_id -> parent_id -> id
    """
    return (
        chunk.get("document_id")
        or chunk.get("doc_id")
        or chunk.get("parent_id")
        or chunk.get("id")
        or ""
    )


def _get_title(chunk: Dict[str, Any]) -> str:
    """
    获取标题，兼容 title / document_title。
    """
    return (
        chunk.get("title")
        or chunk.get("documentTitle")
        or chunk.get("document_title")
        or ""
    )


def build_context_docs(
    chunks: List[Dict[str, Any]],
    *,
    max_docs: int = 10,
    max_chunks_per_doc: int = 3,
    max_chars_per_doc: int = 2000,
) -> List[Dict[str, Any]]:
    """
    将 chunk 级检索结果整理为 doc 级上下文。

    规则（可以后续根据需要调参）：
    1. 按 document_id 分组
    2. 每个文档按 score 降序选取前 max_chunks_per_doc 个 chunk
    3. 选中的 chunk 按 chunk_index 升序拼接
    4. 每个文档内容截断到 max_chars_per_doc 字符
    5. 文档总数限制为 max_docs，按 max chunk score 降序排序
    """

    if not chunks:
        return []

    # 1. 按 document_id 分组
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in chunks:
        doc_key = _get_doc_key(c)
        if not doc_key:
            # 没有 doc id 的，也可以单独当成一个 doc
            doc_key = f"__chunk__:{c.get('chunk_id') or c.get('id')}"
        grouped[doc_key].append(c)

    docs: List[Dict[str, Any]] = []

    # 2. 针对每个文档处理
    for doc_id, group in grouped.items():
        # 按 score 降序挑选前 max_chunks_per_doc
        sorted_by_score = sorted(
            group,
            key=lambda x: float(x.get("score") or 0.0),
            reverse=True,
        )
        selected = sorted_by_score[:max_chunks_per_doc]

        # 再按 chunk_index 升序拼接（没有 chunk_index 的，就保持原顺序）
        selected_sorted = sorted(
            selected,
            key=lambda x: int(x.get("chunk_index") or 0),
        )

        title = ""
        for c in selected_sorted:
            title = _get_title(c)
            if title:
                break

        # 拼接内容
        contents = [str(c.get("content") or c.get("chunkContent") or "") for c in selected_sorted]
        merged_content = "\n\n".join([c for c in contents if c.strip()])

        # 截断
        if len(merged_content) > max_chars_per_doc:
            merged_content = merged_content[:max_chars_per_doc] + "..."

        max_score = max(float(c.get("score") or 0.0) for c in selected_sorted)

        docs.append(
            {
                "id": doc_id,
                "title": title,
                "content": merged_content,
                "score": max_score,
            }
        )

    # 3. 文档级排序 + 限制数量
    docs_sorted = sorted(docs, key=lambda x: float(x.get("score") or 0.0), reverse=True)
    return docs_sorted[:max_docs]
