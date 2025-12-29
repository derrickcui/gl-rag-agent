import json
from typing import TypedDict, List, Dict, Any, Optional

from typing_extensions import Annotated
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from app.context.rag_context import rag_confidence, rag_confidence_reason
from app.tools.context_tool import build_context_docs
from app.tools.retrieve_tool import retrieve_chunks
from app.tools.llm_tool import LLMRouter
from app.prompts.rag_prompt import build_rag_messages
from app.prompts.extract_prompt import build_extract_messages
from app.utility.citation_alignment import align_citations
from app.config.log import logger
from app.utility.citation_llm_alignment import llm_align_citations
from app.utility.evidence_builder import build_evidence_from_citations
from app.tools.post_llm_tool import post_llm_node

# ⚠️ IMPORTANT:
# RagState must be fully JSON-serializable
# Do NOT put Pydantic models or custom classes here
# =========================================================
# RAG Workflow State
# =========================================================
class RagState(TypedDict, total=False):
    # ---------- 输入 ----------
    query: str
    provider: Optional[str]
    context: Dict[str, Any]

    # ---------- 检索结果 ----------
    # doc 级上下文（合并后的）
    docs: List[Dict[str, Any]]
    # 原始 chunk 列表（检索出来的，每个 chunk 包含 id / doc_id / content / score / chunk_index …）
    chunks: List[Dict[str, Any]]
    confidence: str
    confidence_reason: str

    # ---------- 输出 ----------
    answer: str
    # LLM 生成的引用信息
    citations: List[Dict[str, Any]]
    evidence: List[Dict[str, Any]]

    # ---------- 可选：消息历史 ----------
    messages: Annotated[List[Dict[str, Any]], add_messages]


# =========================================================
# RAG Nodes
# =========================================================

async def rag_retrieve_node(state: RagState) -> RagState:
    logger.info(f"[DEBUG] rag_retrieve_node state.context = {state.get('context')}")

    """
    Retrieve relevant chunks and build doc-level context.
    """
    query = state["query"]
    context = state.get("context")

    # 1) Chunk-level retrieval (Hybrid: BM25 + KNN + RRF)
    chunks = await retrieve_chunks(
        query=query,
        top_k=20,
        context=context
    )

    # 2) Merge chunks into doc-level context blocks
    docs = build_context_docs(
        chunks,
        max_docs=10,
        max_chunks_per_doc=3,
        max_chars_per_doc=2000,
    )

    confidence = rag_confidence.get()
    reason = rag_confidence_reason.get()

    logger.info(
        "RAG retrieve done: chunks=%d, confidence=%s, reason=%s",
        len(chunks),
        confidence,
        reason,
    )

    # 既保留合并后的 docs，也保留原始 chunks 供后续引用标注用
    return {
        "docs": docs,
        "chunks": chunks,
        "confidence": confidence,
        "confidence_reason": reason,
    }

def is_strong_fact_query(query: str) -> bool:
    """
    判断是否为明显的事实/标题型查询
    （不引入 NLP，不影响其他逻辑）
    """
    if not query:
        return False

    # 经验规则：年份 + 专有名词
    if any(ch.isdigit() for ch in query) and len(query) >= 8:
        return True

    return False


async def rag_generate_node(state: RagState) -> RagState:
    router = LLMRouter()
    provider = state.get("provider")

    confidence = state.get("confidence")
    reason = state.get("confidence_reason")

    logger.info(
        "RAG generate start: confidence=%s, reason=%s",
        confidence,
        reason,
    )

    # ⭐ 对明显事实型 query 放宽一次
    if (
        confidence == "LOW"
        and reason == "SCORE_TOO_CLOSE"
        and is_strong_fact_query(state["query"])
    ):
        logger.info(
            "Override LOW confidence due to SCORE_TOO_CLOSE for strong fact query: %s",
            state["query"],
        )
        confidence = "HIGH"

    # ----------------------------
    # 1️⃣ Prompt
    # ----------------------------
    messages = build_rag_messages(
        query=state["query"],
        docs=state["docs"],
        chunks=state["chunks"],
        confidence=confidence,
        reason=reason,
    )

    raw = await router.chat(
        provider=provider,
        messages=messages,
    )

    # ----------------------------
    # 2️⃣ Parse JSON（新结构）
    # ----------------------------
    try:
        parsed = json.loads(raw)
    except Exception:
        logger.error("Failed to parse LLM JSON")
        return {
            "answer": raw,
            "citations": [],
        }

    # ✅ 结论 = 最终 answer
    conclusion = (parsed.get("conclusion") or "").strip()

    # ✅ key_points（可用于 UI / 拼接）
    key_points = parsed.get("key_points") or []

    # 👉 可选：把 key_points 拼进 answer（推荐）
    answer = conclusion
    if key_points:
        answer += "\n\n要点：\n"
        for idx, p in enumerate(key_points, 1):
            answer += f"{idx}. {p}\n"

    # ----------------------------
    # 3️⃣ 适配 citations → answer_span
    # ----------------------------
    raw_citations = parsed.get("citations") or []

    citations = []
    for c in raw_citations:
        citations.append(
            {
                "answer_span": c.get("claim", ""),   # ⭐ 关键映射
                "chunk_id": c.get("chunk_id"),
                "doc_id": c.get("doc_id"),
                "parent_id": c.get("parent_id"),
                "reason": c.get("reason"),
            }
        )

    # ----------------------------
    # 4️⃣ LLM 语义对齐（你已有）
    # ----------------------------
    citations = await llm_align_citations(
        answer=answer,
        citations=citations,
        provider=provider,
    )

    # ----------------------------
    # 5️⃣ 规则 / fuzzy 兜底（你已有）
    # ----------------------------
    aligned = align_citations(
        answer=answer,
        citations=citations,
        chunks=state.get("chunks", []),
    )

    evidence = build_evidence_from_citations(
        citations=aligned,
        chunks=state.get("chunks", []),
    )

    # ----------------------------
    # 6️⃣ 返回（⚠️ 不要丢 confidence）
    # ----------------------------
    return {
        "answer": answer,
        "citations": aligned,
        "confidence": confidence,
        "confidence_reason": reason,
        "evidence": evidence,
    }



def extract_citations_from_answer(answer: str) -> list[dict]:
    """
    临时占位实现

    后续你可以替换为：
    - LLM structured call
    - regex detect
    - JSON schema prompt
    """
    return []

# =========================================================
# RAG Workflow Builder
# =========================================================

def build_rag_workflow():
    builder = StateGraph(RagState)

    builder.add_node("retrieve", rag_retrieve_node)
    builder.add_node("generate", rag_generate_node)
    builder.add_node("post_llm", post_llm_node)  # ⭐ 新增

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "post_llm")  # ⭐ 新增
    builder.add_edge("post_llm", END)  # ⭐ 新增

    return builder.compile()


# =========================================================
# Extract Workflow State
# =========================================================

class ExtractState(TypedDict, total=False):
    """
    State schema for Extract workflow.
    """

    # ---------- Inputs ----------
    query: str
    provider: Optional[str]
    top_k: int
    context: Dict[str, Any]

    # ---------- Retrieval result ----------
    docs: List[Dict[str, Any]]

    # ---------- Output ----------
    raw_answer: str


# =========================================================
# Extract Nodes
# =========================================================

async def extract_retrieve_node(state: ExtractState) -> ExtractState:
    """
    Retrieve chunks and merge into doc-level context for extraction.
    """
    chunks = await retrieve_chunks(
        query=state["query"],
        top_k=state.get("top_k", 50),
        context=state.get("context"),
    )

    docs = build_context_docs(
        chunks,
        max_docs=15,
        max_chunks_per_doc=4,
        max_chars_per_doc=2500,
    )

    return {"docs": docs}


async def extract_llm_node(state: ExtractState) -> ExtractState:
    """
    Run extraction prompt using LLM.
    """
    router = LLMRouter()
    provider = state.get("provider")

    messages = build_extract_messages(
        query=state["query"],
        docs=state["docs"],
    )

    answer = await router.chat(
        provider=provider,
        messages=messages,
    )

    return {"raw_answer": answer}


# =========================================================
# Extract Workflow Builder
# =========================================================

def build_extract_workflow():
    builder = StateGraph(ExtractState)

    builder.add_node("retrieve", extract_retrieve_node)
    builder.add_node("llm", extract_llm_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "llm")
    builder.add_edge("llm", END)

    return builder.compile()
