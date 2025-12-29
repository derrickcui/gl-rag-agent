# app/agents/rag_agent.py

from typing import AsyncGenerator

from app.graph.workflows import build_rag_workflow
from app.schemas.request import ChatRequest
from app.schemas.response import ChatResponse, DocChunk, Citation


class RagAgent:
    """
    RAG Agent
    - 负责把 LangGraph 的 state/update
      转换成【稳定、可消费的产品级输出协议】
    """

    def __init__(self):
        self.graph = build_rag_workflow()

    # =========================================================
    # Streaming（SSE）
    # =========================================================
    async def run_stream(self, req: ChatRequest) -> AsyncGenerator[dict, None]:
        """
        SSE 流式输出（工业级协议）

        输出顺序（典型）：
        1. retrieval_meta
        2. answer
        3. evidence（可选，解释型）
        """

        initial_state = {
            "query": req.query,
            "provider": req.provider,
            "context": req.context.model_dump() if req.context else None,

        }

        async for update in self.graph.astream(
                initial_state,
                stream_mode="updates",
        ):
            for node, payload in update.items():

                # -------------------------------
                # 1️⃣ Retrieval 阶段（解释型元信息）
                # -------------------------------
                if node == "retrieve":
                    yield {
                        "type": "retrieval_meta",
                        "confidence": payload.get("confidence"),
                        "confidence_reason": payload.get("confidence_reason"),
                        "chunk_count": len(payload.get("chunks", [])),
                    }

                # -------------------------------
                # 2️⃣ Generate 阶段（最终答案）
                # -------------------------------
                elif node == "post_llm":

                    # 2.1 主回答（必须）
                    if "answer" in payload:
                        yield {
                            "type": "answer",
                            "answer": payload.get("answer"),
                            "citations": payload.get("citations", []),
                        }

                    # 2.2 ⭐ 证据（可选能力）
                    # 只有当 graph 里真的生成了 evidence 才下发
                    if "evidence" in payload and payload["evidence"]:
                        yield {
                            "type": "evidence",
                            "evidence": payload["evidence"],
                        }

                # -------------------------------
                # 3️⃣ 兜底（调试 / 扩展）
                # -------------------------------
                else:
                    yield {
                        "type": "debug",
                        "node": node,
                        "data": payload,
                    }

    # =========================================================
    # Non-stream（一次性调用）
    # =========================================================
    async def run_once(self, req: ChatRequest) -> ChatResponse:
        """
        非流式版本（REST / 内部调用）
        """

        state = await self.graph.ainvoke(
            {
                "query": req.query,
                "provider": req.provider,
                "context": req.context,
            }
        )

        # -------------------------------
        # 文档（可选，主要给 debug / explain）
        # -------------------------------
        documents = []
        for d in state.get("docs") or []:
            documents.append(
                DocChunk(
                    id=d.get("id"),
                    title=d.get("title"),
                    content=d.get("content", ""),
                    score=d.get("score"),
                )
            )

        # -------------------------------
        # 引用（核心）
        # -------------------------------
        citations = []
        for c in state.get("citations") or []:
            citations.append(
                Citation(
                    answer_span=c.get("answer_span", ""),
                    chunk_id=c.get("chunk_id", ""),
                    doc_id=c.get("doc_id"),
                    reason=c.get("reason"),
                    start=c.get("start"),
                    end=c.get("end"),
                )
            )

        # -------------------------------
        # 最终返回（语义闭合）
        # -------------------------------
        return ChatResponse(
            answer=state.get("answer", ""),
            documents=documents,
            citations=citations,
            confidence=state.get("confidence"),
            confidence_reason=state.get("confidence_reason"),
        )
