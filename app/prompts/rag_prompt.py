from typing import List, Dict, Any, Optional
from app.context.rag_context import (
    rag_confidence,
    rag_confidence_reason,
)


def build_rag_messages(
    query: str,
    docs: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
    confidence: Optional[str] = None,
    reason: Optional[str] = None,
) -> List[Dict[str, str]]:
    """
    构造通用 RAG Prompt（中文，领域无关，协议级）

    强制输出 JSON：
    - conclusion
    - key_points
    - citations
    """

    if confidence is None:
        confidence = rag_confidence.get()

    if reason is None:
        reason = rag_confidence_reason.get()

    # --------------------------------------------------
    # 上下文块（纯事实输入）
    # --------------------------------------------------
    context_blocks = []
    for idx, ch in enumerate(chunks, start=1):
        chunk_id = ch.get("chunk_id") or ch.get("id") or f"chunk_{idx}"
        doc_id = ch.get("document_id") or ch.get("doc_id")
        parent_id = ch.get("parent_id")
        title = ch.get("title") or ch.get("doc_title") or ""
        content = ch.get("content") or ch.get("chunk_content") or ""

        context_blocks.append(
            f"[CHUNK {idx}]\n"
            f"CHUNK_ID: {chunk_id}\n"
            f"DOC_ID: {doc_id}\n"
            f"PARENT_ID: {parent_id}\n"
            f"TITLE: {title}\n"
            f"CONTENT:\n{content.strip()}\n"
        )

    # --------------------------------------------------
    # System Prompt（只定义“协议”，不定义“身份”）
    # --------------------------------------------------
    system_prompt = f"""
                        你将根据提供的【上下文片段】生成回答。
                    
                        ====================
                        【绝对约束】
                        ====================
                        1. 你只能使用上下文中**明确出现**的信息作为事实依据。
                        2. 不允许引入上下文之外的事实、不允许补充背景知识。
                        3. 所有结论都必须能在上下文中找到**直接对应的原文证据**。
                        4. 输出内容必须是**合法 JSON**，且必须严格符合下面的结构。
                        5. 除 JSON 外，不允许输出任何解释、说明或多余文本。
                    
                        ====================
                        【输出 JSON 结构】
                        ====================
                        {{
                          "conclusion": string,
                          "key_points": string[],
                          "citations": [
                            {{
                              "claim": string,
                              "chunk_id": string,
                              "doc_id": string | null,
                              "parent_id": string | null,
                              "reason": string
                            }}
                          ]
                        }}
                    
                        ====================
                        【字段语义规则（重要）】
                        ====================
                    
                        - conclusion：
                          - 用一句话回答问题。
                          - 可以对上下文信息进行**简要概括**，
                            但不得引入新事实。
                    
                        - key_points：
                          - 是对上下文事实的**总结性要点**，
                            允许改变原文表述方式。
                          - 不要求逐字出现在上下文中，
                            但每一条都必须能被上下文中的原文句子直接支持。
                          - 不要直接复制上下文原句。
                    
                        - citations：
                          - 每一条 citation 只能支持一个事实要点。
                          - claim **必须是上下文中的原文句子**（逐字引用）。
                          - claim 用于作为证据锚点，不要求与 key_points 文案一致。
                          - reason 用于解释为什么该原文能够支持对应的要点。
                    
                        ====================
                        【一致性要求】
                        ====================
                        - key_points 与 citations.claim 在语义上必须一致。
                        - 不允许 key_points 中出现 citations 无法支持的内容。
                        """.strip()

    # --------------------------------------------------
    # 明确的信息不足兜底（结构化失败）
    # --------------------------------------------------
    if confidence != "HIGH" and reason in (
        "REWRITE_FALLBACK",
        "TOO_FEW_CHUNKS",
        "UNKNOWN",
    ):
        system_prompt += """
                            
                            ====================
                            【信息不足】
                            ====================
                            当前上下文不足以支持可靠回答。
                            
                            你必须且只能返回以下 JSON：
                            
                            {
                              "conclusion": "未在提供的数据中找到相关信息",
                              "key_points": [],
                              "citations": []
                            }
                            """.strip()

    # --------------------------------------------------
    # User Prompt
    # --------------------------------------------------
    user_prompt = (
        f"问题：\n{query}\n\n"
        "上下文片段如下：\n\n"
        + "\n\n".join(context_blocks)
        + "\n\n"
        "请严格按照上述规则生成 JSON 结果。"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
