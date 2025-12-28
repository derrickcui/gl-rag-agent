from contextvars import ContextVar

# 检索整体置信度：HIGH / LOW
rag_confidence: ContextVar[str] = ContextVar(
    "rag_confidence",
    default="LOW"
)

# ⭐ 新增：置信度原因（给 debug / prompt / UI 用）
rag_confidence_reason: ContextVar[str] = ContextVar(
    "rag_confidence_reason",
    default="UNKNOWN"
)
