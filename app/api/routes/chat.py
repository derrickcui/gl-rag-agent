from fastapi import APIRouter
from app.schemas.request import ChatRequest
from app.agents.rag_agent import RagAgent
from app.utility.stream import sse_stream

router = APIRouter(prefix="/agent", tags=["agent-chat"])


@router.post("/chat")
async def chat(req: ChatRequest):
    """
    RAG 问答接口，返回 SSE 流。
    前端直接 EventSource 监听即可。
    """
    agent = RagAgent()
    gen = agent.run_stream(req)
    return sse_stream(gen)
