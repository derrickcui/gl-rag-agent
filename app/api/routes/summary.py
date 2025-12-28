from fastapi import APIRouter
from app.schemas.request import SummaryRequest
from app.agents.rag_agent import RagAgent

router = APIRouter(prefix="/agent", tags=["agent-summary"])


@router.post("/summary")
async def summary(req: SummaryRequest):
    agent = RagAgent()
    result = await agent.run_once(req.to_chat_request(summarize=True))
    return result
