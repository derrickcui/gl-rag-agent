from fastapi import APIRouter
from app.schemas.request import ExtractRequest
from app.agents.extract_agent import ExtractAgent

router = APIRouter(prefix="/agent", tags=["agent-extract"])


@router.post("/extract")
async def extract(req: ExtractRequest):
    agent = ExtractAgent()
    result = await agent.run(req)
    return result
