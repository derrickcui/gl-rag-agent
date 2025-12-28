from fastapi import APIRouter
from app.schemas.request import WorkflowRequest
from app.agents.router_agent import RouterAgent

router = APIRouter(prefix="/agent", tags=["agent-workflow"])


@router.post("/workflow")
async def workflow(req: WorkflowRequest):
    """
    简单版：现在先调用 RouterAgent + RAG，
    后面你可以扩展为多种 workflow。
    """
    agent = RouterAgent()
    return await agent.route(req)
