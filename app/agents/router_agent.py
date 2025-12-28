from app.schemas.request import WorkflowRequest, ChatRequest, ExtractRequest
from app.schemas.response import WorkflowResponse
from app.agents.rag_agent import RagAgent
from app.agents.extract_agent import ExtractAgent
from app.prompts.router_prompt import classify_mode
from app.tools.llm_tool import LLMRouter


class RouterAgent:
    async def route(self, req: WorkflowRequest) -> WorkflowResponse:
        mode = req.mode

        if mode == "auto":
            # 简单示例：用一个小的 Router Prompt 做分类
            router = LLMRouter()
            mode = await classify_mode(router, req.query)  # 返回 "qa"/"summary"/"extract"

        if mode in ("qa", "summary"):
            agent = RagAgent()
            resp = await agent.run_once(
                ChatRequest(query=req.query, top_k=20, provider=req.provider)
            )
            return WorkflowResponse(mode=mode, result=resp.model_dump())

        if mode == "extract":
            agent = ExtractAgent()
            resp = await agent.run(
                ExtractRequest(query=req.query, top_k=50, provider=req.provider)
            )
            return WorkflowResponse(mode=mode, result=resp.model_dump())

        # fallback：当普通 chat 处理
        agent = RagAgent()
        resp = await agent.run_once(
            ChatRequest(query=req.query, top_k=20, provider=req.provider)
        )
        return WorkflowResponse(mode="qa", result=resp.model_dump())
