import json
from typing import List

from app.graph.workflows import build_extract_workflow
from app.schemas.request import ExtractRequest
from app.schemas.response import ExtractResponse, ExtractItem


class ExtractAgent:
    def __init__(self):
        self.graph = build_extract_workflow()

    async def run(self, req: ExtractRequest) -> ExtractResponse:
        state = await self.graph.ainvoke(
            {
                "query": req.query,
                "provider": req.provider,
                "top_k": req.top_k,
            }
        )
        raw_answer = state.get("raw_answer", "")

        # 这里假设 LLM 输出 JSON 数组；如果不是，你可以根据实际 prompt 调整
        items: List[ExtractItem] = []
        try:
            data = json.loads(raw_answer)
            if isinstance(data, list):
                for x in data:
                    items.append(
                        ExtractItem(
                            term=x.get("term"),
                            definition=x.get("definition"),
                            source_id=x.get("source_id"),
                        )
                    )
        except Exception:
            # 解析失败时先返回空列表 + 原始答案，便于调试
            pass

        return ExtractResponse(items=items, raw_answer=raw_answer)
