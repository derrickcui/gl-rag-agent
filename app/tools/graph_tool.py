from typing import List, Dict, Any

import httpx

from app.config.settings import settings


async def upsert_relations(relations: List[Dict[str, Any]]) -> None:
    """
    向图谱服务写入关系。
    这里仅占位，你可以对接你自己的 NebulaGraph Service API。
    """
    async with httpx.AsyncClient(timeout=30.0) as client:
        # 假设 graph-service 暴露 /relations 接口
        await client.post(f"{settings.GRAPH_SERVICE_URL}/relations", json=relations)
