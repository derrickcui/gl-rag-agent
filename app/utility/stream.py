import json
from typing import AsyncGenerator, Any

from fastapi.responses import StreamingResponse


def sse_stream(generator: AsyncGenerator[Any, None]) -> StreamingResponse:
    """
    把 async generator 包装成 SSE 响应。
    generator 每 yield 一条，前端就能收到一条。
    """

    async def event_stream():
        async for item in generator:
            # item 可以是 dict / str，都转成 JSON 一条发出去
            if isinstance(item, (dict, list)):
                data = json.dumps(item, ensure_ascii=False)
            else:
                data = str(item)
            yield f"data: {data}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
