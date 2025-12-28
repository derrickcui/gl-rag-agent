# app/utility/citation_llm_alignment.py

import json
from typing import List, Dict, Any, Optional

from app.tools.llm_tool import LLMRouter
from app.config.log import logger


ALIGN_SYSTEM_PROMPT = """
你是一个文本对齐助手。

给定：
1）answer：一段完整的回答文本
2）citations：若干条引用，每条表示 answer 中某个事实的来源

任务：
- 对于每条 citation，在 answer 中找出“语义最接近”的连续文本片段
- 该片段可以是同义改写后的表达，不要求与 answer_span 逐字一致
- 返回该片段在 answer 中的 start 和 end（0-based 字符索引）
- 如果 answer 中无法找到明确、连续、可定位的表达，返回 null

严格要求：
- 不要修改 answer 原文
- start/end 必须是 answer 的子串索引
- 宁可返回 null，也不要猜测
- 只返回 JSON，不要任何解释说明

返回格式示例：
[
  {"id": 0, "start": 10, "end": 25},
  {"id": 1, "start": null, "end": null}
]
""".strip()


async def llm_align_citations(
    answer: str,
    citations: List[Dict[str, Any]],
    provider: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    使用 LLM 做 citation 的语义级对齐（self-correct）

    - 成功：回填 start / end
    - 失败：静默降级，交给 rule/fuzzy alignment
    """

    if not answer or not citations:
        return citations

    router = LLMRouter()

    payload = {
        "answer": answer,
        "citations": [
            {
                "id": idx,
                "answer_span": c.get("answer_span", "")
            }
            for idx, c in enumerate(citations)
        ],
    }

    try:
        raw = await router.chat(
            provider=provider,
            messages=[
                {"role": "system", "content": ALIGN_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": json.dumps(payload, ensure_ascii=False),
                },
            ],
        )

        aligned = json.loads(raw)

    except Exception as e:
        logger.warning(
            "LLM citation alignment failed, fallback to rule-based",
            exc_info=True,   # ✅ 正确打印异常
        )
        return citations

    # 回填 start / end
    for item in aligned:
        idx = item.get("id")
        if idx is None or idx >= len(citations):
            continue

        citations[idx]["start"] = item.get("start")
        citations[idx]["end"] = item.get("end")

    return citations
