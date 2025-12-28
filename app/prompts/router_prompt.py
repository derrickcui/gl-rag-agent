from app.tools.llm_tool import LLMRouter


async def classify_mode(router: LLMRouter, query: str) -> str:
    """
    简单用 LLM 判断当前 query 更像 QA / summary / extract。
    返回: "qa" / "summary" / "extract"
    """
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个路由分类器，负责判断用户的意图。\n"
                "如果用户是在提问、咨询某个问题，返回 qa。\n"
                "如果用户在要求“总结、概括、摘要”，返回 summary。\n"
                "如果用户在要求“抽取术语、抽取实体、抽取关系等结构化信息”，返回 extract。\n"
                "只返回一个单词：qa / summary / extract。"
            ),
        },
        {"role": "user", "content": query},
    ]

    mode = await router.chat(messages=messages, provider=None)
    mode = mode.strip().lower()
    if "extract" in mode:
        return "extract"
    if "summary" in mode or "摘要" in mode or "总结" in mode:
        return "summary"
    return "qa"
