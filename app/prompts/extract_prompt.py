from typing import List, Dict, Any


def build_extract_messages(query: str, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    从文档中抽取 business glossary / 实体。
    输出要求 JSON 数组，便于程序 parse。
    """
    context_parts = []
    for i, d in enumerate(docs[:10], start=1):
        context_parts.append(f"[文档{i}] 标题：{d.get('title')}\n内容：{d.get('content')}\n")

    context = "\n\n".join(context_parts)

    system_prompt = (
        "你是一个术语抽取助手，需要从给定的政策/业务文本中抽取 business glossary。\n"
        "请输出 JSON 数组，每一项包含：term, definition, source_id 三个字段。\n"
        "注意：只输出 JSON，不要有多余说明。\n"
    )

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"抽取与“{query}”相关的术语。\n\n以下是文档：\n{context}",
        },
    ]
