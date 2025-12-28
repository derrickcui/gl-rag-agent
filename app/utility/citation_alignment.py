# app/utility/citation_alignment.py

from typing import List, Dict, Any, Union
import difflib


def _fuzzy_find(answer: str, target: str, min_ratio=0.6):
    """
    在 answer 中模糊查找与 target 最接近的片段位置。
    使用 difflib.SequenceMatcher 做相似度计算。

    返回：(start, end) 或 (None, None)
    """

    if not answer or not target:
        return None, None

    target = target.strip()
    t_len = len(target)

    if t_len == 0:
        return None, None

    best_ratio = 0.0
    best_pos = None

    window = max(int(t_len * 1.2), 30)

    for i in range(0, len(answer)):
        chunk = answer[i : i + window]
        ratio = difflib.SequenceMatcher(None, chunk, target).ratio()

        if ratio > best_ratio:
            best_ratio = ratio
            best_pos = i

    if best_ratio < min_ratio or best_pos is None:
        return None, None

    # 再细调：锁定 target 长度区域
    start = best_pos
    end = min(start + t_len, len(answer))

    return start, end


def align_citations(
    answer: str,
    citations: List[Dict[str, Any]],
    chunks: Union[List[Dict[str, Any]], Dict[str, str]],
) -> List[Dict[str, Any]]:
    """
    为 citation 标注在 answer 中的字符位置：
    - 支持严格匹配 + 模糊匹配 fallback
    - 既可以传入 chunks list，也可以传 dict
    """

    aligned: List[Dict[str, Any]] = []

    for c in citations or []:
        span = (c.get("answer_span") or "").strip()

        start, end = None, None

        # ---------- 1) 尝试严格匹配 ----------
        if span:
            idx = answer.find(span)
            if idx != -1:
                start = idx
                end = idx + len(span)

        # ---------- 2) Fuzzy fallback ----------
        if start is None:
            start, end = _fuzzy_find(answer, span)

        new_item = dict(c)
        new_item["start"] = start
        new_item["end"] = end

        aligned.append(new_item)

    return aligned
