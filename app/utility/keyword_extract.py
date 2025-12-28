import re
from collections import Counter


def extract_keywords(
    text: str,
    max_words: int = 8,
    min_len: int = 4,
    max_len: int = 20
):
    """
    从 chunk 文本中抽取候选关键词短语，用于回答对齐。
    纯规则 + 频次算法，无需任何模型。

    :param text: chunk content
    :return: list[str]
    """

    if not text:
        return []

    # ✅ 清洗符号
    clean = re.sub(r"[^\u4e00-\u9fa5a-zA-Z0-9]", " ", text)
    words = clean.split()

    candidates = []

    for w in words:
        w = w.strip()

        ln = len(w)

        if ln < min_len or ln > max_len:
            continue

        candidates.append(w)

    if not candidates:
        return []

    counter = Counter(candidates)

    # 高频靠前
    top = [k for k, _ in counter.most_common(max_words)]

    return top
