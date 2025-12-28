# app/tools/embedding_tool.py

from typing import Optional
from app.providers.factory import get_llm_provider


async def embed_texts(
    texts: list[str],
    provider: Optional[str] = None,
) -> list[list[float]]:
    """
    Generate embeddings for texts.

    :param texts: List of input texts.
    :param provider: Optional LLM provider name (aliyun/openai/ollama).
                     If None, it will default to settings.LLM_PROVIDER.
    :return: List of embeddings.
    """
    client = get_llm_provider(provider)
    return await client.embed(texts)


async def embed_text(
    text: str,
    provider: Optional[str] = None,
) -> list[float]:
    """
    Generate embedding for a single text.

    :param text: Input text.
    :param provider: Optional LLM provider name.
    :return: Embedding vector.
    """
    return (await embed_texts([text], provider=provider))[0]
