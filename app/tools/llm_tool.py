from typing import Optional, List, Dict, Any

from app.providers.factory import get_llm_provider
from app.config.log import logger

class LLMRouter:

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        provider: Optional[str] = None,
    ) -> str:
        """
        Chat completion using selected LLM provider.

        :param messages: Chat message list, following OpenAI format.
                         Example:
                         [{"role": "user", "content": "Hello"}]
        :param provider: Optional. LLM provider name (aliyun/openai/ollama).
                         If None, falls back to default settings.LLM_PROVIDER.
        :return: Generated assistant response text.
        """
        client = get_llm_provider(provider)

        # logger.info(f"search result:{messages}")
        return await client.chat(messages)
