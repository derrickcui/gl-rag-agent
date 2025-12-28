# app/providers/factory.py

from app.config.settings import settings
from app.providers.aliyun_client import AliLLMClient
from app.providers.openai_client import OpenAILLMClient
from app.providers.ollama_client import OllamaClient
from app.providers.base import BaseLLMClient
from typing import Optional


def get_llm_provider(provider: Optional[str] = None) -> BaseLLMClient:
    p = (provider or settings.LLM_PROVIDER).lower()

    if p == "aliyun":
        return AliLLMClient()

    if p == "openai":
        return OpenAILLMClient()

    if p == "ollama":
        return OllamaClient()

    raise ValueError(f"Unsupported LLM provider: {p}")
