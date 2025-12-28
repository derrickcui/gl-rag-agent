# app/providers/openai_client.py

from typing import List, Dict, Any
import httpx

from app.providers.base import BaseLLMClient
from app.config.settings import settings


class OpenAILLMClient(BaseLLMClient):

    def __init__(self):
        self.api_key = settings.OPENAI_API_KEY
        self.model = settings.OPENAI_MODEL
        self.embedding_model = settings.OPENAI_EMBED_MODEL
        self.base_url = "https://api.openai.com/v1"

    async def chat(self, messages: List[Dict[str, Any]]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
        }

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()

        return data["choices"][0]["message"]["content"]

    async def embed(self, texts: List[str]) -> List[List[float]]:
        payload = {
            "model": self.embedding_model,
            "input": texts,
        }

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{self.base_url}/embeddings",
                json=payload,
                headers=self._headers()
            )
            resp.raise_for_status()
            data = resp.json()

        return [d["embedding"] for d in data["data"]]

    def _headers(self):
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
