# app/providers/ollama_client.py

from typing import List, Dict, Any
import httpx

from app.providers.base import BaseLLMClient
from app.config.settings import settings


class OllamaClient(BaseLLMClient):

    def __init__(self):
        self.model = settings.OLLAMA_MODEL
        self.base_url = settings.OLLAMA_URL

    async def chat(self, messages: List[Dict[str, Any]]) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
        }

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                f"{self.base_url}/api/chat",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()

        return data["message"]["content"]

    async def embed(self, texts: List[str]) -> List[List[float]]:
        vectors = []

        async with httpx.AsyncClient(timeout=60) as client:
            for text in texts:
                payload = {
                    "model": self.model,
                    "prompt": text,
                }
                resp = await client.post(
                    f"{self.base_url}/api/embeddings",
                    json=payload,
                )
                resp.raise_for_status()
                data = resp.json()
                vectors.append(data["embedding"])

        return vectors
