# app/providers/base.py

from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseLLMClient(ABC):

    @abstractmethod
    async def chat(self, messages: List[Dict[str, Any]]) -> str:
        """
        对话补全
        """
        raise NotImplementedError

    @abstractmethod
    async def embed(self, texts: List[str]) -> List[List[float]]:
        """
        文本向量化
        """
        raise NotImplementedError
