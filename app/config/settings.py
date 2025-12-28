from typing import Optional

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # 搜索服务地址（你的 search-engine 微服务）
    SEARCH_SERVICE_URL: str = "http://localhost:8080/search"
    SEARCH_DOC_API: str = "http://localhost:8080/doc"

    # 图谱服务（如果暂时没有，可以先不调用）
    GRAPH_SERVICE_URL: str = "http://localhost:8090/graph"

    # LLM Provider 默认选项
    LLM_PROVIDER: str = "aliyun"  # openai / ali / ollama
    OPENAI_API_KEY: str | None = None
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_MODEL: str = "gpt-4.1-mini"
    OPENAI_EMBED_MODEL: str = "text-embedding-3-large"

    # 阿里云千问（示意，具体看你现在项目里怎么配）
    ALI_DASHSCOPE_API_KEY: str = "sk-241f4595d8ec4ad6bc4d7b2f5cd73bfd"
    ALI_DASHSCOPE_MODEL: str = "qwen-plus"
    ALI_DASHSCOPE_EMBED_MODEL: str = "text-embedding-v4"

    # Embedding Service
    EMBEDDING_SERVICE_URL: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    EMBEDDING_MODEL: str = "text-embedding-v4"
    EMBEDDING_PROVIDER: str = "qwen"

    # Search Retrieval Service
    RETRIEVAL_SERVICE_URL: str = "http://localhost:8080/api/retrieval/search"

    OLLAMA_MODEL: str = "nomic-embed-text"
    OLLAMA_URL: str = "http://localhost:11434"

    APP_NAME: str = "Geelink AI Agent"
    VERSION: str = "1.0.0"
    DEBUG: Optional[bool] = None

    class Config:
        env_file = ".env"
        extra = "ignore"

settings = Settings()
