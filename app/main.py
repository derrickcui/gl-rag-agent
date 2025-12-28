import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import chat, summary, extract, workflow
from app.config.log import logger
from app.config.settings import Settings

settings = Settings()

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 应用生命周期管理器 (推荐的现代做法)。
    负责在应用启动前后的资源初始化和清理。
    """
    # --- 启动事件 (Startup) ---
    logger.info("========================================")
    logger.info(f"🚀 Starting {settings.APP_NAME} (v{settings.VERSION})")
    logger.info(f"✅ Debug mode: {settings.DEBUG}")
    logger.info(f"✅ Log Level: {logging.getLevelName(logger.level)}")
    logger.info("========================================")

    # 可以在这里初始化数据库连接池、Celery Worker 状态等。

    yield  # <-- 应用运行阶段

    # --- 关闭事件 (Shutdown) ---
    logger.info(f"👋 Shutting down {settings.APP_NAME}...")
    # 在这里执行清理操作，例如：
    # - 关闭数据库连接池
    # - 停止后台线程或任务
    logger.info("Cleanup complete.")

def create_app() -> FastAPI:
    app = FastAPI(
            title=settings.APP_NAME,
            version=settings.VERSION,
            debug=settings.DEBUG,
            lifespan=lifespan,  # 正确传入 lifespan
            # 可以在这里添加 openapi_url=None 来禁用 OpenAPI 文档，如果不需要的话
            # openapi_url="/openapi.json" if Config.DEBUG else None
    )

    # CORS，可按需调整
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册路由
    app.include_router(chat.router)
    app.include_router(summary.router)
    app.include_router(extract.router)
    app.include_router(workflow.router)

    return app


app = create_app()
