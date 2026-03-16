"""Post-Extraction Service FastAPI application."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.config import load_service_config

logger = logging.getLogger(__name__)
_config = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config
    _config = load_service_config("post_extraction")
    logger.info("Post-extraction service starting")
    yield
    logger.info("Post-extraction service shutting down")


def create_app() -> FastAPI:
    app = FastAPI(title="OCR Pipeline - Post-Extraction Service", lifespan=lifespan)
    app.include_router(create_health_router("post_extraction"))
    return app
