"""Prep Service FastAPI application."""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.config import load_service_config

logger = logging.getLogger(__name__)
_config = None
_consumer = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _consumer
    _config = load_service_config("prep")
    logger.info("Prep service starting")
    # Consumer initialization deferred to integration
    yield
    logger.info("Prep service shutting down")


def create_app() -> FastAPI:
    app = FastAPI(title="OCR Pipeline - Prep Service", lifespan=lifespan)
    app.include_router(create_health_router("prep"))
    return app
