"""Surya GPU Service FastAPI application."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.config import load_service_config
from ocr_pipeline.surya_gpu.consumer import create_surya_engine

logger = logging.getLogger(__name__)
_config = None
_engine = None


async def _check_ready():
    return _engine is not None and _engine.is_initialized


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _engine
    _config = load_service_config("surya_gpu")
    _engine = create_surya_engine(_config)
    success = _engine.initialize()
    if success:
        mode = "REST API" if _config.get("api_url") else "local GPU"
        logger.info(f"Surya engine initialized ({mode})")
    else:
        logger.error("Surya engine failed to initialize")
    yield
    if _engine and hasattr(_engine, 'cleanup'):
        _engine.cleanup()
    logger.info("Surya GPU service shutting down")


def create_app() -> FastAPI:
    app = FastAPI(title="OCR Pipeline - Surya GPU Service", lifespan=lifespan)
    app.include_router(create_health_router("surya_gpu", check_fn=_check_ready))
    return app
