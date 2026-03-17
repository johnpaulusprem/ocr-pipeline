"""LightOnOCR GPU Service FastAPI application."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.config import load_service_config
from ocr_pipeline.lightonocr_gpu.consumer import create_lightonocr_engine

logger = logging.getLogger(__name__)
_config = None
_engine = None


async def _check_ready():
    return _engine is not None and _engine.is_loaded()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _engine
    _config = load_service_config("lightonocr_gpu")
    _engine = create_lightonocr_engine(_config)
    device = _config.get("device", "auto")
    try:
        _engine.load(device=device)
        mode = "REST API" if _config.get("api_url") else "local GPU"
        logger.info(f"LightOnOCR engine loaded ({mode})")
    except Exception as e:
        logger.error(f"LightOnOCR failed to load: {e}")
    yield
    if _engine and _engine.is_loaded():
        _engine.unload()
    logger.info("LightOnOCR GPU service shutting down")


def create_app() -> FastAPI:
    app = FastAPI(title="OCR Pipeline - LightOnOCR GPU Service", lifespan=lifespan)
    app.include_router(create_health_router("lightonocr_gpu", check_fn=_check_ready))
    return app
