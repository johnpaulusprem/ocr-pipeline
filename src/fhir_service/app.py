"""FHIR Conversion Service FastAPI application."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.config import load_service_config

logger = logging.getLogger(__name__)
_config = None
_classifier = None


async def _check_ready():
    return _classifier is not None and _classifier.is_loaded()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _classifier
    _config = load_service_config("fhir_service")
    logger.info("FHIR service starting")
    from fhir_service.classifier import HITypeClassifier
    classification_config = _config.get("classification", {})
    _classifier = HITypeClassifier(config=classification_config)
    try:
        _classifier.load()
        logger.info("BioLORD classifier loaded")
    except Exception as e:
        logger.error(f"Failed to load classifier: {e}")
    yield
    logger.info("FHIR service shutting down")


def create_app() -> FastAPI:
    app = FastAPI(title="OCR Pipeline - FHIR Conversion Service", lifespan=lifespan)
    app.include_router(create_health_router("fhir_service", check_fn=_check_ready))
    return app
