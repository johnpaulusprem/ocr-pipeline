"""FastAPI application factory."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Mounts all service routers under their respective prefixes.
    """
    app = FastAPI(
        title="Healthcare OCR Service",
        description="Multi-engine OCR with ABDM-compliant FHIR R4 conversion",
        version="1.0.0",
    )

    # CORS
    cors_origins = os.getenv("CORS_ALLOWED_ORIGINS", "*").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False if cors_origins == ["*"] else True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount service routers
    from ocr_service.api.services.ocr_service import router as ocr_router
    from ocr_service.api.services.fhir_service import router as fhir_router
    from ocr_service.api.services.embedding_service import router as embed_router
    from ocr_service.api.services.search_service import router as search_router

    app.include_router(ocr_router, prefix="/api/smart-ai/ocr")
    app.include_router(fhir_router, prefix="/api/smart-ai/fhir")
    app.include_router(embed_router, prefix="/api/smart-ai/embed")
    app.include_router(search_router, prefix="/api/smart-ai/search")

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    return app
