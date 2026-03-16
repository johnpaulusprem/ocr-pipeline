"""Tests for the FastAPI app factory."""
from pathlib import Path


def test_app_factory_module_exists():
    """api/app.py must exist inside ocr_service package."""
    path = Path(__file__).parent.parent / "src" / "ocr_service" / "api" / "app.py"
    assert path.exists()


def test_create_app_importable():
    """create_app must be importable."""
    from ocr_service.api.app import create_app
    assert callable(create_app)


def test_create_app_returns_fastapi():
    """create_app must return a FastAPI instance."""
    from fastapi import FastAPI
    from ocr_service.api.app import create_app

    app = create_app()
    assert isinstance(app, FastAPI)


def test_app_has_health_endpoint():
    """App must have a /health endpoint."""
    from fastapi.testclient import TestClient
    from ocr_service.api.app import create_app

    app = create_app()
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_app_mounts_ocr_router():
    """App must have routes under /api/smart-ai/ocr."""
    from ocr_service.api.app import create_app

    app = create_app()
    paths = [route.path for route in app.routes]
    assert any("/api/smart-ai/ocr" in p for p in paths)


def test_all_service_routers_mounted():
    """All four service routers must be mounted."""
    from fastapi.testclient import TestClient
    from ocr_service.api.app import create_app

    app = create_app()
    client = TestClient(app)

    # OCR health
    r = client.get("/api/smart-ai/ocr/health")
    assert r.status_code == 200

    # FHIR health
    r = client.get("/api/smart-ai/fhir/health")
    assert r.status_code == 200

    # Embed health
    r = client.get("/api/smart-ai/embed/health")
    assert r.status_code == 200
