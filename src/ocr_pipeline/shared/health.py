"""Shared health check endpoint factory for all services."""
from fastapi import APIRouter
from fastapi.responses import JSONResponse


def create_health_router(service_name: str, check_fn=None):
    router = APIRouter()

    @router.get("/health")
    async def health():
        healthy = True
        if check_fn:
            healthy = await check_fn()
        status_code = 200 if healthy else 503
        return JSONResponse(
            content={"service": service_name, "status": "healthy" if healthy else "unhealthy"},
            status_code=status_code,
        )

    return router
