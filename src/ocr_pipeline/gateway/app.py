"""FastAPI Gateway API for document upload and job status polling."""

import logging
import uuid
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.models import JobMessage

from .db import document_hash

logger = logging.getLogger(__name__)

# Module-level dependencies — mock-friendly for testing
_redis_client = None
_s3_client = None
_db = None
_config: dict = {}


def get_redis_client():
    return _redis_client


def get_s3_client():
    return _s3_client


def get_db():
    return _db


def get_config():
    return _config


def create_app() -> FastAPI:
    """Create and configure the Gateway FastAPI application."""
    app = FastAPI(title="OCR Pipeline Gateway")

    # Health endpoint
    health_router = create_health_router("gateway")
    app.include_router(health_router)

    @app.post("/api/v1/documents", status_code=202)
    async def upload_document(file: UploadFile = File(...)):
        """Upload a document for OCR processing."""
        content = await file.read()

        # Check file size limit from config
        config = get_config()
        max_size_mb = config.get("max_upload_size_mb", 50) if config else 50
        if len(content) > max_size_mb * 1024 * 1024:
            raise HTTPException(
                status_code=413,
                detail=f"File too large: {len(content) / (1024*1024):.1f}MB exceeds limit of {max_size_mb}MB"
            )

        doc_hash = document_hash(content)

        db = get_db()

        # Dedup check
        existing = db.check_dedup(doc_hash)
        if existing:
            return JSONResponse(
                status_code=200,
                content={
                    "job_id": existing["job_id"],
                    "status": "completed",
                    "result_s3_key": existing["result_s3_key"],
                    "message": "Document already processed (duplicate detected)",
                },
            )

        # Generate job ID
        job_id = str(uuid.uuid4())

        # Upload to S3
        s3_prefix = config.get("s3_key_prefix", "jobs")
        filename = file.filename or "document"
        s3_key = f"{s3_prefix}/{job_id}/raw/{filename}"

        s3 = get_s3_client()
        s3.upload_bytes(content, s3_key)

        # Record in DB
        db.create_job(job_id, doc_hash, s3_key)

        # Determine file type from filename
        file_type = "pdf" if filename.lower().endswith(".pdf") else "image"

        # Publish to Redis stream
        redis = get_redis_client()
        message = JobMessage(
            job_id=job_id,
            s3_key=s3_key,
            file_type=file_type,
        )
        publish_stream = config.get("streams", {}).get("publish", ["jobs:incoming"])[0] if config else "jobs:incoming"
        await redis.publish(publish_stream, message)

        return JSONResponse(
            status_code=202,
            content={
                "job_id": job_id,
                "status": "processing",
            },
        )

    @app.get("/api/v1/jobs/{job_id}")
    async def get_job_status(job_id: str):
        """Poll job status by job ID."""
        db = get_db()
        job = db.get_job(job_id)
        if job is None:
            return JSONResponse(
                status_code=404,
                content={"detail": "Job not found"},
            )
        return JSONResponse(status_code=200, content=job)

    return app
