"""FastAPI Gateway API for document upload and job status polling.

When run as a standalone pod, the lifespan wires up Redis, S3, DB and
starts the GatewayConsumer (jobs:done → DB status updates).
Dependencies can also be injected at module level for testing or run_full_local.py.
"""

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager

import boto3
import redis.asyncio as aioredis
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.models import JobMessage

from .db import JobDB, document_hash

logger = logging.getLogger(__name__)

# Module-level dependencies — mock-friendly for testing
_redis_client = None
_s3_client = None
_db = None
_config: dict = {}
_consumer_task = None


def get_redis_client():
    return _redis_client


def get_s3_client():
    return _s3_client


def get_db():
    return _db


def get_config():
    return _config


async def _run_consumer(name, coro):
    logger.info(f"[{name}] consumer started")
    try:
        await coro
    except asyncio.CancelledError:
        logger.info(f"[{name}] consumer stopped")
    except Exception as e:
        logger.error(f"[{name}] consumer crashed: {type(e).__name__}: {e}", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Wire up dependencies and start GatewayConsumer if not already injected."""
    global _redis_client, _s3_client, _db, _config, _consumer_task

    # Only auto-wire if dependencies weren't injected (e.g. by run_full_local.py)
    if _redis_client is None:
        from ocr_pipeline.shared.config import load_service_config
        from ocr_pipeline.shared.redis_streams import RedisStreamClient
        from ocr_pipeline.shared.s3_client import S3Client

        _config = load_service_config("gateway")
        redis_url = _config.get("redis_url", "redis://localhost:6379")
        raw_redis = aioredis.from_url(redis_url, decode_responses=False)
        _redis_client = RedisStreamClient(raw_redis)

        s3_endpoint = _config.get("s3_endpoint")
        bucket = _config.get("s3_bucket", "ocr-pipeline")
        s3_kwargs = {"region_name": os.environ.get("AWS_DEFAULT_REGION", "us-east-1")}
        if s3_endpoint:
            s3_kwargs["endpoint_url"] = s3_endpoint
        aws_key = os.environ.get("AWS_ACCESS_KEY_ID")
        if aws_key:
            s3_kwargs["aws_access_key_id"] = aws_key
            s3_kwargs["aws_secret_access_key"] = os.environ.get("AWS_SECRET_ACCESS_KEY")
        _s3_client = S3Client(boto3.client("s3", **s3_kwargs), bucket)

        db_url = _config.get("db_url", "postgresql://localhost/ocr_pipeline")
        _db = JobDB(db_url)

        logger.info(f"Gateway auto-wired: redis={redis_url}, s3={s3_endpoint or 'AWS'}, db={db_url}")

    # Start GatewayConsumer
    from .consumer import GatewayConsumer
    consumer = GatewayConsumer(_redis_client, _db, _config)
    _consumer_task = asyncio.create_task(_run_consumer("GatewayConsumer", consumer.run()))

    yield

    if _consumer_task:
        _consumer_task.cancel()
        await asyncio.gather(_consumer_task, return_exceptions=True)
    logger.info("Gateway stopped")


def create_app() -> FastAPI:
    """Create and configure the Gateway FastAPI application."""
    app = FastAPI(title="OCR Pipeline Gateway", lifespan=lifespan)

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
