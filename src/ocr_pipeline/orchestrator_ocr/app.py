"""Combined Orchestrator + Surya + LightOnOCR pod — runs all three consumers in one process.

Streams:
  Orchestrator: jobs:validated, jobs:layout:results, jobs:ocr:results
                → jobs:layout, jobs:ocr:surya, jobs:ocr:lightonocr, jobs:merge:complete
  Surya:        jobs:layout, jobs:ocr:surya → jobs:layout:results, jobs:ocr:results
  LightOnOCR:   jobs:ocr:lightonocr → jobs:ocr:results

Both Surya and LightOnOCR run as REST API clients (no local GPU).
"""
import asyncio
import logging
import os
from contextlib import asynccontextmanager

import boto3
import redis.asyncio as aioredis
from fastapi import FastAPI

from ocr_pipeline.shared.config import load_service_config
from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.orchestrator.consumer import OrchestratorConsumer
from ocr_pipeline.surya_gpu.consumer import SuryaGPUConsumer, create_surya_engine
from ocr_pipeline.lightonocr_gpu.consumer import LightOnOCRConsumer, create_lightonocr_engine

logger = logging.getLogger(__name__)
_tasks = []
_surya_ok = False
_lightonocr_ok = False


async def _check_ready():
    return _surya_ok


async def _run_consumer(name: str, coro):
    logger.info(f"[{name}] consumer started")
    try:
        await coro
    except asyncio.CancelledError:
        logger.info(f"[{name}] consumer stopped")
    except Exception as e:
        logger.error(f"[{name}] consumer crashed: {type(e).__name__}: {e}", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _tasks, _surya_ok, _lightonocr_ok

    orch_config = load_service_config("orchestrator")
    surya_config = load_service_config("surya_gpu")
    lightonocr_config = load_service_config("lightonocr_gpu")

    redis_url = orch_config.get("redis_url", "redis://localhost:6379")
    raw_redis = aioredis.from_url(redis_url, decode_responses=False)
    redis_client = RedisStreamClient(raw_redis)

    s3_endpoint = orch_config.get("s3_endpoint")
    bucket = orch_config.get("s3_bucket", "ocr-pipeline")
    s3_kwargs = {
        "region_name": os.environ.get("AWS_DEFAULT_REGION", "us-east-1"),
    }
    if s3_endpoint:
        s3_kwargs["endpoint_url"] = s3_endpoint
    aws_key = os.environ.get("AWS_ACCESS_KEY_ID")
    aws_secret = os.environ.get("AWS_SECRET_ACCESS_KEY")
    if aws_key:
        s3_kwargs["aws_access_key_id"] = aws_key
        s3_kwargs["aws_secret_access_key"] = aws_secret
    s3_boto = boto3.client("s3", **s3_kwargs)
    s3 = S3Client(s3_boto, bucket)

    # Orchestrator
    orch_consumer = OrchestratorConsumer(redis_client, raw_redis, s3, orch_config)

    # Surya engine (REST API)
    logger.info("Initializing Surya engine...")
    surya_engine = create_surya_engine(surya_config)
    _surya_ok = surya_engine.initialize()
    surya_consumer = SuryaGPUConsumer(redis_client, s3, surya_engine, surya_config) if _surya_ok else None

    # LightOnOCR engine (REST API)
    lightonocr_consumer = None
    lightonocr_api_url = os.environ.get("LIGHTONOCR_API_URL", lightonocr_config.get("api_url"))
    if lightonocr_api_url:
        logger.info("Initializing LightOnOCR engine...")
        lightonocr_engine = create_lightonocr_engine(lightonocr_config)
        lightonocr_engine.load()
        lightonocr_consumer = LightOnOCRConsumer(redis_client, s3, lightonocr_engine, lightonocr_config)
        _lightonocr_ok = True

    surya_mode = "REST API" if (os.environ.get("SURYA_API_URL") or surya_config.get("api_url")) else ("GPU" if _surya_ok else "DISABLED")
    lightonocr_mode = "REST API" if lightonocr_api_url else "DISABLED"

    logger.info("=" * 50)
    logger.info("Orchestrator+OCR pod starting")
    logger.info(f"  Redis: {redis_url}")
    logger.info(f"  S3: {s3_endpoint or 'AWS S3'} / bucket={bucket}")
    logger.info(f"  Surya: {surya_mode}")
    logger.info(f"  LightOnOCR: {lightonocr_mode}")
    logger.info("=" * 50)

    _tasks = [
        asyncio.create_task(_run_consumer("Orchestrator", orch_consumer.run())),
    ]
    if surya_consumer:
        _tasks.append(asyncio.create_task(_run_consumer("Surya", surya_consumer.run())))
    if lightonocr_consumer:
        _tasks.append(asyncio.create_task(_run_consumer("LightOnOCR", lightonocr_consumer.run())))

    yield

    for t in _tasks:
        t.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    if hasattr(surya_engine, "cleanup"):
        surya_engine.cleanup()
    await raw_redis.aclose()
    logger.info("Orchestrator+OCR pod stopped")


def create_app() -> FastAPI:
    app = FastAPI(title="OCR Pipeline - Orchestrator+OCR", lifespan=lifespan)
    app.include_router(create_health_router("orchestrator-ocr", check_fn=_check_ready))
    return app
