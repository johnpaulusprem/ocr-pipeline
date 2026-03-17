"""Combined Prep + Validator pod — runs both consumers in one process.

Streams:
  Prep:      jobs:incoming → jobs:prepped
  Validator: jobs:prepped  → jobs:validated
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
from ocr_pipeline.prep.consumer import PrepConsumer
from ocr_pipeline.validator.consumer import ValidatorConsumer
from ocr_pipeline.validator.medical import MedicalValidator

logger = logging.getLogger(__name__)
_tasks = []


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
    global _tasks
    prep_config = load_service_config("prep")
    val_config = load_service_config("validator")

    redis_url = prep_config.get("redis_url", "redis://localhost:6379")
    raw_redis = aioredis.from_url(redis_url, decode_responses=False)
    redis_client = RedisStreamClient(raw_redis)

    s3_endpoint = prep_config.get("s3_endpoint")
    bucket = prep_config.get("s3_bucket", "ocr-pipeline")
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

    prep_consumer = PrepConsumer(redis_client, raw_redis, s3, prep_config)
    validator = MedicalValidator(val_config)
    val_consumer = ValidatorConsumer(redis_client, s3, validator, val_config)

    logger.info("=" * 50)
    logger.info("Prep+Validator pod starting")
    logger.info(f"  Redis: {redis_url}")
    logger.info(f"  S3: {s3_endpoint or 'AWS S3'} / bucket={bucket}")
    logger.info("=" * 50)

    _tasks = [
        asyncio.create_task(_run_consumer("Prep", prep_consumer.run())),
        asyncio.create_task(_run_consumer("Validator", val_consumer.run())),
    ]
    yield
    for t in _tasks:
        t.cancel()
    await asyncio.gather(*_tasks, return_exceptions=True)
    await raw_redis.aclose()
    logger.info("Prep+Validator pod stopped")


def create_app() -> FastAPI:
    app = FastAPI(title="OCR Pipeline - Prep+Validator", lifespan=lifespan)
    app.include_router(create_health_router("prep-validator"))
    return app
