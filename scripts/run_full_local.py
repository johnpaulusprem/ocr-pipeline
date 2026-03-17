"""Full local pipeline — runs all services in one process.
Gateway + Prep + Validator + Orchestrator + Surya + LightOnOCR + FHIR + Gateway Consumer

Both Surya and LightOnOCR support two modes:
  - Local GPU: loads models directly (requires GPU/MPS + correct transformers version)
  - REST API: calls external endpoints (set api_url in config/services.yaml)
"""
import asyncio
import logging
import os
import sys

import boto3
import redis.asyncio as aioredis
import uvicorn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from ocr_pipeline.shared.config import load_service_config
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.gateway import app as gateway_module
from ocr_pipeline.gateway.db import JobDB
from ocr_pipeline.gateway.consumer import GatewayConsumer
from ocr_pipeline.prep.consumer import PrepConsumer
from ocr_pipeline.validator.consumer import ValidatorConsumer
from ocr_pipeline.validator.medical import MedicalValidator
from ocr_pipeline.orchestrator.consumer import OrchestratorConsumer
from ocr_pipeline.surya_gpu.consumer import SuryaGPUConsumer, create_surya_engine
from ocr_pipeline.lightonocr_gpu.consumer import LightOnOCRConsumer, create_lightonocr_engine
from fhir_service.consumer import FHIRConsumer
from fhir_service.classifier import HITypeClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)-30s %(levelname)s %(message)s")
logger = logging.getLogger("run_full_local")

S3_ENDPOINT = os.environ.get("S3_ENDPOINT", "http://localhost:9000")
AWS_KEY = os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin")
AWS_SECRET = os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin")


def make_s3_client(bucket: str) -> S3Client:
    s3_boto = boto3.client(
        "s3", endpoint_url=S3_ENDPOINT,
        aws_access_key_id=AWS_KEY, aws_secret_access_key=AWS_SECRET,
        region_name="us-east-1",
    )
    return S3Client(s3_boto, bucket)


async def run_consumer(name: str, coro):
    logger.info(f"[{name}] consumer started")
    try:
        await coro
    except asyncio.CancelledError:
        logger.info(f"[{name}] consumer stopped")
    except Exception as e:
        logger.error(f"[{name}] consumer crashed: {type(e).__name__}: {e}", exc_info=True)


def main():
    # Load configs
    gw_config = load_service_config("gateway")
    prep_config = load_service_config("prep")
    val_config = load_service_config("validator")
    orch_config = load_service_config("orchestrator")
    surya_config = load_service_config("surya_gpu")
    lightonocr_config = load_service_config("lightonocr_gpu")
    fhir_config = load_service_config("fhir_service")

    redis_url = gw_config.get("redis_url", "redis://localhost:6379")
    bucket = gw_config.get("s3_bucket", "ocr-pipeline")

    # Shared async Redis
    async_redis = aioredis.from_url(redis_url, decode_responses=False)
    redis_client = RedisStreamClient(async_redis)

    # S3 (MinIO)
    s3 = make_s3_client(bucket)

    # DB
    db_url = gw_config.get("db_url", "postgresql://localhost/ocr_pipeline")
    db = JobDB(db_url)

    # Wire Gateway
    gateway_module._redis_client = redis_client
    gateway_module._s3_client = s3
    gateway_module._db = db
    gateway_module._config = gw_config
    app = gateway_module.create_app()

    # Create consumers
    gw_consumer = GatewayConsumer(redis_client, db, gw_config)
    prep_consumer = PrepConsumer(redis_client, async_redis, s3, prep_config)
    validator = MedicalValidator(val_config)
    val_consumer = ValidatorConsumer(redis_client, s3, validator, val_config)
    orch_consumer = OrchestratorConsumer(redis_client, async_redis, s3, orch_config)

    # Surya engine (local GPU/MPS or REST API)
    logger.info("Initializing Surya OCR engine...")
    surya_engine = create_surya_engine(surya_config)
    surya_ok = surya_engine.initialize()
    surya_consumer = SuryaGPUConsumer(redis_client, s3, surya_engine, surya_config) if surya_ok else None

    # LightOnOCR engine (local GPU or REST API)
    lightonocr_consumer = None
    lightonocr_api_url = os.environ.get("LIGHTONOCR_API_URL", lightonocr_config.get("api_url"))
    if lightonocr_api_url:
        logger.info("Initializing LightOnOCR REST engine...")
        lightonocr_engine = create_lightonocr_engine(lightonocr_config)
        lightonocr_engine.load()
        lightonocr_consumer = LightOnOCRConsumer(redis_client, s3, lightonocr_engine, lightonocr_config)
    else:
        logger.info("LightOnOCR: no api_url configured, skipping (set LIGHTONOCR_API_URL or config api_url)")

    # FHIR classifier (BioLORD)
    logger.info("Loading BioLORD HI Type classifier...")
    classifier = HITypeClassifier(fhir_config.get("classification", {}))
    classifier.load()
    fhir_consumer = FHIRConsumer(redis_client, s3, classifier, None, fhir_config)

    @app.on_event("startup")
    async def on_startup():
        logger.info("=" * 60)
        logger.info("Starting ALL pipeline consumers")
        logger.info(f"  Redis: {redis_url}")
        logger.info(f"  S3: {S3_ENDPOINT} / bucket={bucket}")
        logger.info(f"  DB: {db_url}")
        surya_mode = "REST API" if surya_config.get("api_url") else ("MPS/CUDA/CPU" if surya_ok else "DISABLED")
        lightonocr_mode = "REST API" if lightonocr_config.get("api_url") else "DISABLED (no api_url)"
        logger.info(f"  Surya: {surya_mode}")
        logger.info(f"  LightOnOCR: {lightonocr_mode}")
        logger.info(f"  FHIR classifier: loaded")
        logger.info("=" * 60)
        asyncio.create_task(run_consumer("Gateway", gw_consumer.run()))
        asyncio.create_task(run_consumer("Prep", prep_consumer.run()))
        asyncio.create_task(run_consumer("Validator", val_consumer.run()))
        asyncio.create_task(run_consumer("Orchestrator", orch_consumer.run()))
        if surya_consumer:
            asyncio.create_task(run_consumer("Surya", surya_consumer.run()))
        if lightonocr_consumer:
            asyncio.create_task(run_consumer("LightOnOCR", lightonocr_consumer.run()))
        asyncio.create_task(run_consumer("FHIR", fhir_consumer.run()))

    port = gw_config.get("port", 8000)
    uvicorn.run(app, host="0.0.0.0", port=port)


if __name__ == "__main__":
    main()
