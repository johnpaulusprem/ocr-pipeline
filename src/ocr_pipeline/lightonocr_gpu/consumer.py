"""LightOnOCR GPU consumer — reads handwriting crop jobs, runs VLM inference.

Supports two engine backends:
  - Local GPU: LightOnOCREngine (requires transformers>=5.0, torch)
  - REST API: LightOnOCRRESTEngine (calls external VLM endpoint)

Set `api_url` in config to enable REST mode. Omit it for local GPU mode.
"""
import logging
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import OCRRegionRequest, OCRRegionResult

logger = logging.getLogger(__name__)


def create_lightonocr_engine(config: dict):
    """Factory: create local or REST engine based on config or env var.

    Set LIGHTONOCR_API_URL env var or api_url in config to use REST mode.
    """
    import os
    api_url = os.environ.get("LIGHTONOCR_API_URL", config.get("api_url"))
    if api_url:
        from ocr_pipeline.lightonocr_gpu.rest_engine import LightOnOCRRESTEngine
        logger.info(f"Using LightOnOCR REST API engine: {api_url}")
        return LightOnOCRRESTEngine(config)
    else:
        from ocr_pipeline.lightonocr_gpu.engine import LightOnOCREngine
        logger.info("Using local LightOnOCR GPU engine")
        model = config.get("model", "lightonai/LightOnOCR-2-1B")
        max_tokens = config.get("max_tokens", 1024)
        conf_config = config.get("confidence_heuristic", {})
        return LightOnOCREngine(model_name=model, max_tokens=max_tokens, confidence_config=conf_config)


class LightOnOCRConsumer:
    def __init__(self, redis: RedisStreamClient, s3: S3Client, engine, config: dict):
        self._redis = redis
        self._s3 = s3
        self._engine = engine
        self._config = config

    async def run(self):
        streams = self._config.get("streams", {})
        consume_stream = streams.get("consume", ["jobs:ocr:lightonocr"])[0]
        publish_stream = streams.get("publish", ["jobs:ocr:results"])[0]
        group = self._config.get("consumer_group", "lightonocr-group")
        consumer_id = self._config.get("consumer_id", "lightonocr-1")
        await self._redis.ensure_group(consume_stream, group)
        logger.info(f"LightOnOCR consumer started on {consume_stream}")

        while True:
            messages = await self._redis.consume(consume_stream, group, consumer_id)
            for msg in messages:
                try:
                    data = msg["data"]
                    req = OCRRegionRequest(**data)
                    for s3_key, region_id in zip(req.region_crops_s3_keys, req.region_ids):
                        image = self._s3.download_image(s3_key)
                        text, confidence = self._engine.recognize(image)
                        result = OCRRegionResult(
                            job_id=req.job_id, region_id=region_id,
                            text=text, confidence=confidence,
                            format="html", source="lightonocr"
                        )
                        await self._redis.publish(publish_stream, result)
                    await self._redis.ack(consume_stream, group, msg["message_id"])
                except Exception as e:
                    job_id = msg["data"].get("job_id", "unknown")
                    logger.error(f"LightOnOCR inference failed for job {job_id}: {type(e).__name__}: {e}")
                    await self._redis.publish_dead_letter("jobs:dead", consume_stream, msg["message_id"], str(e), job_id)
                    await self._redis.ack(consume_stream, group, msg["message_id"])
