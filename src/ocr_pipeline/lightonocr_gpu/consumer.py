"""LightOnOCR GPU consumer — reads handwriting crop jobs, runs VLM inference."""
import logging
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import OCRRegionRequest, OCRRegionResult
from ocr_pipeline.lightonocr_gpu.engine import LightOnOCREngine

logger = logging.getLogger(__name__)


class LightOnOCRConsumer:
    def __init__(self, redis: RedisStreamClient, s3: S3Client, engine: LightOnOCREngine, config: dict):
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
                    logger.error(f"LightOnOCR failed: {e}")
