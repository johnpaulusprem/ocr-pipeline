"""Validator consumer — reads jobs:prepped, classifies document, publishes jobs:validated."""
import logging
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import PrepResult, ValidationResult

logger = logging.getLogger(__name__)


class ValidatorConsumer:
    def __init__(self, redis: RedisStreamClient, s3: S3Client, validator, config: dict):
        self._redis = redis
        self._s3 = s3
        self._validator = validator
        self._config = config

    async def run(self):
        streams = self._config.get("streams", {})
        consume_stream = streams.get("consume", ["jobs:prepped"])[0]
        publish_stream = streams.get("publish", ["jobs:validated"])[0]
        group = self._config.get("consumer_group", "validator-group")
        consumer_id = self._config.get("consumer_id", "validator-1")
        await self._redis.ensure_group(consume_stream, group)
        logger.info(f"Validator consumer started on {consume_stream}")

        while True:
            messages = await self._redis.consume(consume_stream, group, consumer_id)
            for msg in messages:
                try:
                    prep = PrepResult(**msg["data"])
                    # Use digital text if available, otherwise download first page
                    text = None
                    if prep.digital_text_pages:
                        text = list(prep.digital_text_pages.values())[0]
                    image = None
                    if prep.page_s3_keys:
                        image = self._s3.download_image(prep.page_s3_keys[0])

                    result_dict = self._validator.validate(image=image, text=text)
                    result = ValidationResult(job_id=prep.job_id, **result_dict)
                    await self._redis.publish(publish_stream, result)
                    await self._redis.ack(consume_stream, group, msg["message_id"])
                except Exception as e:
                    job_id = msg["data"].get("job_id", "unknown")
                    logger.error(f"Validation failed for job {job_id}: {type(e).__name__}: {e}")
                    await self._redis.publish_dead_letter("jobs:dead", consume_stream, msg["message_id"], str(e), job_id)
                    await self._redis.ack(consume_stream, group, msg["message_id"])
