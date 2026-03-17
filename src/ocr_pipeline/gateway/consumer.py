"""Gateway consumer — reads jobs:done, updates job status in DB."""
import logging
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.models import PostExtractionResult

logger = logging.getLogger(__name__)


class GatewayConsumer:
    def __init__(self, redis: RedisStreamClient, db, config: dict):
        self._redis = redis
        self._db = db
        self._config = config

    async def run(self):
        streams = self._config.get("streams", {})
        consume_stream = streams.get("consume", ["jobs:done"])[0]
        group = self._config.get("consumer_group", "gateway-group")
        consumer_id = self._config.get("consumer_id", "gateway-1")
        await self._redis.ensure_group(consume_stream, group)
        logger.info(f"Gateway consumer started on {consume_stream}")

        while True:
            messages = await self._redis.consume(consume_stream, group, consumer_id)
            for msg in messages:
                try:
                    result = PostExtractionResult(**msg["data"])
                    self._db.update_job(result.job_id, result.status, result.structured_json_s3_key)
                    logger.info(f"Job {result.job_id} completed with status {result.status}")
                    await self._redis.ack(consume_stream, group, msg["message_id"])
                except Exception as e:
                    logger.error(f"Gateway completion handler failed: {type(e).__name__}: {e}")
                    await self._redis.publish_dead_letter("jobs:dead", consume_stream, msg["message_id"], str(e))
                    await self._redis.ack(consume_stream, group, msg["message_id"])
