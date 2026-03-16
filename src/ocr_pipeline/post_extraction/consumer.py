"""Post-Extraction consumer — reads merged docs, normalizes, extracts, publishes done."""
import json
import logging
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import MergedDocument, PostExtractionResult
from ocr_pipeline.post_extraction.normalizer import normalize_region

logger = logging.getLogger(__name__)


class PostExtractionConsumer:
    def __init__(self, redis: RedisStreamClient, s3: S3Client, extractor, config: dict):
        self._redis = redis
        self._s3 = s3
        self._extractor = extractor
        self._config = config

    async def run(self):
        streams = self._config.get("streams", {})
        consume_stream = streams.get("consume", ["jobs:merge:complete"])[0]
        publish_stream = streams.get("publish", ["jobs:done"])[0]
        group = self._config.get("consumer_group", "postextract-group")
        consumer_id = self._config.get("consumer_id", "postextract-1")
        await self._redis.ensure_group(consume_stream, group)
        logger.info(f"Post-extraction consumer started on {consume_stream}")

        while True:
            messages = await self._redis.consume(consume_stream, group, consumer_id)
            for msg in messages:
                try:
                    doc = MergedDocument(**msg["data"])
                    # Normalize all regions
                    full_text_parts = []
                    for page in doc.pages:
                        for region in page.get("regions", []):
                            text = normalize_region(region.get("text", ""), region.get("format", "plain"))
                            full_text_parts.append(text)
                    full_text = "\n".join(full_text_parts)

                    # Extract structured data
                    extracted = self._extractor.extract(full_text, doc.doc_type)
                    s3_prefix = self._config.get("s3_key_prefix", "jobs")
                    result_key = f"{s3_prefix}/{doc.job_id}/output/result.json"
                    self._s3.upload_bytes(json.dumps(extracted, ensure_ascii=False).encode(), result_key)

                    result = PostExtractionResult(job_id=doc.job_id, structured_json_s3_key=result_key, status="completed")
                    await self._redis.publish(publish_stream, result)
                    await self._redis.ack(consume_stream, group, msg["message_id"])
                except Exception as e:
                    logger.error(f"Post-extraction failed for {msg['data'].get('job_id')}: {e}")
