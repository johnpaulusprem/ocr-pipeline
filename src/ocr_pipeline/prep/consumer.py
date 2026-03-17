"""Prep Service consumer — reads jobs:incoming, processes PDF/images, publishes jobs:prepped."""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import JobMessage, PrepResult
from ocr_pipeline.shared.job_state import JobStateManager
from ocr_pipeline.prep.pdf_handler import detect_pdf_type, extract_digital_text, render_pages
from ocr_pipeline.prep.image_cleaner import analyze_quality, choose_dpi, preprocess_if_needed

logger = logging.getLogger(__name__)


class PrepConsumer:
    def __init__(self, redis: RedisStreamClient, raw_redis, s3: S3Client, config: dict):
        self._redis = redis
        self._s3 = s3
        self._config = config
        self._pool = ThreadPoolExecutor(max_workers=config.get("workers", 4))
        key_prefix = config.get("redis_job_key_prefix", "job")
        self._job_state = JobStateManager(raw_redis, key_prefix=key_prefix)

    async def run(self):
        streams = self._config.get("streams", {})
        consume_stream = streams.get("consume", ["jobs:incoming"])[0]
        publish_stream = streams.get("publish", ["jobs:prepped"])[0]
        group = self._config.get("consumer_group", "prep-group")
        consumer_id = self._config.get("consumer_id", "prep-1")
        await self._redis.ensure_group(consume_stream, group)
        logger.info(f"Prep consumer started on {consume_stream}")

        while True:
            messages = await self._redis.consume(consume_stream, group, consumer_id)
            for msg in messages:
                try:
                    result = await self._process(msg["data"])
                    await self._redis.publish(publish_stream, result)
                    await self._redis.ack(consume_stream, group, msg["message_id"])
                except Exception as e:
                    job_id = msg["data"].get("job_id", "unknown")
                    logger.error(f"Prep failed for job {job_id}: {type(e).__name__}: {e}")
                    await self._redis.publish_dead_letter("jobs:dead", consume_stream, msg["message_id"], str(e), job_id)
                    await self._redis.ack(consume_stream, group, msg["message_id"])

    async def _process(self, data: dict) -> PrepResult:
        job = JobMessage(**data)
        raw_bytes = self._s3.download_bytes(job.s3_key)
        loop = asyncio.get_event_loop()

        if job.file_type == "pdf":
            return await self._process_pdf(job, raw_bytes, loop)
        return await self._process_image(job, raw_bytes)

    async def _process_pdf(self, job: JobMessage, pdf_bytes: bytes, loop) -> PrepResult:
        min_words = self._config.get("min_digital_words", 50)
        sample_pages = self._config.get("sample_pages_for_type", 3)
        dpi_config = self._config.get("adaptive_dpi", {})
        initial_dpi = dpi_config.get("clean_printed", 200)
        poor_dpi = dpi_config.get("poor_quality", 300)
        quality_threshold = self._config.get("quality_threshold", 70)
        s3_prefix = self._config.get("s3_key_prefix", "jobs")

        pdf_info = await loop.run_in_executor(self._pool, detect_pdf_type, pdf_bytes, min_words, sample_pages)
        digital_text_pages = {}
        scanned_indices = list(range(pdf_info["page_count"]))

        if pdf_info["type"] in ("born_digital", "hybrid"):
            digital_text_pages = await loop.run_in_executor(self._pool, extract_digital_text, pdf_bytes, min_words)
            scanned_indices = [i for i in range(pdf_info["page_count"]) if i not in digital_text_pages]

        page_s3_keys = []
        dpi_used = 0
        if scanned_indices:
            sample = await loop.run_in_executor(self._pool, render_pages, pdf_bytes, initial_dpi, [scanned_indices[0]])
            score, _ = analyze_quality(sample[0])
            dpi = choose_dpi(score, clean_dpi=initial_dpi, poor_dpi=poor_dpi, threshold=quality_threshold)
            dpi_used = dpi

            if dpi != initial_dpi:
                images = await loop.run_in_executor(self._pool, render_pages, pdf_bytes, dpi, scanned_indices)
            else:
                rest = scanned_indices[1:]
                images = sample + (await loop.run_in_executor(self._pool, render_pages, pdf_bytes, initial_dpi, rest) if rest else [])

            for idx, img in zip(scanned_indices, images):
                processed = preprocess_if_needed(img, quality_threshold=quality_threshold)
                key = f"{s3_prefix}/{job.job_id}/pages/page_{idx:03d}.png"
                self._s3.upload_image(processed, key)
                page_s3_keys.append(key)

        # Store page keys in Redis so Orchestrator can retrieve them
        await self._job_state.store_page_keys(job.job_id, page_s3_keys, digital_text_pages)

        return PrepResult(job_id=job.job_id, page_s3_keys=page_s3_keys, digital_text_pages=digital_text_pages, page_count=pdf_info["page_count"], dpi_used=dpi_used)

    async def _process_image(self, job: JobMessage, image_bytes: bytes) -> PrepResult:
        import cv2, numpy as np
        quality_threshold = self._config.get("quality_threshold", 70)
        s3_prefix = self._config.get("s3_key_prefix", "jobs")
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        processed = preprocess_if_needed(img, quality_threshold=quality_threshold)
        key = f"{s3_prefix}/{job.job_id}/pages/page_000.png"
        self._s3.upload_image(processed, key)
        await self._job_state.store_page_keys(job.job_id, [key])
        return PrepResult(job_id=job.job_id, page_s3_keys=[key], page_count=1, dpi_used=0)
