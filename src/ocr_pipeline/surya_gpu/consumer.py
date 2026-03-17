"""Surya GPU consumer — priority event loop consuming layout + OCR streams.

Supports two engine backends:
  - Local GPU: SuryaBatchEngine (requires surya-ocr, torch)
  - REST API: SuryaRESTEngine (calls external Surya/VLM endpoint)

Set `api_url` in config to enable REST mode. Omit it for local GPU mode.
"""
import logging
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import LayoutResult, OCRRegionRequest, OCRRegionResult
from ocr_pipeline.surya_gpu.batcher import Batcher

logger = logging.getLogger(__name__)


def create_surya_engine(config: dict):
    """Factory: create local or REST engine based on config or env var.

    Set SURYA_API_URL env var or api_url in config to use REST mode.
    """
    import os
    api_url = os.environ.get("SURYA_API_URL", config.get("api_url"))
    if api_url:
        from ocr_pipeline.surya_gpu.rest_engine import SuryaRESTEngine
        logger.info(f"Using Surya REST API engine: {api_url}")
        return SuryaRESTEngine(config)
    else:
        from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
        logger.info("Using local Surya GPU engine")
        return SuryaBatchEngine()


class SuryaGPUConsumer:
    def __init__(self, redis: RedisStreamClient, s3: S3Client, engine, config: dict):
        self._redis = redis
        self._s3 = s3
        self._engine = engine
        self._config = config
        batch_config = config.get("batch", {})
        self._layout_batcher = Batcher(max_size=batch_config.get("layout_max_pages", 16), timeout_ms=batch_config.get("collect_timeout_ms", 500))
        self._ocr_batcher = Batcher(max_size=batch_config.get("ocr_max_regions", 64), timeout_ms=batch_config.get("collect_timeout_ms", 500))

    async def run(self):
        streams = self._config.get("streams", {})
        consume_streams = streams.get("consume", [])
        layout_stream = next((s for s in consume_streams if "layout" in s and "results" not in s), "jobs:layout")
        ocr_stream = next((s for s in consume_streams if "ocr:surya" in s), "jobs:ocr:surya")
        group = self._config.get("consumer_group", "surya-group")
        consumer_id = self._config.get("consumer_id", "surya-1")

        await self._redis.ensure_group(layout_stream, group)
        await self._redis.ensure_group(ocr_stream, group)
        logger.info(f"Surya GPU consumer started: layout={layout_stream}, ocr={ocr_stream}")

        publish_streams = self._config.get("streams", {}).get("publish", [])
        layout_results_stream = next((s for s in publish_streams if "layout:results" in s), "jobs:layout:results")
        ocr_results_stream = next((s for s in publish_streams if "ocr:results" in s), "jobs:ocr:results")

        while True:
            # Priority: OCR first, then layout
            ocr_msgs = await self._redis.consume(ocr_stream, group, consumer_id, count=10, block_ms=100)
            if ocr_msgs:
                for msg in ocr_msgs:
                    self._ocr_batcher.add(msg)
                if self._ocr_batcher.is_ready():
                    batch = self._ocr_batcher.flush()
                    await self._process_ocr_batch(batch, ocr_stream, group, ocr_results_stream)
                continue

            layout_msgs = await self._redis.consume(layout_stream, group, consumer_id, count=5, block_ms=100)
            if layout_msgs:
                for msg in layout_msgs:
                    self._layout_batcher.add(msg)
                if self._layout_batcher.is_ready():
                    batch = self._layout_batcher.flush()
                    await self._process_layout_batch(batch, layout_stream, group, layout_results_stream)
                continue

            # Flush partial batches on timeout
            if self._ocr_batcher.is_ready():
                batch = self._ocr_batcher.flush()
                await self._process_ocr_batch(batch, ocr_stream, group, ocr_results_stream)
            if self._layout_batcher.is_ready():
                batch = self._layout_batcher.flush()
                await self._process_layout_batch(batch, layout_stream, group, layout_results_stream)

    async def _process_layout_batch(self, batch, stream, group, publish_stream):
        images = []
        image_meta = []  # Track (job_id, page_index, page_s3_key) per image
        for msg in batch:
            data = msg["data"]
            req = OCRRegionRequest(**data)
            job_id = data.get("job_id", "")
            for page_idx, key in enumerate(req.page_s3_keys):
                try:
                    img = self._s3.download_image(key)
                    images.append(img)
                    image_meta.append({"job_id": job_id, "page_num": page_idx, "s3_key": key})
                except Exception as e:
                    logger.error(f"Failed to download page image {key} for job {job_id}: {type(e).__name__}: {e}")

        if images:
            results = self._engine.layout_batch(images)
            # Group results by job_id
            job_pages = {}
            for meta, layout in zip(image_meta, results):
                jid = meta["job_id"]
                if jid not in job_pages:
                    job_pages[jid] = []
                job_pages[jid].append({
                    "page_num": meta["page_num"],
                    "regions": layout.get("regions", [])
                })

            for jid, pages in job_pages.items():
                layout_result = LayoutResult(job_id=jid, pages=pages)
                await self._redis.publish(publish_stream, layout_result)

        for msg in batch:
            await self._redis.ack(stream, group, msg["message_id"])

    async def _process_ocr_batch(self, batch, stream, group, publish_stream):
        images = []
        region_meta = []
        for msg in batch:
            data = msg["data"]
            req = OCRRegionRequest(**data)
            for region in req.regions:
                page_idx = region.get("page_idx", 0)
                if page_idx < len(req.page_s3_keys):
                    img = self._s3.download_image(req.page_s3_keys[page_idx])
                    bbox = region.get("bbox")
                    if bbox and len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        img = img[y1:y2, x1:x2]
                    images.append(img)
                    region_meta.append({"job_id": data.get("job_id"), "region_id": region.get("region_id")})

        if images:
            results = self._engine.recognize_batch(images)
            for meta, result in zip(region_meta, results):
                ocr_result = OCRRegionResult(
                    job_id=meta["job_id"], region_id=meta["region_id"],
                    text=result.text, confidence=result.confidence,
                    format="plain", source="surya"
                )
                await self._redis.publish(publish_stream, ocr_result)

        for msg in batch:
            await self._redis.ack(stream, group, msg["message_id"])
