"""Orchestrator consumer — the pipeline brain. Consumes validated, layout:results, ocr:results."""
import logging
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import (
    ValidationResult, OCRRegionRequest, OCRRegionResult, MergedDocument
)
from ocr_pipeline.orchestrator.router import RegionRouter
from ocr_pipeline.orchestrator.merger import merge_regions
from ocr_pipeline.shared.job_state import JobStateManager

logger = logging.getLogger(__name__)


class OrchestratorConsumer:
    def __init__(self, redis: RedisStreamClient, raw_redis, s3: S3Client, config: dict):
        self._redis = redis
        self._s3 = s3
        self._config = config
        routing_config = config.get("region_routing", {})
        self._router = RegionRouter(routing_config)
        key_prefix = config.get("redis_job_key_prefix", "job")
        self._job_state = JobStateManager(raw_redis, key_prefix=key_prefix)

    async def run(self):
        streams = self._config.get("streams", {})
        consume_streams = streams.get("consume", [])
        group = self._config.get("consumer_group", "orchestrator-group")
        consumer_id = self._config.get("consumer_id", "orchestrator-1")

        for stream in consume_streams:
            await self._redis.ensure_group(stream, group)
        logger.info(f"Orchestrator consumer started on {consume_streams}")

        while True:
            for stream in consume_streams:
                messages = await self._redis.consume(stream, group, consumer_id, count=5, block_ms=200)
                for msg in messages:
                    try:
                        await self._handle(stream, msg["data"])
                        await self._redis.ack(stream, group, msg["message_id"])
                    except Exception as e:
                        job_id = msg["data"].get("job_id", "unknown")
                        logger.error(f"Orchestrator error for job {job_id} on {stream}: {type(e).__name__}: {e}")
                        await self._redis.publish_dead_letter("jobs:dead", stream, msg["message_id"], str(e), job_id)
                        await self._redis.ack(stream, group, msg["message_id"])

    async def _handle(self, stream: str, data: dict):
        """Route message to handler based on stream name (not message content)."""
        if "validated" in stream:
            await self._handle_validated(data)
        elif "layout:results" in stream:
            await self._handle_layout(data)
        elif "ocr:results" in stream:
            await self._handle_ocr_result(data)
        else:
            logger.warning(f"Orchestrator received message on unexpected stream: {stream}")

    async def _handle_validated(self, data: dict):
        val = ValidationResult(**data)
        if not val.is_target:
            publish_stream = self._config.get("streams", {}).get("publish", [])
            done_stream = next((s for s in publish_stream if "merge:complete" in s or "done" in s), "jobs:merge:complete")
            result = MergedDocument(job_id=val.job_id, doc_type="rejected", pages=[])
            await self._redis.publish(done_stream, result)
            return

        # Retrieve page S3 keys stored by Prep Service
        page_s3_keys, digital_text_pages = await self._job_state.get_page_keys(val.job_id)

        # Store doc_type from validator so it's available during merge
        await self._job_state.create(val.job_id, total_regions=0, doc_type=val.doc_type, page_count=len(page_s3_keys))

        if not page_s3_keys and not digital_text_pages:
            logger.error(f"Job {val.job_id}: Page images not found in storage — Prep service may have failed or Redis key expired")
            merge_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "merge:complete" in s), "jobs:merge:complete")
            doc = MergedDocument(job_id=val.job_id, doc_type="failed", pages=[])
            await self._redis.publish(merge_stream, doc)
            return

        # If all pages are digital text (born-digital PDF), skip OCR entirely → go to FHIR
        if digital_text_pages and not page_s3_keys:
            logger.info(f"Job {val.job_id}: All pages are digital text, skipping OCR")
            merge_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "merge:complete" in s), "jobs:merge:complete")
            pages = [{"page_num": int(pn), "regions": [{"text": text, "format": "plain", "source": "pymupdf"}]} for pn, text in digital_text_pages.items()]
            doc = MergedDocument(job_id=val.job_id, doc_type=val.doc_type, pages=pages)
            await self._redis.publish(merge_stream, doc)
            return

        # Forward page images to Surya for layout analysis
        layout_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "layout" in s and "results" not in s), "jobs:layout")
        layout_req = OCRRegionRequest(job_id=val.job_id, page_s3_keys=page_s3_keys)
        await self._redis.publish(layout_stream, layout_req)

    async def _handle_layout(self, data: dict):
        job_id = data["job_id"]
        pages = data.get("pages", [])
        s3_prefix = self._config.get("s3_key_prefix", "jobs")
        surya_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "ocr:surya" in s), "jobs:ocr:surya")
        lightonocr_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "ocr:lightonocr" in s), "jobs:ocr:lightonocr")

        # Retrieve page S3 keys for this job
        page_s3_keys, _ = await self._job_state.get_page_keys(job_id)

        # First pass: count total OCR-able regions
        total_regions = 0
        for page in pages:
            for region in page.get("regions", []):
                if self._router.route(region.get("label", "Text")) != "skip":
                    total_regions += 1

        if total_regions == 0:
            logger.warning(f"Job {job_id}: No OCR-able regions found in layout, sending to FHIR with empty results")
            merge_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "merge:complete" in s), "jobs:merge:complete")
            state = await self._job_state.get(job_id)
            doc_type = (state.get(b"doc_type") or state.get("doc_type", b"unknown"))
            if isinstance(doc_type, bytes):
                doc_type = doc_type.decode()
            doc = MergedDocument(job_id=job_id, doc_type=doc_type, pages=[])
            await self._redis.publish(merge_stream, doc)
            return

        # Update job state with region count BEFORE dispatching
        await self._job_state.update_regions(job_id, total_regions)

        # Second pass: dispatch regions to GPU services
        for page in pages:
            page_num = page.get("page_num", 0)
            for region in page.get("regions", []):
                label = region.get("label", "Text")
                route = self._router.route(label)
                if route == "skip":
                    continue
                region_id = f"page_{page_num}_region_{region.get('position', 0)}"

                if route == "lightonocr":
                    # Crop the handwriting region from the page image and upload to S3
                    crop_key = f"{s3_prefix}/{job_id}/regions/{region_id}.png"
                    page_key = f"{s3_prefix}/{job_id}/pages/page_{page_num:03d}.png"
                    try:
                        page_img = self._s3.download_image(page_key)
                        bbox = region.get("bbox", [])
                        if len(bbox) == 4:
                            x1, y1, x2, y2 = bbox
                            crop = page_img[y1:y2, x1:x2]
                            self._s3.upload_image(crop, crop_key)
                        else:
                            self._s3.upload_image(page_img, crop_key)
                    except Exception as e:
                        logger.error(f"Failed to crop region {region_id}: {e}")
                        continue
                    req = OCRRegionRequest(job_id=job_id, region_crops_s3_keys=[crop_key], region_ids=[region_id])
                    await self._redis.publish(lightonocr_stream, req)
                else:
                    req = OCRRegionRequest(job_id=job_id, page_s3_keys=page_s3_keys, regions=[{"region_id": region_id, "page_idx": page_num, "bbox": region.get("bbox", [])}])
                    await self._redis.publish(surya_stream, req)

    async def _handle_ocr_result(self, data: dict):
        result = OCRRegionResult(**data)
        await self._job_state.store_region_result(result.job_id, result.region_id, data)
        is_final = await self._job_state.increment_and_check_complete(result.job_id)

        if is_final:
            all_results = await self._job_state.get_all_results(result.job_id)
            regions = list(all_results.values())
            merged = merge_regions(regions)
            state = await self._job_state.get(result.job_id)
            doc_type = (state.get(b"doc_type") or state.get("doc_type", b"unknown"))
            if isinstance(doc_type, bytes):
                doc_type = doc_type.decode()

            merge_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "merge:complete" in s), "jobs:merge:complete")
            doc = MergedDocument(job_id=result.job_id, doc_type=doc_type, pages=[{"regions": merged}])
            await self._redis.publish(merge_stream, doc)

            # Cleanup job state after merge
            await self._job_state.update_status(result.job_id, "completed")
