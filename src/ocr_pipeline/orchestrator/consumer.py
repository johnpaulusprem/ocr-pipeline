"""Orchestrator consumer — the pipeline brain. Consumes validated, layout:results, ocr:results."""
import logging
import cv2
import numpy as np
from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import (
    ValidationResult, LayoutResult, OCRRegionRequest, OCRRegionResult, MergedDocument
)
from ocr_pipeline.orchestrator.router import RegionRouter
from ocr_pipeline.orchestrator.merger import merge_regions
from ocr_pipeline.orchestrator.job_state import JobStateManager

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
                        logger.error(f"Orchestrator error on {stream}: {e}")

    async def _handle(self, stream: str, data: dict):
        if "is_target" in data:
            await self._handle_validated(data)
        elif "pages" in data and any("regions" in p for p in data.get("pages", [])):
            await self._handle_layout(data)
        elif "region_id" in data and "text" in data:
            await self._handle_ocr_result(data)

    async def _handle_validated(self, data: dict):
        val = ValidationResult(**data)
        if not val.is_target:
            publish_stream = self._config.get("streams", {}).get("publish", [])
            done_stream = next((s for s in publish_stream if "merge:complete" in s or "done" in s), "jobs:merge:complete")
            result = MergedDocument(job_id=val.job_id, doc_type="rejected", pages=[])
            await self._redis.publish(done_stream, result)
            return
        # Forward to layout analysis — publish page S3 keys to jobs:layout
        # (page keys stored in job state by prep, passed through validation)
        layout_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "layout" in s and "results" not in s), "jobs:layout")
        layout_req = OCRRegionRequest(job_id=val.job_id)
        await self._redis.publish(layout_stream, layout_req)

    async def _handle_layout(self, data: dict):
        job_id = data["job_id"]
        pages = data.get("pages", [])
        s3_prefix = self._config.get("s3_key_prefix", "jobs")
        surya_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "ocr:surya" in s), "jobs:ocr:surya")
        lightonocr_stream = next((s for s in self._config.get("streams", {}).get("publish", []) if "ocr:lightonocr" in s), "jobs:ocr:lightonocr")

        total_regions = 0
        for page in pages:
            page_num = page.get("page_num", 0)
            for region in page.get("regions", []):
                label = region.get("label", "Text")
                route = self._router.route(label)
                if route == "skip":
                    continue
                region_id = f"page_{page_num}_region_{region.get('position', 0)}"
                total_regions += 1

                if route == "lightonocr":
                    # Crop and upload to S3
                    crop_key = f"{s3_prefix}/{job_id}/regions/{region_id}.png"
                    req = OCRRegionRequest(job_id=job_id, region_crops_s3_keys=[crop_key], region_ids=[region_id])
                    await self._redis.publish(lightonocr_stream, req)
                else:
                    req = OCRRegionRequest(job_id=job_id, regions=[{"region_id": region_id, "page_idx": page_num, "bbox": region.get("bbox", [])}])
                    await self._redis.publish(surya_stream, req)

        await self._job_state.create(job_id, total_regions=total_regions, doc_type="unknown")

    async def _handle_ocr_result(self, data: dict):
        result = OCRRegionResult(**data)
        await self._job_state.store_region_result(result.job_id, result.region_id, data)
        count = await self._job_state.increment_completed(result.job_id)

        if await self._job_state.is_complete(result.job_id):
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
