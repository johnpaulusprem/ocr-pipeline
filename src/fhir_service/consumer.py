"""FHIR Service consumer — classifies HI Type and extracts structured JSON."""
import json
import logging
import os
from typing import Callable, Optional

from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import MergedDocument, PostExtractionResult
from fhir_service.normalizer import normalize_pages
from fhir_service.classifier import HITypeClassifier

logger = logging.getLogger(__name__)

_HI_TYPE_TO_FILE = {
    "Diagnostic Report": "diagnostic_report.json",
    "Discharge Summary": "discharge_summary.json",
    "Health Document Record": "health_document_record.json",
    "Immunization Record": "immunization_record.json",
    "OP Consultation": "op_consultation.json",
    "Prescription": "prescription.json",
    "Wellness Record": "wellness_record.json",
    "UNKNOWN": "unknown.json",
}


class FHIRConsumer:
    def __init__(self, redis: RedisStreamClient, s3: S3Client,
                 classifier: HITypeClassifier, extract_fn: Optional[Callable],
                 config: dict):
        self._redis = redis
        self._s3 = s3
        self._classifier = classifier
        self._extract_fn = extract_fn
        self._config = config
        templates_dir = config.get("templates_dir", "src/fhir_service/templates")
        # Resolve relative to module location for Docker compatibility
        if not os.path.isabs(templates_dir):
            module_dir = os.path.dirname(os.path.abspath(__file__))
            resolved = os.path.join(module_dir, "templates")
            if os.path.isdir(resolved):
                templates_dir = resolved
        self._templates_dir = templates_dir

    async def run(self):
        streams = self._config.get("streams", {})
        consume_stream = streams.get("consume", ["jobs:merge:complete"])[0]
        publish_stream = streams.get("publish", ["jobs:done"])[0]
        group = self._config.get("consumer_group", "fhir-group")
        consumer_id = self._config.get("consumer_id", "fhir-1")
        await self._redis.ensure_group(consume_stream, group)
        logger.info(f"FHIR consumer started on {consume_stream}")

        while True:
            messages = await self._redis.consume(consume_stream, group, consumer_id)
            for msg in messages:
                try:
                    result = await self._process(msg["data"])
                    await self._redis.publish(publish_stream, result)
                    await self._redis.ack(consume_stream, group, msg["message_id"])
                except Exception as e:
                    job_id = msg["data"].get("job_id", "unknown")
                    logger.error(f"FHIR extraction failed for job {job_id}: {type(e).__name__}: {e}")
                    await self._redis.publish_dead_letter("jobs:dead", consume_stream, msg["message_id"], str(e), job_id)
                    await self._redis.ack(consume_stream, group, msg["message_id"])

    async def _process(self, data: dict) -> PostExtractionResult:
        doc = MergedDocument(**data)
        text = self._normalize(data)
        classification = self._classifier.classify(text)
        hi_type = classification["hi_type"]

        if classification.get("needs_fallback") and self._extract_fn:
            logger.info(f"Job {doc.job_id}: BioLORD confidence low ({classification['confidence']:.2f}), using LLM fallback")

        template = self._load_template(hi_type)

        if self._extract_fn and hi_type != "UNKNOWN":
            template_json = json.dumps(template)
            filled_json = self._extract_fn(ocr_text=text, hi_type=hi_type, template_schema=template_json)
            if filled_json:
                template = json.loads(filled_json) if isinstance(filled_json, str) else filled_json

        template["extractedText"] = text
        template["hiTypeConfidence"] = classification["confidence"]

        s3_prefix = self._config.get("s3_key_prefix", "jobs")
        result_key = f"{s3_prefix}/{doc.job_id}/output/fhir_result.json"
        self._s3.upload_bytes(json.dumps(template, ensure_ascii=False, indent=2).encode(), result_key)

        return PostExtractionResult(job_id=doc.job_id, structured_json_s3_key=result_key, status="completed")

    def _normalize(self, data: dict) -> str:
        pages = data.get("pages", [])
        if pages:
            return normalize_pages(pages)
        return ""

    def _load_template(self, hi_type: str) -> dict:
        filename = _HI_TYPE_TO_FILE.get(hi_type, "unknown.json")
        filepath = os.path.join(self._templates_dir, filename)
        if not os.path.exists(filepath):
            filepath = os.path.join(self._templates_dir, "unknown.json")
        with open(filepath) as f:
            return json.load(f)
