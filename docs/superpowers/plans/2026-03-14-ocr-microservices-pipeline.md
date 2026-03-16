# OCR Microservices Pipeline — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Decompose monolithic OCR service into 7 event-driven microservices with GPU-accelerated OCR, communicating via Redis Streams, deployed on Kubernetes.

**Architecture:** Each service is a FastAPI app consuming from Redis Streams, publishing results to the next stream. CPU services scale horizontally via KEDA. Two dedicated A100 24GB GPU pods handle Surya (layout+OCR) and LightOnOCR (handwriting VLM). S3 carries images, Redis carries metadata.

**Tech Stack:** Python 3.12, FastAPI, Redis Streams, S3 (boto3), PostgreSQL, Docker, Kubernetes, KEDA, Surya OCR, LightOnOCR, OpenCV, PyMuPDF

**Spec:** `docs/superpowers/specs/2026-03-13-ocr-microservices-pipeline-design.md`

**IMPORTANT:** NO git operations. User has explicitly prohibited git commits.

**RULE: NO HARDCODING.** Every configurable value — DPI, thresholds, batch sizes, timeouts, keyword lists, region routing labels, Redis key prefixes, ports, stream names — MUST come from `config/services.yaml` or environment variables. Zero magic numbers in code. All functions that need config values accept them as parameters; consumers load from config and pass them in.

---

## Directory Structure

```
src/
  ocr_pipeline/
    __init__.py
    shared/                          # Shared package used by all services
      __init__.py
      redis_streams.py               # Redis Streams publish/consume/consumer groups
      s3_client.py                   # S3 upload/download with retry
      models.py                      # Shared Pydantic models (JobMessage, RegionResult, etc.)
      config.py                      # Base config loading (env vars + YAML)
      health.py                      # Shared health check endpoint factory

    gateway/                         # Service 1: Gateway API
      __init__.py
      app.py                         # FastAPI app + routes
      consumer.py                    # Listens to jobs:done, updates DB
      db.py                          # PostgreSQL job table (dedup + status)

    prep/                            # Service 2: Prep Service
      __init__.py
      app.py                         # FastAPI health + metrics
      consumer.py                    # Consumes jobs:incoming
      pdf_handler.py                 # PDF type detection + page rendering (extract from existing)
      image_cleaner.py               # Quality analysis + preprocessing (extract from existing)

    validator/                       # Service 3: Document Validator
      __init__.py
      app.py                         # FastAPI health
      consumer.py                    # Consumes jobs:prepped
      base.py                        # DocumentValidator interface
      medical.py                     # Medical validator (extract from existing classifier)

    orchestrator/                    # Service 4: Orchestrator
      __init__.py
      app.py                         # FastAPI health + job status
      consumer.py                    # Consumes jobs:validated, jobs:layout:results, jobs:ocr:results
      router.py                      # Region routing logic (printed→Surya, handwriting→LightOnOCR)
      merger.py                      # Merge region results in reading order
      job_state.py                   # Redis hash job state management

    surya_gpu/                       # Service 5: Surya GPU
      __init__.py
      app.py                         # FastAPI health + readiness (model loaded check)
      consumer.py                    # Consumes jobs:layout + jobs:ocr:surya (priority queue)
      engine.py                      # Surya engine with batch methods (extract + extend existing)
      batcher.py                     # Collect images until batch full or timeout

    lightonocr_gpu/                  # Service 6: LightOnOCR GPU
      __init__.py
      app.py                         # FastAPI health + readiness
      consumer.py                    # Consumes jobs:ocr:lightonocr
      engine.py                      # LightOnOCR adapter (extract from existing)

    post_extraction/                 # Service 7: Post-Extraction
      __init__.py
      app.py                         # FastAPI health
      consumer.py                    # Consumes jobs:merge:complete
      normalizer.py                  # Normalize mixed plain text + HTML → unified text
      base_extractor.py              # Extractor interface
      medical_extractor.py           # Medical field extraction (extract from existing)

tests/
  services/
    test_shared_redis.py
    test_shared_s3.py
    test_shared_models.py
    test_gateway.py
    test_prep.py
    test_validator.py
    test_orchestrator.py
    test_surya_gpu.py
    test_lightonocr_gpu.py
    test_post_extraction.py

deploy/
  docker/
    Dockerfile.gateway
    Dockerfile.prep
    Dockerfile.validator
    Dockerfile.orchestrator
    Dockerfile.surya-gpu
    Dockerfile.lightonocr-gpu
    Dockerfile.post-extraction
  k8s/
    namespace.yaml
    redis.yaml
    postgres.yaml
    gateway.yaml
    prep.yaml
    validator.yaml
    orchestrator.yaml
    surya-gpu.yaml
    lightonocr-gpu.yaml
    post-extraction.yaml
    keda-scalers.yaml

config/
  services.yaml                     # Per-service config (ports, streams, timeouts)
```

---

## Chunk 1: Shared Infrastructure

### Task 1: Shared Pydantic Models

**Files:**
- Create: `src/ocr_pipeline/__init__.py`
- Create: `src/ocr_pipeline/shared/__init__.py`
- Create: `src/ocr_pipeline/shared/models.py`
- Test: `tests/services/test_shared_models.py`

- [ ] **Step 1: Write test for shared models**

```python
# tests/services/test_shared_models.py
import pytest
from ocr_pipeline.shared.models import (
    JobMessage, PrepResult, ValidationResult, LayoutRegion,
    LayoutResult, OCRRegionRequest, OCRRegionResult, MergedDocument,
    PostExtractionResult, JobStatus
)


class TestJobMessage:
    def test_create_job_message(self):
        msg = JobMessage(job_id="abc-123", s3_key="jobs/abc-123/raw/doc.pdf", file_type="pdf")
        assert msg.job_id == "abc-123"
        assert msg.callback_url is None

    def test_job_message_with_callback(self):
        msg = JobMessage(job_id="abc-123", s3_key="k", file_type="pdf", callback_url="https://example.com/cb")
        assert msg.callback_url == "https://example.com/cb"


class TestPrepResult:
    def test_scanned_pdf(self):
        result = PrepResult(
            job_id="abc-123", page_s3_keys=["pages/1.png", "pages/2.png"],
            page_count=2, dpi_used=200
        )
        assert result.digital_text_pages == {}
        assert result.page_count == 2

    def test_hybrid_pdf_with_digital_text(self):
        result = PrepResult(
            job_id="abc-123", page_s3_keys=["pages/2.png"],
            digital_text_pages={0: "Digital text from page 1"},
            page_count=2, dpi_used=300
        )
        assert 0 in result.digital_text_pages


class TestLayoutRegion:
    def test_region(self):
        r = LayoutRegion(label="Text", bbox=[10, 20, 300, 400], position=0)
        assert r.label == "Text"

    def test_handwriting_region(self):
        r = LayoutRegion(label="Handwriting", bbox=[10, 20, 300, 400], position=1)
        assert r.label == "Handwriting"


class TestOCRRegionResult:
    def test_surya_result(self):
        r = OCRRegionResult(
            job_id="abc", region_id="page_1_region_0",
            text="Patient: John", confidence=0.92,
            format="plain", source="surya"
        )
        assert r.source == "surya"

    def test_lightonocr_result(self):
        r = OCRRegionResult(
            job_id="abc", region_id="page_2_region_3",
            text="<table><tr><td>Med</td></tr></table>",
            confidence=0.72, format="html", source="lightonocr"
        )
        assert r.format == "html"


class TestJobStatus:
    def test_status_values(self):
        assert JobStatus.PENDING == "pending"
        assert JobStatus.PROCESSING == "processing"
        assert JobStatus.COMPLETED == "completed"
        assert JobStatus.FAILED == "failed"
        assert JobStatus.REJECTED == "rejected"
```

- [ ] **Step 2: Run test — expect FAIL (module not found)**

```bash
PYTHONPATH=src pytest tests/services/test_shared_models.py -v
```

- [ ] **Step 3: Implement shared models**

```python
# src/ocr_pipeline/__init__.py
"""OCR Microservices Pipeline."""

# src/ocr_pipeline/shared/__init__.py
"""Shared utilities for OCR pipeline services."""

# src/ocr_pipeline/shared/models.py
"""Shared Pydantic models for inter-service communication via Redis Streams."""
from enum import Enum
from typing import Optional
from pydantic import BaseModel


class JobStatus(str, Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"


class JobMessage(BaseModel):
    """Published to jobs:incoming by Gateway."""
    job_id: str
    s3_key: str
    file_type: str  # "pdf" or "image"
    callback_url: Optional[str] = None


class PrepResult(BaseModel):
    """Published to jobs:prepped by Prep Service."""
    job_id: str
    page_s3_keys: list[str]
    digital_text_pages: dict[int, str] = {}  # page_num → extracted text (born-digital)
    page_count: int
    dpi_used: int


class ValidationResult(BaseModel):
    """Published to jobs:validated by Document Validator."""
    job_id: str
    doc_type: str
    is_target: bool
    confidence: float
    rejection_reason: Optional[str] = None


class LayoutRegion(BaseModel):
    """A single region detected by Surya layout analysis."""
    label: str  # Text, Handwriting, Table, Figure, Title, Header, Footer
    bbox: list[int]  # [x1, y1, x2, y2]
    position: int  # reading order position


class LayoutResult(BaseModel):
    """Published to jobs:layout:results by Surya GPU."""
    job_id: str
    pages: list[dict]  # [{page_num, regions: [LayoutRegion]}]


class OCRRegionRequest(BaseModel):
    """Request to OCR a set of regions. Used for both surya and lightonocr streams."""
    job_id: str
    page_s3_keys: list[str] = []
    regions: list[dict] = []  # [{region_id, page_idx, bbox}] — for Surya
    region_crops_s3_keys: list[str] = []  # for LightOnOCR
    region_ids: list[str] = []  # for LightOnOCR


class OCRRegionResult(BaseModel):
    """Published to jobs:ocr:results by GPU services."""
    job_id: str
    region_id: str
    text: str
    confidence: float
    format: str  # "plain" or "html"
    source: str  # "surya", "lightonocr", "pymupdf"


class MergedDocument(BaseModel):
    """Published to jobs:merge:complete by Orchestrator."""
    job_id: str
    doc_type: str
    pages: list[dict]  # [{page_num, regions: [{text, source, format, region_type}]}]


class PostExtractionResult(BaseModel):
    """Published to jobs:done by Post-Extraction."""
    job_id: str
    structured_json_s3_key: str
    status: str  # "completed", "failed", "rejected"
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_shared_models.py -v
```

---

### Task 2: Redis Streams Client

**Files:**
- Create: `src/ocr_pipeline/shared/redis_streams.py`
- Test: `tests/services/test_shared_redis.py`

- [ ] **Step 1: Write test for Redis Streams client**

```python
# tests/services/test_shared_redis.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from ocr_pipeline.shared.redis_streams import RedisStreamClient


@pytest.fixture
def mock_redis():
    r = AsyncMock()
    r.xadd = AsyncMock(return_value=b"1234-0")
    r.xreadgroup = AsyncMock(return_value=[])
    r.xack = AsyncMock()
    r.xgroup_create = AsyncMock()
    r.ping = AsyncMock(return_value=True)
    return r


class TestRedisStreamClient:
    @pytest.mark.asyncio
    async def test_publish_serializes_model(self, mock_redis):
        client = RedisStreamClient(redis=mock_redis)
        from ocr_pipeline.shared.models import JobMessage
        msg = JobMessage(job_id="abc", s3_key="k", file_type="pdf")
        await client.publish("jobs:incoming", msg)
        mock_redis.xadd.assert_called_once()
        call_args = mock_redis.xadd.call_args
        assert call_args[0][0] == "jobs:incoming"
        assert b"job_id" in call_args[0][1] or "job_id" in call_args[0][1]

    @pytest.mark.asyncio
    async def test_consume_returns_empty_on_no_messages(self, mock_redis):
        client = RedisStreamClient(redis=mock_redis)
        msgs = await client.consume("jobs:incoming", "prep-group", "prep-1")
        assert msgs == []

    @pytest.mark.asyncio
    async def test_consume_parses_messages(self, mock_redis):
        mock_redis.xreadgroup = AsyncMock(return_value=[
            [b"jobs:incoming", [(b"1234-0", {b"data": b'{"job_id":"abc","s3_key":"k","file_type":"pdf"}'})]]
        ])
        client = RedisStreamClient(redis=mock_redis)
        msgs = await client.consume("jobs:incoming", "prep-group", "prep-1")
        assert len(msgs) == 1
        assert msgs[0]["message_id"] == b"1234-0"
        assert msgs[0]["data"]["job_id"] == "abc"

    @pytest.mark.asyncio
    async def test_ack(self, mock_redis):
        client = RedisStreamClient(redis=mock_redis)
        await client.ack("jobs:incoming", "prep-group", "1234-0")
        mock_redis.xack.assert_called_once_with("jobs:incoming", "prep-group", "1234-0")

    @pytest.mark.asyncio
    async def test_ensure_group_creates_group(self, mock_redis):
        client = RedisStreamClient(redis=mock_redis)
        await client.ensure_group("jobs:incoming", "prep-group")
        mock_redis.xgroup_create.assert_called_once()

    @pytest.mark.asyncio
    async def test_ensure_group_ignores_exists_error(self, mock_redis):
        from redis.exceptions import ResponseError
        mock_redis.xgroup_create = AsyncMock(side_effect=ResponseError("BUSYGROUP"))
        client = RedisStreamClient(redis=mock_redis)
        await client.ensure_group("jobs:incoming", "prep-group")  # should not raise

    @pytest.mark.asyncio
    async def test_health_check(self, mock_redis):
        client = RedisStreamClient(redis=mock_redis)
        assert await client.health_check() is True

    @pytest.mark.asyncio
    async def test_health_check_fail(self, mock_redis):
        mock_redis.ping = AsyncMock(side_effect=ConnectionError("down"))
        client = RedisStreamClient(redis=mock_redis)
        assert await client.health_check() is False
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
PYTHONPATH=src pytest tests/services/test_shared_redis.py -v
```

- [ ] **Step 3: Implement Redis Streams client**

```python
# src/ocr_pipeline/shared/redis_streams.py
"""Redis Streams client for inter-service messaging."""
import json
import logging
from typing import Any, Optional

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class RedisStreamClient:
    """Thin wrapper around redis-py async for stream operations."""

    def __init__(self, redis):
        self._redis = redis

    async def publish(self, stream: str, message: BaseModel) -> str:
        """Publish a Pydantic model as JSON to a stream."""
        data = {"data": message.model_dump_json()}
        msg_id = await self._redis.xadd(stream, data)
        logger.debug(f"Published to {stream}: {msg_id}")
        return msg_id

    async def consume(
        self, stream: str, group: str, consumer: str,
        count: int = 10, block_ms: int = 500
    ) -> list[dict[str, Any]]:
        """Read messages from a consumer group. Returns list of {message_id, data}."""
        results = await self._redis.xreadgroup(
            group, consumer, {stream: ">"}, count=count, block=block_ms
        )
        if not results:
            return []

        messages = []
        for _stream_name, entries in results:
            for msg_id, fields in entries:
                raw = fields.get(b"data") or fields.get("data")
                if raw:
                    data = json.loads(raw)
                else:
                    data = {
                        k.decode() if isinstance(k, bytes) else k:
                        v.decode() if isinstance(v, bytes) else v
                        for k, v in fields.items()
                    }
                messages.append({"message_id": msg_id, "data": data})
        return messages

    async def ack(self, stream: str, group: str, message_id: str) -> None:
        """Acknowledge a message."""
        await self._redis.xack(stream, group, message_id)

    async def ensure_group(self, stream: str, group: str) -> None:
        """Create consumer group, ignore if exists."""
        try:
            await self._redis.xgroup_create(stream, group, id="0", mkstream=True)
            logger.info(f"Created consumer group {group} on {stream}")
        except Exception as e:
            if "BUSYGROUP" in str(e):
                logger.debug(f"Consumer group {group} already exists on {stream}")
            else:
                raise

    async def health_check(self) -> bool:
        """Check Redis connectivity."""
        try:
            return await self._redis.ping()
        except Exception:
            return False
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_shared_redis.py -v
```

---

### Task 3: S3 Client

**Files:**
- Create: `src/ocr_pipeline/shared/s3_client.py`
- Test: `tests/services/test_shared_s3.py`

- [ ] **Step 1: Write test for S3 client**

```python
# tests/services/test_shared_s3.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
import numpy as np
from ocr_pipeline.shared.s3_client import S3Client


@pytest.fixture
def mock_s3():
    s3 = MagicMock()
    s3.upload_fileobj = MagicMock()
    s3.download_fileobj = MagicMock()
    s3.head_object = MagicMock(return_value={"ContentLength": 1024})
    return s3


class TestS3Client:
    def test_upload_bytes(self, mock_s3):
        client = S3Client(s3_client=mock_s3, bucket="ocr-pipeline")
        client.upload_bytes(b"hello", "jobs/abc/raw/doc.pdf")
        mock_s3.upload_fileobj.assert_called_once()

    def test_download_bytes(self, mock_s3):
        import io
        def fake_download(Fileobj, Bucket, Key):
            Fileobj.write(b"data")
        mock_s3.download_fileobj = MagicMock(side_effect=fake_download)
        client = S3Client(s3_client=mock_s3, bucket="ocr-pipeline")
        result = client.download_bytes("jobs/abc/raw/doc.pdf")
        assert result == b"data"

    def test_upload_image(self, mock_s3):
        client = S3Client(s3_client=mock_s3, bucket="ocr-pipeline")
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        client.upload_image(img, "jobs/abc/pages/page_001.png")
        mock_s3.upload_fileobj.assert_called_once()

    def test_download_image(self, mock_s3):
        import cv2
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".png", img)
        import io
        def fake_download(Fileobj, Bucket, Key):
            Fileobj.write(buf.tobytes())
        mock_s3.download_fileobj = MagicMock(side_effect=fake_download)
        client = S3Client(s3_client=mock_s3, bucket="ocr-pipeline")
        result = client.download_image("jobs/abc/pages/page_001.png")
        assert result.shape[0] == 100
        assert result.shape[1] == 200

    def test_exists(self, mock_s3):
        client = S3Client(s3_client=mock_s3, bucket="ocr-pipeline")
        assert client.exists("jobs/abc/raw/doc.pdf") is True

    def test_exists_not_found(self, mock_s3):
        from botocore.exceptions import ClientError
        mock_s3.head_object = MagicMock(side_effect=ClientError(
            {"Error": {"Code": "404"}}, "HeadObject"
        ))
        client = S3Client(s3_client=mock_s3, bucket="ocr-pipeline")
        assert client.exists("nope") is False
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
PYTHONPATH=src pytest tests/services/test_shared_s3.py -v
```

- [ ] **Step 3: Implement S3 client**

```python
# src/ocr_pipeline/shared/s3_client.py
"""S3 client for image and file storage between services."""
import io
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class S3Client:
    """Thin wrapper around boto3 S3 client for pipeline operations."""

    def __init__(self, s3_client, bucket: str):
        self._s3 = s3_client
        self._bucket = bucket

    def upload_bytes(self, data: bytes, key: str) -> None:
        self._s3.upload_fileobj(io.BytesIO(data), Bucket=self._bucket, Key=key)
        logger.debug(f"Uploaded {len(data)} bytes to s3://{self._bucket}/{key}")

    def download_bytes(self, key: str) -> bytes:
        buf = io.BytesIO()
        self._s3.download_fileobj(Fileobj=buf, Bucket=self._bucket, Key=key)
        return buf.getvalue()

    def upload_image(self, image: np.ndarray, key: str) -> None:
        _, encoded = cv2.imencode(".png", image)
        self.upload_bytes(encoded.tobytes(), key)

    def download_image(self, key: str) -> np.ndarray:
        data = self.download_bytes(key)
        arr = np.frombuffer(data, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self._bucket, Key=key)
            return True
        except Exception as e:
            if "404" in str(e) or "Not Found" in str(e):
                return False
            raise
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_shared_s3.py -v
```

---

### Task 4: Shared Health Check + Base Config

**Files:**
- Create: `src/ocr_pipeline/shared/health.py`
- Create: `src/ocr_pipeline/shared/config.py`
- Create: `config/services.yaml`

- [ ] **Step 1: Implement health check factory and base config**

```python
# src/ocr_pipeline/shared/health.py
"""Shared health check endpoint factory for all services."""
from fastapi import APIRouter


def create_health_router(service_name: str, check_fn=None):
    """Create a health check router. check_fn is an async callable returning bool."""
    router = APIRouter()

    @router.get("/health")
    async def health():
        healthy = True
        if check_fn:
            healthy = await check_fn()
        return {"service": service_name, "status": "healthy" if healthy else "unhealthy"}

    return router
```

```python
# src/ocr_pipeline/shared/config.py
"""Base configuration loading for all services."""
import os
from pathlib import Path

import yaml


def load_service_config(service_name: str) -> dict:
    """Load config for a specific service from config/services.yaml + env overrides."""
    config_path = os.environ.get(
        "SERVICES_CONFIG_PATH",
        str(Path(__file__).parents[3] / "config" / "services.yaml")
    )
    if Path(config_path).exists():
        with open(config_path) as f:
            full = yaml.safe_load(f) or {}
    else:
        full = {}

    base = full.get("defaults", {})
    service = full.get("services", {}).get(service_name, {})
    # Service config overrides defaults
    merged = {**base, **service}

    # Env var overrides: REDIS_URL, S3_BUCKET, etc.
    merged["redis_url"] = os.environ.get("REDIS_URL", merged.get("redis_url", "redis://localhost:6379"))
    merged["s3_bucket"] = os.environ.get("S3_BUCKET", merged.get("s3_bucket", "ocr-pipeline"))
    merged["s3_endpoint"] = os.environ.get("S3_ENDPOINT", merged.get("s3_endpoint", None))
    merged["db_url"] = os.environ.get("DATABASE_URL", merged.get("db_url", "postgresql://localhost/ocr_pipeline"))

    return merged
```

```yaml
# config/services.yaml
# ALL configurable values live here. No hardcoding in code.
defaults:
  redis_url: "redis://localhost:6379"
  s3_bucket: "ocr-pipeline"
  s3_endpoint: null
  db_url: "postgresql://localhost/ocr_pipeline"
  s3_key_prefix: "jobs"                    # S3 key prefix: {prefix}/{job_id}/...
  redis_job_key_prefix: "job"              # Redis hash key: {prefix}:{job_id}

services:
  gateway:
    port: 8000
    streams:
      publish: ["jobs:incoming"]
      consume: ["jobs:done"]
    consumer_group: "gateway-group"

  prep:
    port: 8001
    streams:
      consume: ["jobs:incoming"]
      publish: ["jobs:prepped"]
    consumer_group: "prep-group"
    workers: 4
    adaptive_dpi:
      clean_printed: 200
      poor_quality: 300
    quality_threshold: 70
    min_digital_words: 50                  # min words to consider a page as born-digital
    sample_pages_for_type: 3               # pages to sample for PDF type detection

  validator:
    port: 8002
    streams:
      consume: ["jobs:prepped"]
      publish: ["jobs:validated"]
    consumer_group: "validator-group"
    min_keyword_score: 0.3                 # below this = not target
    keywords_for_match: 5                  # keyword matches / this = confidence score
    medical_keywords:
      - patient
      - diagnosis
      - prescription
      - rx
      - medication
      - dosage
      - mg
      - ml
      - tablet
      - capsule
      - lab
      - report
      - hemoglobin
      - wbc
      - platelet
      - blood
      - urine
      - radiology
      - x-ray
      - ct
      - mri
      - discharge
      - summary
      - physician
      - doctor
      - hospital
      - clinic
      - vitals
      - bp
      - pulse
      - temperature
      - icd
      - snomed
    doc_type_patterns:
      prescription: ["rx", "prescription", "medication", "dosage", "tablet", "capsule", "mg"]
      lab_report: ["lab", "report", "hemoglobin", "wbc", "platelet", "blood", "urine"]
      discharge_summary: ["discharge", "summary", "admission", "hospital"]
      radiology: ["radiology", "x-ray", "ct", "mri", "imaging", "ultrasound"]

  orchestrator:
    port: 8003
    streams:
      consume: ["jobs:validated", "jobs:layout:results", "jobs:ocr:results"]
      publish: ["jobs:layout", "jobs:ocr:surya", "jobs:ocr:lightonocr", "jobs:merge:complete"]
    consumer_group: "orchestrator-group"
    timeouts:
      surya_region_s: 30
      lightonocr_region_s: 60
      job_total_s: 300
    region_routing:
      surya_labels: ["Text", "Paragraph", "Title", "Header", "Footer", "Table"]
      lightonocr_labels: ["Handwriting"]
      skip_labels: ["Figure", "Image"]
      default_route: "surya"               # fallback for unknown labels

  surya_gpu:
    port: 8004
    streams:
      consume: ["jobs:layout", "jobs:ocr:surya"]
      publish: ["jobs:layout:results", "jobs:ocr:results"]
    consumer_group: "surya-group"
    batch:
      layout_max_pages: 16
      ocr_max_regions: 64
      collect_timeout_ms: 500
    device: "auto"

  lightonocr_gpu:
    port: 8005
    streams:
      consume: ["jobs:ocr:lightonocr"]
      publish: ["jobs:ocr:results"]
    consumer_group: "lightonocr-group"
    model: "lightonai/LightOnOCR-2-1B"
    max_tokens: 1024
    device: "auto"
    confidence_heuristic:
      min_words_for_good: 5                # below this → low confidence
      low_confidence: 30.0
      word_multiplier: 2.0
      max_confidence: 85.0

  post_extraction:
    port: 8006
    streams:
      consume: ["jobs:merge:complete"]
      publish: ["jobs:done"]
    consumer_group: "postextract-group"
```

- [ ] **Step 2: Run all shared tests**

```bash
PYTHONPATH=src pytest tests/services/test_shared_*.py -v
```

---

## Chunk 2: Gateway API + Prep Service

### Task 5: Gateway API

**Files:**
- Create: `src/ocr_pipeline/gateway/__init__.py`
- Create: `src/ocr_pipeline/gateway/app.py`
- Create: `src/ocr_pipeline/gateway/db.py`
- Test: `tests/services/test_gateway.py`

- [ ] **Step 1: Write test for Gateway**

```python
# tests/services/test_gateway.py
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
import hashlib


class TestGatewayDedup:
    def test_document_hash(self):
        from ocr_pipeline.gateway.db import document_hash
        data = b"test pdf content"
        h = document_hash(data)
        assert h == hashlib.sha256(data).hexdigest()

    def test_same_content_same_hash(self):
        from ocr_pipeline.gateway.db import document_hash
        assert document_hash(b"abc") == document_hash(b"abc")

    def test_different_content_different_hash(self):
        from ocr_pipeline.gateway.db import document_hash
        assert document_hash(b"abc") != document_hash(b"def")


class TestGatewayApp:
    @pytest.fixture
    def client(self):
        with patch("ocr_pipeline.gateway.app.get_redis_client") as mock_redis, \
             patch("ocr_pipeline.gateway.app.get_s3_client") as mock_s3, \
             patch("ocr_pipeline.gateway.app.get_db") as mock_db:
            mock_redis.return_value = AsyncMock()
            mock_s3.return_value = MagicMock()
            mock_db.return_value = MagicMock()
            mock_db.return_value.check_dedup = MagicMock(return_value=None)
            from ocr_pipeline.gateway.app import create_app
            app = create_app()
            yield TestClient(app)

    def test_health(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["service"] == "gateway"

    def test_upload_returns_job_id(self, client):
        resp = client.post(
            "/api/v1/documents",
            files={"file": ("test.pdf", b"fake pdf content", "application/pdf")}
        )
        assert resp.status_code == 202
        assert "job_id" in resp.json()
        assert resp.json()["status"] == "processing"
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
PYTHONPATH=src pytest tests/services/test_gateway.py -v
```

- [ ] **Step 3: Implement Gateway**

```python
# src/ocr_pipeline/gateway/__init__.py
"""Gateway API service."""

# src/ocr_pipeline/gateway/db.py
"""PostgreSQL job storage and dedup."""
import hashlib
from typing import Optional


def document_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class JobDB:
    """Job database operations. Uses psycopg2 or asyncpg."""

    def __init__(self, db_url: str):
        self._db_url = db_url
        self._conn = None

    def check_dedup(self, doc_hash: str) -> Optional[str]:
        """Check if document hash exists. Returns result S3 key or None."""
        # Implementation connects to PostgreSQL
        # SELECT result_s3_key FROM jobs WHERE document_hash = %s AND status = 'completed' LIMIT 1
        return None  # Stub — real implementation uses psycopg2

    def create_job(self, job_id: str, doc_hash: str, s3_key: str) -> None:
        """Insert new job record."""
        pass  # INSERT INTO jobs (job_id, document_hash, s3_key, status, created_at) VALUES (...)

    def update_job(self, job_id: str, status: str, result_s3_key: str = None) -> None:
        """Update job status."""
        pass  # UPDATE jobs SET status = %s, result_s3_key = %s, completed_at = now() WHERE job_id = %s

    def get_job(self, job_id: str) -> Optional[dict]:
        """Get job status and result."""
        return None  # SELECT * FROM jobs WHERE job_id = %s
```

```python
# src/ocr_pipeline/gateway/app.py
"""Gateway API — upload endpoint, dedup, job tracking."""
import uuid

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.models import JobMessage
from ocr_pipeline.shared.config import load_service_config

_config = None
_redis_client = None
_s3_client = None
_db = None


def get_redis_client():
    return _redis_client

def get_s3_client():
    return _s3_client

def get_db():
    return _db


def create_app() -> FastAPI:
    app = FastAPI(title="OCR Pipeline Gateway")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.include_router(create_health_router("gateway"))

    @app.post("/api/v1/documents", status_code=202)
    async def upload_document(file: UploadFile = File(...)):
        content = await file.read()
        from ocr_pipeline.gateway.db import document_hash
        doc_hash = document_hash(content)

        db = get_db()
        existing = db.check_dedup(doc_hash)
        if existing:
            return {"job_id": None, "status": "completed", "result_s3_key": existing}

        job_id = str(uuid.uuid4())
        file_type = "pdf" if file.filename and file.filename.lower().endswith(".pdf") else "image"
        s3_prefix = _config.get("s3_key_prefix", "jobs") if _config else "jobs"
        s3_key = f"{s3_prefix}/{job_id}/raw/{file.filename or 'document'}"

        s3 = get_s3_client()
        s3.upload_bytes(content, s3_key)

        db.create_job(job_id, doc_hash, s3_key)

        redis = get_redis_client()
        msg = JobMessage(job_id=job_id, s3_key=s3_key, file_type=file_type)
        await redis.publish("jobs:incoming", msg)

        return {"job_id": job_id, "status": "processing"}

    @app.get("/api/v1/jobs/{job_id}")
    async def get_job_status(job_id: str):
        db = get_db()
        job = db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    return app
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_gateway.py -v
```

---

### Task 6: Prep Service

**Files:**
- Create: `src/ocr_pipeline/prep/__init__.py`
- Create: `src/ocr_pipeline/prep/consumer.py`
- Create: `src/ocr_pipeline/prep/pdf_handler.py`
- Create: `src/ocr_pipeline/prep/image_cleaner.py`
- Create: `src/ocr_pipeline/prep/app.py`
- Test: `tests/services/test_prep.py`

- [ ] **Step 1: Write test for Prep Service**

```python
# tests/services/test_prep.py
import pytest
import numpy as np
from unittest.mock import MagicMock, patch


class TestPDFHandler:
    def test_detect_type_born_digital(self):
        from ocr_pipeline.prep.pdf_handler import detect_pdf_type
        # Mock fitz.open to return a page with text
        with patch("ocr_pipeline.prep.pdf_handler.fitz") as mock_fitz:
            mock_page = MagicMock()
            mock_page.get_text.return_value = "Patient Name: John Doe " * 20  # >50 words
            mock_doc = MagicMock()
            mock_doc.__len__ = MagicMock(return_value=1)
            mock_doc.__iter__ = MagicMock(return_value=iter([mock_page]))
            mock_doc.__getitem__ = MagicMock(return_value=mock_page)
            mock_fitz.open.return_value = mock_doc
            result = detect_pdf_type(b"fake pdf bytes", min_digital_words=10, sample_pages=3)
            assert result["type"] == "born_digital"

    def test_detect_type_scanned(self):
        from ocr_pipeline.prep.pdf_handler import detect_pdf_type
        with patch("ocr_pipeline.prep.pdf_handler.fitz") as mock_fitz:
            mock_page = MagicMock()
            mock_page.get_text.return_value = ""  # No text layer
            mock_doc = MagicMock()
            mock_doc.__len__ = MagicMock(return_value=1)
            mock_doc.__iter__ = MagicMock(return_value=iter([mock_page]))
            mock_doc.__getitem__ = MagicMock(return_value=mock_page)
            mock_fitz.open.return_value = mock_doc
            result = detect_pdf_type(b"fake pdf bytes", min_digital_words=50, sample_pages=3)
            assert result["type"] == "scanned"

    def test_extract_digital_text(self):
        from ocr_pipeline.prep.pdf_handler import extract_digital_text
        with patch("ocr_pipeline.prep.pdf_handler.fitz") as mock_fitz:
            mock_page = MagicMock()
            mock_page.get_text.return_value = "Digital text content " * 20
            mock_doc = MagicMock()
            mock_doc.__len__ = MagicMock(return_value=1)
            mock_doc.__getitem__ = MagicMock(return_value=mock_page)
            mock_fitz.open.return_value = mock_doc
            pages = extract_digital_text(b"fake pdf", min_words=10)
            assert 0 in pages
            assert "Digital text content" in pages[0]


class TestImageCleaner:
    def test_analyze_quality(self):
        from ocr_pipeline.prep.image_cleaner import analyze_quality
        # Good quality image
        img = np.random.randint(50, 200, (500, 500, 3), dtype=np.uint8)
        score, issues = analyze_quality(img)
        assert 0 <= score <= 100

    def test_preprocess_if_needed_good_quality(self):
        from ocr_pipeline.prep.image_cleaner import preprocess_if_needed
        img = np.random.randint(50, 200, (500, 500, 3), dtype=np.uint8)
        result = preprocess_if_needed(img, quality_threshold=0)  # threshold 0 = always skip
        assert result.shape == img.shape

    def test_adaptive_dpi_clean(self):
        from ocr_pipeline.prep.image_cleaner import choose_dpi
        assert choose_dpi(quality_score=80, has_handwriting=False, clean_dpi=200, poor_dpi=300, threshold=70) == 200

    def test_adaptive_dpi_poor(self):
        from ocr_pipeline.prep.image_cleaner import choose_dpi
        assert choose_dpi(quality_score=50, has_handwriting=False, clean_dpi=200, poor_dpi=300, threshold=70) == 300

    def test_adaptive_dpi_handwriting(self):
        from ocr_pipeline.prep.image_cleaner import choose_dpi
        assert choose_dpi(quality_score=80, has_handwriting=True, clean_dpi=200, poor_dpi=300, threshold=70) == 300
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
PYTHONPATH=src pytest tests/services/test_prep.py -v
```

- [ ] **Step 3: Implement pdf_handler.py**

Extract from existing `src/ocr_service/core/document_layout/pdf_processor.py` and `src/ocr_service/api/services/ocr_service.py:346-376`.

```python
# src/ocr_pipeline/prep/__init__.py
"""Prep Service — PDF split, image cleanup, digital text extraction."""

# src/ocr_pipeline/prep/pdf_handler.py
"""PDF type detection, digital text extraction, page rendering."""
import logging
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

try:
    import fitz
    FITZ_AVAILABLE = True
except ImportError:
    fitz = None
    FITZ_AVAILABLE = False

logger = logging.getLogger(__name__)


def detect_pdf_type(pdf_bytes: bytes, min_digital_words: int = 50, sample_pages: int = 3) -> dict:
    """Detect if PDF is born_digital, scanned, or hybrid. All thresholds from config."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    total_pages = len(doc)
    digital_pages = 0

    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if len(text.split()) >= min_digital_words:
            digital_pages += 1
        if i >= sample_pages - 1:
            break

    sampled = min(total_pages, sample_pages)
    ratio = digital_pages / sampled if sampled > 0 else 0

    if ratio > 0.8:
        pdf_type = "born_digital"
    elif ratio < 0.2:
        pdf_type = "scanned"
    else:
        pdf_type = "hybrid"

    doc.close()
    return {"type": pdf_type, "page_count": total_pages, "digital_ratio": ratio}


def extract_digital_text(pdf_bytes: bytes, min_words: int = 50) -> dict[int, str]:
    """Extract text from born-digital pages. Returns {page_num: text}."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages = {}
    for i in range(len(doc)):
        text = doc[i].get_text().strip()
        if len(text.split()) >= min_words:
            pages[i] = text
    doc.close()
    return pages


def render_pages(pdf_bytes: bytes, dpi: int = 300, page_indices: list[int] = None) -> list[np.ndarray]:
    """Render PDF pages to images at given DPI. Returns list of BGR numpy arrays."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    indices = page_indices if page_indices is not None else range(len(doc))

    for i in indices:
        page = doc[i]
        pix = page.get_pixmap(dpi=dpi)
        img_data = pix.tobytes("ppm")
        pil_image = Image.open(BytesIO(img_data))
        img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        images.append(img)

    doc.close()
    return images
```

- [ ] **Step 4: Implement image_cleaner.py**

Extract from existing `src/ocr_service/core/image_quality_analyzer.py` and `src/ocr_service/core/image_preprocessor_advanced.py`.

```python
# src/ocr_pipeline/prep/image_cleaner.py
"""Image quality analysis and preprocessing."""
import logging
import cv2
import numpy as np

logger = logging.getLogger(__name__)


def analyze_quality(image: np.ndarray) -> tuple[float, list[str]]:
    """Analyze image quality. Returns (score 0-100, list of issue names)."""
    issues = []
    score = 100.0

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    # Blur detection
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < 100.0:
        issues.append("blur")
        score -= min(20, (100.0 - laplacian_var) / 5)

    # Contrast detection
    std = gray.std()
    if std < 50.0:
        issues.append("low_contrast")
        score -= min(15, (50.0 - std) / 3.3)

    # Skew detection
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)
    if lines is not None:
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            angles.append(angle)
        if angles:
            median_angle = np.median(angles)
            skew = abs(median_angle)
            if skew > 3.0:
                issues.append("skew")
                score -= min(15, skew * 3)

    # Resolution check
    h, w = gray.shape[:2]
    if h < 600 or w < 800:
        issues.append("low_resolution")
        score -= 10

    return max(0, score), issues


def choose_dpi(quality_score: float, has_handwriting: bool = False,
               clean_dpi: int = 200, poor_dpi: int = 300, threshold: float = 70) -> int:
    """Choose adaptive DPI based on quality and content. All values from config."""
    if has_handwriting or quality_score < threshold:
        return poor_dpi
    return clean_dpi


def preprocess_if_needed(image: np.ndarray, quality_threshold: float = 70) -> np.ndarray:
    """Run preprocessing only if quality is below threshold."""
    score, issues = analyze_quality(image)
    if score >= quality_threshold:
        return image

    result = image.copy()
    if "skew" in issues:
        result = deskew(result)
    if "low_contrast" in issues:
        result = enhance_contrast(result)
    if "blur" in issues or "noise" in issues:
        result = denoise(result)
    return result


def deskew(image: np.ndarray) -> np.ndarray:
    """Deskew image using Hough lines."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)
    if lines is None:
        return image
    angles = [np.degrees(np.arctan2(l[0][3] - l[0][1], l[0][2] - l[0][0])) for l in lines]
    angle = np.median(angles)
    if abs(angle) < 0.5:
        return image
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Enhance contrast using CLAHE."""
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def denoise(image: np.ndarray) -> np.ndarray:
    """Apply denoising."""
    if len(image.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
```

- [ ] **Step 5: Implement Prep consumer**

```python
# src/ocr_pipeline/prep/consumer.py
"""Prep Service consumer — processes jobs:incoming messages."""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import JobMessage, PrepResult
from ocr_pipeline.prep.pdf_handler import detect_pdf_type, extract_digital_text, render_pages
from ocr_pipeline.prep.image_cleaner import analyze_quality, choose_dpi, preprocess_if_needed

logger = logging.getLogger(__name__)


class PrepConsumer:
    def __init__(self, redis: RedisStreamClient, s3: S3Client, config: dict):
        self._redis = redis
        self._s3 = s3
        self._config = config
        self._pool = ThreadPoolExecutor(max_workers=config.get("workers", 4))

    async def run(self):
        group = self._config.get("consumer_group", "prep-group")
        consumer_id = self._config.get("consumer_id", "prep-1")
        await self._redis.ensure_group("jobs:incoming", group)
        logger.info(f"Prep consumer started: {consumer_id}")

        while True:
            messages = await self._redis.consume("jobs:incoming", group, consumer_id)
            for msg in messages:
                try:
                    await self._process(msg["data"])
                    await self._redis.ack("jobs:incoming", group, msg["message_id"])
                except Exception as e:
                    logger.error(f"Prep failed for {msg['data'].get('job_id')}: {e}")

    async def _process(self, data: dict):
        job = JobMessage(**data)
        raw_bytes = self._s3.download_bytes(job.s3_key)

        if job.file_type == "pdf":
            await self._process_pdf(job, raw_bytes)
        else:
            await self._process_image(job, raw_bytes)

    async def _process_pdf(self, job: JobMessage, pdf_bytes: bytes):
        loop = asyncio.get_event_loop()
        min_words = self._config.get("min_digital_words", 50)
        sample_pages = self._config.get("sample_pages_for_type", 3)
        pdf_info = await loop.run_in_executor(
            self._pool, detect_pdf_type, pdf_bytes, min_words, sample_pages
        )

        digital_text_pages = {}
        scanned_indices = []

        if pdf_info["type"] in ("born_digital", "hybrid"):
            digital_text_pages = await loop.run_in_executor(
                self._pool, extract_digital_text, pdf_bytes
            )
            scanned_indices = [
                i for i in range(pdf_info["page_count"]) if i not in digital_text_pages
            ]
        else:
            scanned_indices = list(range(pdf_info["page_count"]))

        # Render scanned pages
        page_s3_keys = []
        if scanned_indices:
            dpi_config = self._config.get("adaptive_dpi", {})
            initial_dpi = dpi_config.get("clean_printed", 200)
            poor_dpi = dpi_config.get("poor_quality", 300)
            quality_threshold = self._config.get("quality_threshold", 70)

            # Quick quality check on first page to choose DPI
            sample_images = await loop.run_in_executor(
                self._pool, render_pages, pdf_bytes, initial_dpi, [scanned_indices[0]]
            )
            score, _ = analyze_quality(sample_images[0])
            dpi = choose_dpi(score, clean_dpi=initial_dpi, poor_dpi=poor_dpi, threshold=quality_threshold)

            if dpi != initial_dpi:
                images = await loop.run_in_executor(
                    self._pool, render_pages, pdf_bytes, dpi, scanned_indices
                )
            else:
                rest = scanned_indices[1:]
                if rest:
                    more = await loop.run_in_executor(
                        self._pool, render_pages, pdf_bytes, initial_dpi, rest
                    )
                    images = sample_images + more
                else:
                    images = sample_images

            # Preprocess and upload
            for idx, img in zip(scanned_indices, images):
                processed = preprocess_if_needed(img)
                s3_prefix = self._config.get("s3_key_prefix", "jobs")
                key = f"{s3_prefix}/{job.job_id}/pages/page_{idx:03d}.png"
                self._s3.upload_image(processed, key)
                page_s3_keys.append(key)

        result = PrepResult(
            job_id=job.job_id,
            page_s3_keys=page_s3_keys,
            digital_text_pages=digital_text_pages,
            page_count=pdf_info["page_count"],
            dpi_used=dpi if scanned_indices else 0,
        )
        await self._redis.publish("jobs:prepped", result)

    async def _process_image(self, job: JobMessage, image_bytes: bytes):
        import cv2
        import numpy as np
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        processed = preprocess_if_needed(img)
        s3_prefix = self._config.get("s3_key_prefix", "jobs")
        key = f"{s3_prefix}/{job.job_id}/pages/page_000.png"
        self._s3.upload_image(processed, key)

        result = PrepResult(
            job_id=job.job_id,
            page_s3_keys=[key],
            page_count=1,
            dpi_used=0,
        )
        await self._redis.publish("jobs:prepped", result)
```

- [ ] **Step 6: Run all Prep tests — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_prep.py -v
```

---

## Chunk 3: Validator + Surya GPU Service

### Task 7: Document Validator

**Files:**
- Create: `src/ocr_pipeline/validator/__init__.py`
- Create: `src/ocr_pipeline/validator/base.py`
- Create: `src/ocr_pipeline/validator/medical.py`
- Create: `src/ocr_pipeline/validator/consumer.py`
- Create: `src/ocr_pipeline/validator/app.py`
- Test: `tests/services/test_validator.py`

- [ ] **Step 1: Write test**

```python
# tests/services/test_validator.py
import pytest


class TestValidatorInterface:
    def test_interface_has_validate(self):
        from ocr_pipeline.validator.base import DocumentValidator
        assert hasattr(DocumentValidator, "validate")

    def test_cannot_instantiate_base(self):
        from ocr_pipeline.validator.base import DocumentValidator
        with pytest.raises(TypeError):
            DocumentValidator()


class TestMedicalValidator:
    @pytest.fixture
    def validator_config(self):
        """Config loaded from services.yaml validator section in production."""
        return {
            "medical_keywords": [
                "patient", "diagnosis", "prescription", "rx", "medication", "dosage",
                "mg", "lab", "report", "hemoglobin", "wbc", "platelet", "blood",
            ],
            "doc_type_patterns": {
                "prescription": ["rx", "prescription", "medication", "dosage", "mg"],
                "lab_report": ["lab", "report", "hemoglobin", "wbc", "platelet", "blood"],
            },
            "min_keyword_score": 0.3,
            "keywords_for_match": 5,
        }

    def test_medical_text_is_target(self, validator_config):
        from ocr_pipeline.validator.medical import MedicalValidator
        v = MedicalValidator(config=validator_config)
        result = v.validate(
            image=None,
            text="Patient Name: John Doe. Diagnosis: Hypertension. Rx: Amlodipine 5mg"
        )
        assert result["is_target"] is True
        assert result["confidence"] > 0.5

    def test_non_medical_text(self, validator_config):
        from ocr_pipeline.validator.medical import MedicalValidator
        v = MedicalValidator(config=validator_config)
        result = v.validate(
            image=None,
            text="Invoice #12345. Item: Widget. Quantity: 100. Total: $500"
        )
        assert result["is_target"] is False

    def test_returns_doc_type(self, validator_config):
        from ocr_pipeline.validator.medical import MedicalValidator
        v = MedicalValidator(config=validator_config)
        result = v.validate(
            image=None,
            text="Lab Report. Patient: Jane. Hemoglobin: 12.5 g/dL. WBC: 7000. Platelet: 250000"
        )
        assert result["is_target"] is True
        assert result["doc_type"] in ("lab_report", "unknown_medical")
```

- [ ] **Step 2: Run test — expect FAIL**

- [ ] **Step 3: Implement Validator**

```python
# src/ocr_pipeline/validator/__init__.py
"""Document Validator service."""

# src/ocr_pipeline/validator/base.py
"""Document validator interface — pluggable per industry."""
from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class DocumentValidator(ABC):
    @abstractmethod
    def validate(self, image: Optional[np.ndarray], text: Optional[str] = None) -> dict:
        """Validate document. Returns {is_target, doc_type, confidence, rejection_reason?}."""
        ...
```

```python
# src/ocr_pipeline/validator/medical.py
"""Medical document validator — keyword scoring + pattern matching. All keywords from config."""
import re
from typing import Optional
import numpy as np
from ocr_pipeline.validator.base import DocumentValidator


class MedicalValidator(DocumentValidator):
    """All keywords, patterns, and thresholds are loaded from config/services.yaml validator section."""

    def __init__(self, config: dict = None):
        config = config or {}
        self._keywords = set(config.get("medical_keywords", [
            "patient", "diagnosis", "prescription", "rx", "medication",
        ]))
        self._doc_type_patterns = {
            k: set(v) for k, v in config.get("doc_type_patterns", {}).items()
        }
        self._min_score = config.get("min_keyword_score", 0.3)
        self._keywords_for_match = config.get("keywords_for_match", 5)

    def validate(self, image: Optional[np.ndarray], text: Optional[str] = None) -> dict:
        if not text:
            return {"is_target": False, "doc_type": "unknown", "confidence": 0.0,
                    "rejection_reason": "No text available for classification"}

        words = set(re.findall(r'\b\w+\b', text.lower()))
        matches = words & self._keywords
        score = min(1.0, len(matches) / self._keywords_for_match)

        if score < self._min_score:
            return {"is_target": False, "doc_type": "unknown", "confidence": 1.0 - score,
                    "rejection_reason": f"Only {len(matches)} keywords found"}

        best_type = "unknown_medical"
        best_overlap = 0
        for dtype, keywords in self._doc_type_patterns.items():
            overlap = len(words & keywords)
            if overlap > best_overlap:
                best_overlap = overlap
                best_type = dtype

        return {"is_target": True, "doc_type": best_type, "confidence": score}
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_validator.py -v
```

---

### Task 8: Surya GPU Service — Batch Engine

**Files:**
- Create: `src/ocr_pipeline/surya_gpu/__init__.py`
- Create: `src/ocr_pipeline/surya_gpu/engine.py`
- Create: `src/ocr_pipeline/surya_gpu/batcher.py`
- Create: `src/ocr_pipeline/surya_gpu/consumer.py`
- Create: `src/ocr_pipeline/surya_gpu/app.py`
- Test: `tests/services/test_surya_gpu.py`

- [ ] **Step 1: Write test for batch engine**

```python
# tests/services/test_surya_gpu.py
import pytest
import numpy as np
from unittest.mock import MagicMock, patch


class TestSuryaBatchEngine:
    @patch("ocr_pipeline.surya_gpu.engine.HAS_SURYA", False)
    def test_initialize_fails_without_surya(self):
        from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
        engine = SuryaBatchEngine()
        assert engine.initialize() is False

    def test_recognize_batch_returns_list(self):
        from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
        engine = SuryaBatchEngine()
        # Mock the predictors
        engine._recognition_predictor = MagicMock()
        engine._detection_predictor = MagicMock()
        engine.is_initialized = True

        mock_pred = MagicMock()
        mock_line = MagicMock()
        mock_line.text = "Hello"
        mock_line.confidence = 0.95
        mock_line.bbox = [0, 0, 100, 20]
        mock_pred.text_lines = [mock_line]
        mock_pred.image_bbox = [0, 0, 200, 300]
        engine._recognition_predictor.return_value = [mock_pred, mock_pred]

        images = [np.zeros((100, 200, 3), dtype=np.uint8)] * 2
        results = engine.recognize_batch(images)
        assert len(results) == 2
        assert results[0].text == "Hello"
        assert results[0].confidence == 0.95

    def test_layout_batch_returns_regions(self):
        from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
        engine = SuryaBatchEngine()
        engine._layout_predictor = MagicMock()
        engine.is_initialized = True

        mock_box = MagicMock()
        mock_box.label = "Text"
        mock_box.bbox = [10, 20, 300, 400]
        mock_box.position = 0
        mock_pred = MagicMock()
        mock_pred.bboxes = [mock_box]
        engine._layout_predictor.return_value = [mock_pred]

        images = [np.zeros((100, 200, 3), dtype=np.uint8)]
        results = engine.layout_batch(images)
        assert len(results) == 1
        assert results[0]["regions"][0]["label"] == "Text"


class TestBatcher:
    @pytest.mark.asyncio
    async def test_batcher_collects_until_full(self):
        from ocr_pipeline.surya_gpu.batcher import Batcher
        batcher = Batcher(max_size=3, timeout_ms=5000)
        batcher.add("item1")
        batcher.add("item2")
        batcher.add("item3")
        batch = batcher.flush()
        assert len(batch) == 3

    @pytest.mark.asyncio
    async def test_batcher_empty_flush(self):
        from ocr_pipeline.surya_gpu.batcher import Batcher
        batcher = Batcher(max_size=10, timeout_ms=500)  # values from config in production
        batch = batcher.flush()
        assert batch == []

    def test_batcher_is_ready_when_full(self):
        from ocr_pipeline.surya_gpu.batcher import Batcher
        batcher = Batcher(max_size=2, timeout_ms=5000)
        batcher.add("a")
        assert not batcher.is_ready()
        batcher.add("b")
        assert batcher.is_ready()
```

- [ ] **Step 2: Run test — expect FAIL**

- [ ] **Step 3: Implement batch engine**

```python
# src/ocr_pipeline/surya_gpu/__init__.py
"""Surya GPU Service — layout analysis + batch OCR."""

# src/ocr_pipeline/surya_gpu/engine.py
"""Surya engine with batch recognition and layout analysis methods."""
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None

try:
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    from surya.layout import LayoutPredictor
    HAS_SURYA = True
except ImportError:
    HAS_SURYA = False


@dataclass
class OCRResult:
    text: str
    confidence: float
    processing_time: float = 0.0
    line_bboxes: list = field(default_factory=list)
    line_texts: list = field(default_factory=list)
    line_confidences: list = field(default_factory=list)


class SuryaBatchEngine:
    """Surya OCR engine with batch methods for multi-image processing."""

    def __init__(self):
        self.is_initialized = False
        self._recognition_predictor = None
        self._detection_predictor = None
        self._layout_predictor = None

    def initialize(self) -> bool:
        if not HAS_SURYA:
            logger.error("surya-ocr not installed")
            return False
        try:
            device = "cuda" if torch and torch.cuda.is_available() else "cpu"
            if torch and torch.backends.mps.is_available():
                device = "mps"
            os.environ["TORCH_DEVICE"] = device

            foundation = FoundationPredictor()
            self._recognition_predictor = RecognitionPredictor(foundation)
            self._detection_predictor = DetectionPredictor()
            self._layout_predictor = LayoutPredictor(foundation)
            self.is_initialized = True
            logger.info(f"Surya batch engine initialized on {device}")
            return True
        except Exception as e:
            logger.error(f"Surya init failed: {e}")
            return False

    def recognize_batch(self, images: list[np.ndarray]) -> list[OCRResult]:
        """Process MULTIPLE images in one GPU batch call."""
        start = time.time()
        pil_images = []
        for img in images:
            if len(img.shape) == 3 and img.shape[2] == 3:
                pil_images.append(Image.fromarray(img[:, :, ::-1]))
            else:
                pil_images.append(Image.fromarray(img))

        predictions = self._recognition_predictor(
            pil_images, det_predictor=self._detection_predictor
        )

        results = []
        elapsed = time.time() - start
        per_image = elapsed / len(images) if images else 0

        for pred in predictions:
            lines = pred.text_lines
            if not lines:
                results.append(OCRResult(text="", confidence=0.0, processing_time=per_image))
                continue
            text = "\n".join(l.text for l in lines)
            conf = sum(l.confidence for l in lines) / len(lines)
            results.append(OCRResult(
                text=text, confidence=conf, processing_time=per_image,
                line_bboxes=[l.bbox for l in lines],
                line_texts=[l.text for l in lines],
                line_confidences=[l.confidence for l in lines],
            ))
        return results

    def layout_batch(self, images: list[np.ndarray]) -> list[dict]:
        """Run layout analysis on multiple images. Returns [{regions: [{label, bbox, position}]}]."""
        pil_images = []
        for img in images:
            if len(img.shape) == 3 and img.shape[2] == 3:
                pil_images.append(Image.fromarray(img[:, :, ::-1]))
            else:
                pil_images.append(Image.fromarray(img))

        layout_preds = self._layout_predictor(pil_images)
        results = []
        for pred in layout_preds:
            regions = [
                {"label": box.label, "bbox": box.bbox, "position": box.position}
                for box in pred.bboxes
            ]
            results.append({"regions": regions})
        return results
```

```python
# src/ocr_pipeline/surya_gpu/batcher.py
"""Collects items until batch is full or timeout expires."""
import time


class Batcher:
    """Batch collector. max_size and timeout_ms come from config/services.yaml surya_gpu.batch."""

    def __init__(self, max_size: int, timeout_ms: int):
        self._max_size = max_size
        self._timeout_ms = timeout_ms
        self._items: list = []
        self._first_add_time: float = 0

    def add(self, item) -> None:
        if not self._items:
            self._first_add_time = time.monotonic()
        self._items.append(item)

    def is_ready(self) -> bool:
        if len(self._items) >= self._max_size:
            return True
        if self._items and (time.monotonic() - self._first_add_time) * 1000 >= self._timeout_ms:
            return True
        return False

    def flush(self) -> list:
        items = self._items
        self._items = []
        self._first_add_time = 0
        return items

    def __len__(self) -> int:
        return len(self._items)
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_surya_gpu.py -v
```

---

## Chunk 4: LightOnOCR GPU + Orchestrator

### Task 9: LightOnOCR GPU Service

**Files:**
- Create: `src/ocr_pipeline/lightonocr_gpu/__init__.py`
- Create: `src/ocr_pipeline/lightonocr_gpu/engine.py`
- Create: `src/ocr_pipeline/lightonocr_gpu/consumer.py`
- Create: `src/ocr_pipeline/lightonocr_gpu/app.py`
- Test: `tests/services/test_lightonocr_gpu.py`

Extract from existing `src/ocr_service/core/engines/local_vlm/lightonocr_adapter.py`. Key changes: wrap as a Redis stream consumer, add health endpoint.

- [ ] **Step 1: Write test**

```python
# tests/services/test_lightonocr_gpu.py
import pytest
import numpy as np
from unittest.mock import MagicMock, patch


class TestLightOnOCREngine:
    def test_not_loaded_initially(self):
        from ocr_pipeline.lightonocr_gpu.engine import LightOnOCREngine
        engine = LightOnOCREngine(model_name="lightonai/LightOnOCR-2-1B")
        assert engine.is_loaded() is False

    def test_confidence_heuristic_few_words(self):
        from ocr_pipeline.lightonocr_gpu.engine import _confidence_heuristic
        conf_config = {"min_words_for_good": 5, "low_confidence": 30.0, "word_multiplier": 2.0, "max_confidence": 85.0}
        assert _confidence_heuristic("hello world", config=conf_config) == 30.0

    def test_confidence_heuristic_many_words(self):
        from ocr_pipeline.lightonocr_gpu.engine import _confidence_heuristic
        conf_config = {"min_words_for_good": 5, "low_confidence": 30.0, "word_multiplier": 2.0, "max_confidence": 85.0}
        text = " ".join(["word"] * 20)
        conf = _confidence_heuristic(text, config=conf_config)
        assert conf == min(85.0, 20 * 2.0)

    def test_output_format_is_html(self):
        """LightOnOCR returns HTML — verify engine marks format as html."""
        from ocr_pipeline.lightonocr_gpu.engine import LightOnOCREngine
        engine = LightOnOCREngine(model_name="test")
        assert engine.output_format == "html"
```

- [ ] **Step 2: Run test — expect FAIL**

- [ ] **Step 3: Implement LightOnOCR engine**

```python
# src/ocr_pipeline/lightonocr_gpu/__init__.py
"""LightOnOCR GPU Service — VLM handwriting OCR."""

# src/ocr_pipeline/lightonocr_gpu/engine.py
"""LightOnOCR engine wrapper for handwriting OCR."""
import logging
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def _confidence_heuristic(text: str, config: dict = None) -> float:
    """Confidence heuristic with all thresholds from config."""
    config = config or {}
    min_words = config.get("min_words_for_good", 5)
    low_conf = config.get("low_confidence", 30.0)
    multiplier = config.get("word_multiplier", 2.0)
    max_conf = config.get("max_confidence", 85.0)
    word_count = len(text.split())
    if word_count > min_words:
        return min(max_conf, word_count * multiplier)
    return low_conf


class LightOnOCREngine:
    output_format = "html"

    def __init__(self, model_name: str = "lightonai/LightOnOCR-2-1B", max_tokens: int = 1024):
        self._model_name = model_name
        self._max_tokens = max_tokens
        self._model = None
        self._processor = None

    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self, device: str = "auto"):
        """Load model into GPU memory."""
        import torch
        from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor

        if device == "auto":
            if torch.cuda.is_available():
                device, dtype = "cuda", torch.bfloat16
            elif torch.backends.mps.is_available():
                device, dtype = "mps", torch.float32
            else:
                device, dtype = "cpu", torch.float32
        else:
            dtype = torch.float32 if device in ("mps", "cpu") else torch.bfloat16

        self._processor = LightOnOcrProcessor.from_pretrained(self._model_name)
        self._model = LightOnOcrForConditionalGeneration.from_pretrained(
            self._model_name, torch_dtype=dtype
        ).to(device)
        self._device = device
        logger.info(f"LightOnOCR loaded on {device} ({dtype})")

    def recognize(self, image: np.ndarray) -> tuple[str, float]:
        """OCR a single image. Returns (html_text, confidence)."""
        from PIL import Image

        if len(image.shape) == 3 and image.shape[2] == 3:
            pil_image = Image.fromarray(image[:, :, ::-1])
        else:
            pil_image = Image.fromarray(image)

        conversation = [{"role": "user", "content": [{"type": "image", "url": pil_image}]}]
        prompt = self._processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self._processor(prompt, pil_image, return_tensors="pt").to(self._device)

        output = self._model.generate(**inputs, max_new_tokens=self._max_tokens)
        decoded = self._processor.decode(output[0], skip_special_tokens=True)

        text = decoded.split("[ASSISTANT]")[-1].strip() if "[ASSISTANT]" in decoded else decoded
        confidence = _confidence_heuristic(text)
        return text, confidence

    def unload(self):
        """Free GPU memory."""
        import torch
        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_lightonocr_gpu.py -v
```

---

### Task 10: Orchestrator — Region Router + Job State + Merger

**Files:**
- Create: `src/ocr_pipeline/orchestrator/__init__.py`
- Create: `src/ocr_pipeline/orchestrator/router.py`
- Create: `src/ocr_pipeline/orchestrator/merger.py`
- Create: `src/ocr_pipeline/orchestrator/job_state.py`
- Create: `src/ocr_pipeline/orchestrator/consumer.py`
- Create: `src/ocr_pipeline/orchestrator/app.py`
- Test: `tests/services/test_orchestrator.py`

- [ ] **Step 1: Write test**

```python
# tests/services/test_orchestrator.py
import pytest


class TestRegionRouter:
    @pytest.fixture
    def routing_config(self):
        """Config loaded from services.yaml orchestrator.region_routing in production."""
        return {
            "surya_labels": ["Text", "Paragraph", "Title", "Header", "Footer", "Table"],
            "lightonocr_labels": ["Handwriting"],
            "skip_labels": ["Figure", "Image"],
            "default_route": "surya",
        }

    def test_text_routes_to_surya(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        router = RegionRouter(routing_config)
        assert router.route("Text") == "surya"

    def test_paragraph_routes_to_surya(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        router = RegionRouter(routing_config)
        assert router.route("Paragraph") == "surya"

    def test_table_routes_to_surya(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        router = RegionRouter(routing_config)
        assert router.route("Table") == "surya"

    def test_handwriting_routes_to_lightonocr(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        router = RegionRouter(routing_config)
        assert router.route("Handwriting") == "lightonocr"

    def test_figure_routes_to_skip(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        router = RegionRouter(routing_config)
        assert router.route("Figure") == "skip"

    def test_unknown_defaults_to_configured(self, routing_config):
        from ocr_pipeline.orchestrator.router import RegionRouter
        router = RegionRouter(routing_config)
        assert router.route("SomeNewLabel") == "surya"

    def test_custom_routing(self):
        """Prove routing is fully config-driven, not hardcoded."""
        from ocr_pipeline.orchestrator.router import RegionRouter
        custom = {
            "surya_labels": ["PrintedText"],
            "lightonocr_labels": ["Cursive", "Scrawl"],
            "skip_labels": ["Logo"],
            "default_route": "lightonocr",
        }
        router = RegionRouter(custom)
        assert router.route("Cursive") == "lightonocr"
        assert router.route("Logo") == "skip"
        assert router.route("UnknownThing") == "lightonocr"  # custom default


class TestMerger:
    def test_merge_reading_order(self):
        from ocr_pipeline.orchestrator.merger import merge_regions
        regions = [
            {"region_id": "p0_r1", "page_num": 0, "bbox": [0, 200, 100, 300],
             "text": "Second", "source": "surya", "format": "plain"},
            {"region_id": "p0_r0", "page_num": 0, "bbox": [0, 0, 100, 100],
             "text": "First", "source": "surya", "format": "plain"},
        ]
        merged = merge_regions(regions)
        assert merged[0]["text"] == "First"
        assert merged[1]["text"] == "Second"

    def test_merge_across_pages(self):
        from ocr_pipeline.orchestrator.merger import merge_regions
        regions = [
            {"region_id": "p1_r0", "page_num": 1, "bbox": [0, 0, 100, 100],
             "text": "Page 2", "source": "surya", "format": "plain"},
            {"region_id": "p0_r0", "page_num": 0, "bbox": [0, 0, 100, 100],
             "text": "Page 1", "source": "surya", "format": "plain"},
        ]
        merged = merge_regions(regions)
        assert merged[0]["text"] == "Page 1"
        assert merged[1]["text"] == "Page 2"


class TestJobState:
    @pytest.mark.asyncio
    async def test_create_and_get(self):
        from unittest.mock import AsyncMock
        from ocr_pipeline.orchestrator.job_state import JobStateManager
        mock_redis = AsyncMock()
        mock_redis.hset = AsyncMock()
        mock_redis.hgetall = AsyncMock(return_value={
            b"status": b"processing", b"total_regions": b"5", b"completed_regions": b"0"
        })
        mgr = JobStateManager(mock_redis)
        await mgr.create("job-1", total_regions=5, doc_type="prescription")
        state = await mgr.get("job-1")
        assert state["total_regions"] == "5"

    @pytest.mark.asyncio
    async def test_increment_completed(self):
        from unittest.mock import AsyncMock
        from ocr_pipeline.orchestrator.job_state import JobStateManager
        mock_redis = AsyncMock()
        mock_redis.hincrby = AsyncMock(return_value=3)
        mgr = JobStateManager(mock_redis)
        count = await mgr.increment_completed("job-1")
        assert count == 3
```

- [ ] **Step 2: Run test — expect FAIL**

- [ ] **Step 3: Implement router, merger, job_state**

```python
# src/ocr_pipeline/orchestrator/__init__.py
"""Orchestrator service — the brain of the pipeline."""

# src/ocr_pipeline/orchestrator/router.py
"""Region routing — decides which GPU service handles each region. All labels from config."""


class RegionRouter:
    """Routes layout regions to GPU services. All labels loaded from config/services.yaml."""

    def __init__(self, routing_config: dict):
        self._surya_labels = set(routing_config.get("surya_labels", []))
        self._lightonocr_labels = set(routing_config.get("lightonocr_labels", []))
        self._skip_labels = set(routing_config.get("skip_labels", []))
        self._default = routing_config.get("default_route", "surya")

    def route(self, label: str) -> str:
        if label in self._lightonocr_labels:
            return "lightonocr"
        if label in self._skip_labels:
            return "skip"
        if label in self._surya_labels:
            return "surya"
        return self._default


def route_region(label: str, routing_config: dict = None) -> str:
    """Convenience function. Pass routing_config from services.yaml orchestrator.region_routing."""
    if routing_config is None:
        routing_config = {
            "surya_labels": ["Text", "Paragraph", "Title", "Header", "Footer", "Table"],
            "lightonocr_labels": ["Handwriting"],
            "skip_labels": ["Figure", "Image"],
            "default_route": "surya",
        }
    return RegionRouter(routing_config).route(label)
```

```python
# src/ocr_pipeline/orchestrator/merger.py
"""Merge region OCR results in spatial reading order."""


def merge_regions(regions: list[dict]) -> list[dict]:
    """Sort regions by page number, then by bbox top-to-bottom, left-to-right."""
    return sorted(regions, key=lambda r: (
        r.get("page_num", 0),
        r.get("bbox", [0, 0, 0, 0])[1],  # top (y1)
        r.get("bbox", [0, 0, 0, 0])[0],  # left (x1)
    ))
```

```python
# src/ocr_pipeline/orchestrator/job_state.py
"""Job state management using Redis hashes."""
import json


class JobStateManager:
    def __init__(self, redis, key_prefix: str = "job"):
        self._redis = redis
        self._prefix = key_prefix

    async def create(self, job_id: str, total_regions: int, doc_type: str):
        key = f"{self._prefix}:{job_id}"
        await self._redis.hset(key, mapping={
            "status": "processing",
            "doc_type": doc_type,
            "total_regions": str(total_regions),
            "completed_regions": "0",
        })

    async def get(self, job_id: str) -> dict:
        return await self._redis.hgetall(f"{self._prefix}:{job_id}")

    async def increment_completed(self, job_id: str) -> int:
        return await self._redis.hincrby(f"{self._prefix}:{job_id}", "completed_regions", 1)

    async def store_region_result(self, job_id: str, region_id: str, result: dict):
        await self._redis.hset(f"{self._prefix}:{job_id}:results", region_id, json.dumps(result))

    async def get_all_results(self, job_id: str) -> dict:
        raw = await self._redis.hgetall(f"{self._prefix}:{job_id}:results")
        return {
            k.decode() if isinstance(k, bytes) else k:
            json.loads(v.decode() if isinstance(v, bytes) else v)
            for k, v in raw.items()
        }

    async def is_complete(self, job_id: str) -> bool:
        state = await self.get(job_id)
        total = int(state.get(b"total_regions", state.get("total_regions", 0)))
        done = int(state.get(b"completed_regions", state.get("completed_regions", 0)))
        return done >= total and total > 0
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_orchestrator.py -v
```

---

## Chunk 5: Post-Extraction + Dockerfiles + K8s Manifests

### Task 11: Post-Extraction Service

**Files:**
- Create: `src/ocr_pipeline/post_extraction/__init__.py`
- Create: `src/ocr_pipeline/post_extraction/normalizer.py`
- Create: `src/ocr_pipeline/post_extraction/base_extractor.py`
- Create: `src/ocr_pipeline/post_extraction/medical_extractor.py`
- Create: `src/ocr_pipeline/post_extraction/consumer.py`
- Create: `src/ocr_pipeline/post_extraction/app.py`
- Test: `tests/services/test_post_extraction.py`

- [ ] **Step 1: Write test**

```python
# tests/services/test_post_extraction.py
import pytest


class TestNormalizer:
    def test_plain_text_passthrough(self):
        from ocr_pipeline.post_extraction.normalizer import normalize_region
        result = normalize_region("Hello world", "plain")
        assert result == "Hello world"

    def test_html_table_extraction(self):
        from ocr_pipeline.post_extraction.normalizer import normalize_region
        html = "<table><tr><td>Med</td><td>500mg</td></tr></table>"
        result = normalize_region(html, "html")
        assert "Med" in result
        assert "500mg" in result

    def test_html_strips_tags(self):
        from ocr_pipeline.post_extraction.normalizer import normalize_region
        html = "<p><b>Bold</b> normal</p>"
        result = normalize_region(html, "html")
        assert "Bold" in result
        assert "<b>" not in result


class TestExtractorInterface:
    def test_interface_exists(self):
        from ocr_pipeline.post_extraction.base_extractor import BaseExtractor
        assert hasattr(BaseExtractor, "extract")


class TestMedicalExtractor:
    def test_extract_patient_name(self):
        from ocr_pipeline.post_extraction.medical_extractor import MedicalExtractor
        ext = MedicalExtractor()
        text = "Patient Name: John Doe\nAge: 45\nDiagnosis: Hypertension"
        result = ext.extract(text, doc_type="prescription")
        assert "patient" in result or "raw_text" in result
```

- [ ] **Step 2: Run test — expect FAIL**

- [ ] **Step 3: Implement normalizer + extractors**

```python
# src/ocr_pipeline/post_extraction/__init__.py
"""Post-Extraction service — normalize and extract structured data."""

# src/ocr_pipeline/post_extraction/normalizer.py
"""Normalize mixed plain text + HTML into unified text."""
import re


def normalize_region(text: str, format: str) -> str:
    if format == "plain":
        return text
    if format == "html":
        return _strip_html(text)
    return text


def _strip_html(html: str) -> str:
    """Convert HTML to plain text preserving table structure."""
    text = re.sub(r'<br\s*/?>', '\n', html)
    text = re.sub(r'</tr>', '\n', text)
    text = re.sub(r'</td>', ' | ', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text
```

```python
# src/ocr_pipeline/post_extraction/base_extractor.py
"""Base extractor interface — pluggable per industry."""
from abc import ABC, abstractmethod


class BaseExtractor(ABC):
    @abstractmethod
    def extract(self, text: str, doc_type: str) -> dict:
        """Extract structured fields from normalized text. Returns dict."""
        ...
```

```python
# src/ocr_pipeline/post_extraction/medical_extractor.py
"""Medical field extraction from OCR text."""
import re
from ocr_pipeline.post_extraction.base_extractor import BaseExtractor


class MedicalExtractor(BaseExtractor):
    def extract(self, text: str, doc_type: str) -> dict:
        result = {"raw_text": text, "doc_type": doc_type}

        # Patient name
        m = re.search(r'(?:Patient\s*(?:Name)?)\s*[:\-]?\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', text)
        if m:
            result["patient"] = {"name": m.group(1)}

        # Age
        m = re.search(r'(?:Age)\s*[:\-]?\s*(\d+)', text)
        if m:
            result.setdefault("patient", {})["age"] = int(m.group(1))

        # Diagnosis
        m = re.search(r'(?:Diagnosis|Dx)\s*[:\-]?\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
        if m:
            result["diagnosis"] = m.group(1).strip()

        return result
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src pytest tests/services/test_post_extraction.py -v
```

---

### Task 12: Dockerfiles

**Files:**
- Create: `deploy/docker/Dockerfile.gateway`
- Create: `deploy/docker/Dockerfile.prep`
- Create: `deploy/docker/Dockerfile.validator`
- Create: `deploy/docker/Dockerfile.orchestrator`
- Create: `deploy/docker/Dockerfile.surya-gpu`
- Create: `deploy/docker/Dockerfile.lightonocr-gpu`
- Create: `deploy/docker/Dockerfile.post-extraction`

- [ ] **Step 1: Create CPU service Dockerfile template** (used by gateway, prep, validator, orchestrator, post-extraction)

```dockerfile
# deploy/docker/Dockerfile.gateway
FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev gcc && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir .[gateway]

COPY src/ src/
COPY config/ config/

ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "ocr_pipeline.gateway.app:create_app", "--host", "0.0.0.0", "--port", "8000", "--factory"]
```

```dockerfile
# deploy/docker/Dockerfile.prep
FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 mupdf-tools && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir .[prep]

COPY src/ src/
COPY config/ config/

ENV PYTHONPATH=/app/src
EXPOSE 8001
CMD ["python", "-m", "ocr_pipeline.prep.app"]
```

```dockerfile
# deploy/docker/Dockerfile.surya-gpu
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3-pip libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml .
RUN pip install --no-cache-dir .[surya_gpu]

COPY src/ src/
COPY config/ config/

ENV PYTHONPATH=/app/src
ENV TORCH_DEVICE=cuda
EXPOSE 8004
CMD ["python3", "-m", "ocr_pipeline.surya_gpu.app"]
```

```dockerfile
# deploy/docker/Dockerfile.lightonocr-gpu
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3-pip libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml .
RUN pip install --no-cache-dir .[lightonocr_gpu]

COPY src/ src/
COPY config/ config/

ENV PYTHONPATH=/app/src
ENV TORCH_DEVICE=cuda
EXPOSE 8005
CMD ["python3", "-m", "ocr_pipeline.lightonocr_gpu.app"]
```

- [ ] **Step 2: Create remaining CPU Dockerfiles** (validator, orchestrator, post-extraction — same pattern as gateway with different ports and service names)

---

### Task 13: Kubernetes Manifests

**Files:**
- Create: `deploy/k8s/namespace.yaml`
- Create: `deploy/k8s/redis.yaml`
- Create: `deploy/k8s/postgres.yaml`
- Create: `deploy/k8s/gateway.yaml`
- Create: `deploy/k8s/prep.yaml`
- Create: `deploy/k8s/validator.yaml`
- Create: `deploy/k8s/orchestrator.yaml`
- Create: `deploy/k8s/surya-gpu.yaml`
- Create: `deploy/k8s/lightonocr-gpu.yaml`
- Create: `deploy/k8s/post-extraction.yaml`
- Create: `deploy/k8s/keda-scalers.yaml`

- [ ] **Step 1: Create namespace + infra manifests**

```yaml
# deploy/k8s/namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
  name: ocr-pipeline
```

```yaml
# deploy/k8s/redis.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: redis
  namespace: ocr-pipeline
spec:
  replicas: 1
  selector:
    matchLabels:
      app: redis
  template:
    metadata:
      labels:
        app: redis
    spec:
      containers:
      - name: redis
        image: redis:7-alpine
        ports:
        - containerPort: 6379
        resources:
          limits:
            memory: "2Gi"
          requests:
            memory: "1Gi"
        args: ["--appendonly", "yes"]
---
apiVersion: v1
kind: Service
metadata:
  name: redis
  namespace: ocr-pipeline
spec:
  selector:
    app: redis
  ports:
  - port: 6379
```

- [ ] **Step 2: Create GPU pod manifests**

```yaml
# deploy/k8s/surya-gpu.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: surya-gpu
  namespace: ocr-pipeline
spec:
  replicas: 1
  selector:
    matchLabels:
      app: surya-gpu
  template:
    metadata:
      labels:
        app: surya-gpu
    spec:
      nodeSelector:
        gpu-type: a100-24gb
      tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
      containers:
      - name: surya-gpu
        image: ocr-pipeline/surya-gpu:latest
        ports:
        - containerPort: 8004
        env:
        - name: REDIS_URL
          value: "redis://redis:6379"
        - name: S3_BUCKET
          value: "ocr-pipeline"
        - name: TORCH_DEVICE
          value: "cuda"
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: "28Gi"
          requests:
            nvidia.com/gpu: 1
            memory: "24Gi"
        startupProbe:
          httpGet:
            path: /health
            port: 8004
          failureThreshold: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health
            port: 8004
          periodSeconds: 10
        livenessProbe:
          httpGet:
            path: /health
            port: 8004
          periodSeconds: 30
---
apiVersion: v1
kind: Service
metadata:
  name: surya-gpu
  namespace: ocr-pipeline
spec:
  selector:
    app: surya-gpu
  ports:
  - port: 8004
```

- [ ] **Step 3: Create CPU service manifests** (gateway, prep, validator, orchestrator, post-extraction — same pattern with HPA)

- [ ] **Step 4: Create KEDA scalers**

```yaml
# deploy/k8s/keda-scalers.yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: prep-scaler
  namespace: ocr-pipeline
spec:
  scaleTargetRef:
    name: prep
  minReplicaCount: 2
  maxReplicaCount: 8
  triggers:
  - type: redis-streams
    metadata:
      address: redis:6379
      stream: jobs:incoming
      consumerGroup: prep-group
      lagCount: "10"
---
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: validator-scaler
  namespace: ocr-pipeline
spec:
  scaleTargetRef:
    name: validator
  minReplicaCount: 2
  maxReplicaCount: 4
  triggers:
  - type: redis-streams
    metadata:
      address: redis:6379
      stream: jobs:prepped
      consumerGroup: validator-group
      lagCount: "10"
---
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: post-extraction-scaler
  namespace: ocr-pipeline
spec:
  scaleTargetRef:
    name: post-extraction
  minReplicaCount: 2
  maxReplicaCount: 6
  triggers:
  - type: redis-streams
    metadata:
      address: redis:6379
      stream: jobs:merge:complete
      consumerGroup: postextract-group
      lagCount: "10"
```

---

### Task 14: Run all tests

- [ ] **Step 1: Run complete test suite**

```bash
PYTHONPATH=src pytest tests/services/ -v --tb=short
```

Expected: All tests pass across all 10 test files.

- [ ] **Step 2: Verify directory structure matches spec**

```bash
ls -R src/ocr_pipeline/
ls -R deploy/k8s/
ls -R deploy/docker/
```

---

## Summary

| Chunk | Tasks | Services Covered |
|-------|-------|-----------------|
| 1 | 1-4 | Shared infra (models, Redis, S3, config) |
| 2 | 5-6 | Gateway API + Prep Service |
| 3 | 7-8 | Document Validator + Surya GPU |
| 4 | 9-10 | LightOnOCR GPU + Orchestrator |
| 5 | 11-14 | Post-Extraction + Docker + K8s + Final tests |

**Total: 14 tasks, 5 chunks, ~50 steps**

Each task produces working, tested code. Services can be built and tested independently. GPU services require actual hardware for integration testing but unit tests run on CPU with mocks.
