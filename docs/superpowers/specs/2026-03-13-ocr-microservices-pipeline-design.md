# OCR Microservices Pipeline — Architecture Design Spec

**Date**: 2026-03-13
**Status**: Draft
**Scope**: Decompose monolithic OCR service into event-driven microservices with GPU-accelerated OCR and industry-pluggable extraction.

---

## 1. Overview

A distributed OCR pipeline that processes uploaded documents (PDF/images) through a series of specialized microservices. The pipeline separates CPU-bound preprocessing from GPU-bound OCR, enables smart region-level routing (printed text vs handwriting), and supports industry-pluggable validation and extraction.

**Design principles:**
- Cloud agnostic — runs on any K8s provider (EKS, GKE, AKS, bare metal)
- Event-driven — services communicate via Redis Streams, GPU pods pull work at their own pace
- Industry-pluggable — Document Validator and Post-Extraction are swappable per vertical (medical, legal, finance)
- GPU-efficient — Surya batches multiple pages/regions in single GPU calls; LightOnOCR handles only handwriting crops

---

## 2. Services

Seven services, all deployed on Kubernetes:

| # | Service | Runs On | Scales | Purpose |
|---|---------|---------|--------|---------|
| 1 | **Gateway API** | CPU | Horizontally (2-5 replicas) | Upload endpoint, document dedup, job tracking, status/callback |
| 2 | **Prep Service** | CPU | Horizontally (2-8 replicas) | PDF type detection, page rendering, image cleanup, digital text extraction |
| 3 | **Document Validator** | CPU | Horizontally (2-4 replicas) | Industry-pluggable document classification, reject non-target documents |
| 4 | **Orchestrator** | CPU | Horizontally (2-4 replicas) | Layout-driven region routing, fan-out to GPU services, result merging |
| 5 | **Surya GPU Service** | A100 24GB GPU | Fixed (1 pod) | Layout analysis + batch OCR for printed text/tables |
| 6 | **LightOnOCR GPU Service** | A100 24GB GPU | Fixed (1 pod) | VLM-based OCR for handwriting regions |
| 7 | **Post-Extraction** | CPU | Horizontally (2-6 replicas) | Normalize mixed OCR output → structured JSON, industry-pluggable templates |

**Supporting infrastructure:**
- **Redis Streams** — message bus between all services
- **S3** — object storage for images, cropped regions, final JSON output
- **Results DB** — stores final structured output, serves as dedup layer at Gateway

---

## 3. Data Flow

### 3.1 Redis Streams

| Stream | Producer | Consumer | Payload |
|--------|----------|----------|---------|
| `jobs:incoming` | Gateway API | Prep Service | `{job_id, s3_key, file_type, callback_url}` |
| `jobs:prepped` | Prep Service | Document Validator | `{job_id, page_s3_keys[], digital_text_pages{}, page_count, dpi_used}` |
| `jobs:validated` | Document Validator | Orchestrator | `{job_id, doc_type, is_target, confidence, rejection_reason?}` |
| `jobs:layout` | Orchestrator | Surya GPU | `{job_id, page_s3_keys[]}` |
| `jobs:ocr:surya` | Orchestrator | Surya GPU | `{job_id, page_s3_keys[], regions[{region_id, page_idx, bbox}]}` |
| `jobs:ocr:lightonocr` | Orchestrator | LightOnOCR GPU | `{job_id, region_crops_s3_keys[], region_ids[]}` |
| `jobs:layout:results` | Surya GPU | Orchestrator | `{job_id, pages[{page_num, regions[{label, bbox, position}]}]}` |
| `jobs:ocr:results` | Surya GPU / LightOnOCR | Orchestrator | `{job_id, region_id, text, confidence, format, source}` |
| `jobs:merge:complete` | Orchestrator | Post-Extraction | `{job_id, merged_text, source_map, doc_type}` |
| `jobs:done` | Post-Extraction | Gateway API | `{job_id, structured_json_s3_key, status}` |
| `jobs:dead` | Any service | Monitoring | `{job_id, service, error, timestamp}` |

**What travels where:**
- **Redis**: lightweight metadata, job state, S3 key pointers
- **S3**: heavy data — images, PDFs, cropped regions, final JSON output

**Consumer groups**: Each service uses Redis consumer groups so multiple replicas share workload without duplicating jobs.

### 3.2 End-to-End Lifecycle (10-page scanned medical PDF)

```
 1. Gateway:      Upload → S3, hash check against Results DB → MISS,
                  publish to jobs:incoming

 2. Prep:         Download PDF, detect type=scanned,
                  render 10 pages at adaptive DPI (200 for clean, 300 for poor),
                  quality analysis per page,
                  preprocess pages scoring < 70 (deskew, denoise, contrast, shadow),
                  upload 10 clean images to S3,
                  publish to jobs:prepped

 3. Validator:    Download page 1 image + any digital text,
                  classify = prescription (95% confidence, is_target=true),
                  publish to jobs:validated

 4. Orchestrator: Receive validation → is_target=true → continue.
                  Publish all 10 page S3 keys to jobs:layout

 5. Surya GPU:    Pull 10 pages, run layout_predictor([all_pages]) in ONE batch,
                  return regions per page (text, handwriting, table, figure labels + bboxes),
                  publish layout results to jobs:layout:results

 6. Orchestrator: Receive layout from jobs:layout:results for all 10 pages. Route per region:
                  - Pages 1-8: all printed text → send page S3 keys + bboxes to jobs:ocr:surya
                    (Surya crops internally, no pre-crop needed)
                  - Page 9: printed regions → jobs:ocr:surya (page + bboxes)
                            handwriting region → crop image, upload crop to S3 → jobs:ocr:lightonocr
                  - Page 10: all printed → jobs:ocr:surya (page + bboxes)
                  Track: 27 total regions dispatched

 7. Surya GPU:    Pull batch of ~25 printed regions,
                  recognition_predictor([all_regions]) in ONE batch,
                  publish per-region results to jobs:ocr:results

 8. LightOnOCR:   Pull 1 handwriting crop,
                  VLM inference → HTML output,
                  publish to jobs:ocr:results

 9. Orchestrator: Collect all 27 region results (completed_regions == total_regions).
                  Merge in reading order per page (sort by page number, then bbox top→bottom, left→right).
                  Tag each region with source and format:
                    - surya regions: {format: "plain", source: "surya"}
                    - lightonocr regions: {format: "html", source: "lightonocr"}
                    - pymupdf pages: {format: "plain", source: "pymupdf"}
                  Publish to jobs:merge:complete

10. Post-Extraction: Receive merged document.
                  Stage 1 — Normalize: convert HTML regions to text, unify formats.
                  Stage 2 — Extract: apply industry template (prescription extractor),
                    extract patient, medications, physician, etc.
                  Upload structured JSON to S3.
                  Publish to jobs:done

11. Gateway:     Receive jobs:done, store result reference in Results DB,
                 notify caller via callback/webhook.
```

---

## 4. Service Details

### 4.1 Gateway API

**Responsibilities:**
- Accept document uploads (multipart file or base64)
- Generate job_id, upload raw file to S3
- Dedup check: SHA-256 hash of raw bytes → query Results DB → if exists, return cached result immediately
- Publish to `jobs:incoming`
- Serve job status endpoint (`GET /jobs/{job_id}`)
- Receive completion events from `jobs:done`, notify caller

**Endpoints:**
- `POST /api/v1/documents` — upload document, returns `{job_id, status: "processing"}`
- `GET /api/v1/jobs/{job_id}` — poll job status and result
- `GET /health` — liveness

### 4.2 Prep Service

**Responsibilities:**
- Download raw file from S3
- Detect file type (PDF vs image)
- For PDFs:
  - Detect PDF type (born-digital, scanned, hybrid) using PyMuPDF text analysis
  - Born-digital pages: extract text via `page.get_text()`, skip image rendering
  - Scanned pages: render to images via PyMuPDF `get_pixmap()`
  - Hybrid: per-page decision (> 50 words clean text → digital, else render)
- For images: pass through directly
- Quality analysis per page image (skew, blur, contrast, shadow, noise, resolution)
- Preprocess pages with quality score < 70: deskew, denoise, contrast enhancement (CLAHE), shadow removal, sharpening
- Upload clean page images to S3

**Adaptive DPI:**
- Clean printed scan → 200 DPI (smaller image, faster processing)
- Small fonts, handwriting, faded/noisy → 300 DPI
- Signal: quality analysis detects blur or low resolution → bump to 300

**Internal parallelism:**
- Page rendering: ThreadPoolExecutor (all pages in parallel, CPU-bound)
- Quality analysis: ThreadPoolExecutor (all pages in parallel)
- Preprocessing: ThreadPoolExecutor (only pages that need it)

### 4.3 Document Validator

**Purpose:** Industry-pluggable document classification. Rejects documents that don't match the target domain before GPU processing.

**Pluggable design:**
- Validator is selected via configuration (environment variable or config file)
- Each industry validator is a separate module implementing a common interface:
  ```
  Interface: DocumentValidator
    validate(first_page_image, digital_text?) → {is_target, doc_type, confidence, rejection_reason?}
  ```
- Medical validator: keyword scoring (patient, Rx, diagnosis, lab, ICD, SNOMED) + layout heuristics
- Legal validator: keyword scoring (contract, clause, jurisdiction, plaintiff) + layout heuristics
- Finance validator: keyword scoring (invoice, statement, account, debit, credit)

**Non-target handling:**
- Orchestrator receives `is_target: false` → publishes to `jobs:done` with `status: "rejected"` and `rejection_reason`
- No GPU work dispatched
- Fast response to caller

**Doc type output** (medical example): prescription, lab_report, discharge_summary, radiology, imaging, unknown_medical. Passed forward to Post-Extraction for template selection.

### 4.4 Orchestrator

**The brain of the pipeline.** No GPU, no heavy compute — routing logic and state management.

**Responsibilities:**
1. Receive layout results from Surya → decide what goes where per region
2. Crop handwriting regions from page images (lightweight CPU crop operation)
3. Dispatch printed text/table regions → `jobs:ocr:surya`
4. Dispatch handwriting region crops → `jobs:ocr:lightonocr`
5. Track all pending regions per job (total dispatched vs completed)
6. Merge all region results in spatial reading order when complete
7. Handle timeouts and retries

**Job state (Redis hash):**
```
job:{job_id} = {
    status: "processing",
    doc_type: "prescription",
    page_count: 10,
    total_regions: 27,
    completed_regions: 0,
    region_results: {
        "page_1_region_0": {text: "...", source: "surya", format: "plain", confidence: 0.92},
        "page_9_region_3": null   // pending — sent to lightonocr
    }
}
```

**Region dispatch strategy:**
- **Printed regions → Surya**: Send full page images + bbox coordinates. Surya crops internally using `region_bbox` parameter. No pre-cropping, no extra S3 uploads. Fast.
- **Handwriting regions → LightOnOCR**: Orchestrator crops the region from the page image (lightweight CPU op), uploads cropped image to S3, dispatches. LightOnOCR needs the isolated crop as visual input for the VLM.

**Region routing rules:**
| Layout label | Route to | Notes |
|-------------|----------|-------|
| Text / Paragraph | Surya OCR | Full page + bbox, Surya crops internally |
| Title / Header / Footer | Surya OCR | Full page + bbox, Surya crops internally |
| Table | Surya OCR | Full page + bbox; structure from bboxes |
| Handwriting | LightOnOCR | Orchestrator pre-crops, uploads to S3 |
| Figure / Image | Skip | No OCR needed |

**Merge logic:**
When `completed_regions == total_regions`:
1. Group results by page number
2. Sort regions within each page by bbox position (top-to-bottom, left-to-right)
3. Tag each region with source and format
4. Assemble into ordered document structure
5. Publish to `jobs:merge:complete`

**Timeout handling:**
- Region-level: 30s for Surya, 60s for LightOnOCR
- If timeout: retry once, then mark region as failed
- Job-level: 5 minutes max for entire document

### 4.5 Surya GPU Service

**Single A100 24GB pod running two operations on shared GPU memory.**

**Architecture:**
```
Surya GPU Pod (A100 24GB)
├── Shared FoundationPredictor (~4-6 GB VRAM)
├── RecognitionPredictor (shares foundation, ~1 GB)
├── DetectionPredictor (~2 GB)
├── LayoutPredictor (shares foundation, ~1 GB)
│   Total model VRAM: ~8-10 GB
│   Batch buffers: ~8-10 GB
│   Headroom: ~4-6 GB
│
├── Consumer 1: jobs:layout stream
│   Collects page images → batch → layout_predictor([pages])
│   Returns region bboxes + labels per page
│
└── Consumer 2: jobs:ocr:surya stream
    Collects region images → batch → recognition_predictor([regions])
    Returns text + confidence + bboxes per region
```

**Batching strategy:**
- Collect images until batch full OR timeout (whichever first)
- Layout: up to 16 pages/batch or 500ms timeout
- OCR: up to 64 regions/batch or 500ms timeout
- Batch sizes tuned for 24GB VRAM:
  - Detection batch: 128
  - Recognition batch: 256
- Priority: OCR over layout (layout is one-time, OCR is the bulk)

**GPU memory budget (A100 24GB):**
| Component | VRAM |
|-----------|------|
| FoundationPredictor (shared) | ~4-6 GB |
| RecognitionPredictor | ~1 GB |
| DetectionPredictor | ~2 GB |
| LayoutPredictor | ~1 GB |
| Batch buffers | ~8-10 GB |
| Headroom | ~4-6 GB |

**Concurrency model — single-threaded event loop with priority queue:**
The Surya GPU pod runs a single async event loop that pulls from both `jobs:layout` and `jobs:ocr:surya` streams. It uses a priority queue: OCR tasks take priority over layout tasks (layout is one-time per document, OCR is the bulk). The loop:
1. Check `jobs:ocr:surya` first — if messages available, collect batch, run recognition
2. If no OCR work, check `jobs:layout` — if messages available, collect batch, run layout
3. If neither, `XREAD` with 500ms block timeout on both streams
4. Repeat

This avoids lock contention, race conditions, and ensures GPU is never shared between layout and OCR simultaneously. Single thread = single GPU operation at a time.

**Key code change:** Current `recognize_text()` accepts single image. Must add `recognize_batch()` and `analyze_layout_batch()` methods that accept lists of images.

### 4.6 LightOnOCR GPU Service

**Single A100 24GB pod for VLM-based handwriting OCR.**

**Architecture:**
```
LightOnOCR GPU Pod (A100 24GB)
├── LightOnOCR model (bfloat16, ~2 GB VRAM)
├── Processor + KV cache (~2-4 GB)
│   Headroom: ~18 GB
│
└── Consumer: jobs:ocr:lightonocr stream
    Pulls cropped handwriting images → inference → HTML output
```

**Performance:** ~1-3s per handwriting crop on A100 with bfloat16. Crops are smaller than full pages, so faster than the 3-5s/page estimate for full images.

**Output format:** HTML (tables, formatted text). Post-Extraction handles normalization.

**Dynamic batching:** With 18GB headroom, can batch multiple crops simultaneously. Process 4-8 crops in parallel if queue has them.

**Confidence heuristic:** LightOnOCR doesn't return confidence scores. Heuristic: `min(85.0, word_count * 2.0) if word_count > 5 else 30.0`

### 4.7 Post-Extraction

**Two-stage processing service.**

**Stage 1 — Normalize:**
- Surya plain text → as-is
- LightOnOCR HTML → parse tables/structure, extract text content
- PyMuPDF digital text → as-is
- Result: unified text per page with structural hints

**Stage 2 — Extract:**
- Load industry-specific extraction template based on `doc_type`
- Apply template to extract structured fields
- Extraction can be rule-based (regex/pattern matching) or LLM-based (API call to Claude/GPT for complex documents)
- Templates are pluggable per industry:
  - Medical: patient info, medications, lab values, diagnoses, physician
  - Legal: parties, clauses, dates, obligations
  - Finance: line items, totals, account numbers, dates

**Output:**
```json
{
    "job_id": "abc-123",
    "doc_type": "prescription",
    "extracted": { ... },
    "raw_text": "...",
    "confidence": 0.91,
    "sources": {"surya": 8, "lightonocr": 1, "pymupdf": 1},
    "page_count": 10
}
```

---

## 5. Kubernetes Deployment

### 5.1 Cluster Layout

**Single K8s cluster, three node pools:**

| Pool | Instance Type | Purpose | Nodes |
|------|--------------|---------|-------|
| `cpu-pool` | General purpose (e.g., c6i.xlarge) | All CPU services + Redis | Auto-scale 2-10 |
| `gpu-surya` | GPU instance with A100 24GB | Surya GPU Service | 1 (fixed) |
| `gpu-lightonocr` | GPU instance with A100 24GB | LightOnOCR GPU Service | 1 (fixed) |

### 5.2 Per-Service Configuration

| Service | Replicas | Resources | Auto-scale trigger |
|---------|----------|-----------|-------------------|
| Gateway API | 2-5 | 512Mi RAM, 0.5 CPU | Request rate |
| Prep Service | 2-8 | 4Gi RAM, 2 CPU | Queue depth: `jobs:incoming` |
| Document Validator | 2-4 | 512Mi RAM, 0.5 CPU | Queue depth: `jobs:prepped` |
| Orchestrator | 2-4 | 1Gi RAM, 1 CPU | Active jobs count |
| Surya GPU | 1 | 24Gi VRAM, full GPU | Fixed |
| LightOnOCR GPU | 1 | 24Gi VRAM, full GPU | Fixed |
| Post-Extraction | 2-6 | 1Gi RAM, 1 CPU | Queue depth: `jobs:merge:complete` |
| Redis | 1 | 2Gi RAM | Fixed |

### 5.3 Auto-scaling

CPU services use **KEDA** (Kubernetes Event Driven Autoscaling) watching Redis Stream lengths:
- When `jobs:incoming` stream length > 10 → scale Prep Service up
- When stream drains → scale down after cooldown

GPU pods are fixed — scaling GPU means adding another node, which is a capacity decision, not auto-scale.

### 5.4 Probes

| Probe | CPU Services | GPU Services |
|-------|-------------|--------------|
| Liveness | HTTP `GET /health` | HTTP `GET /health` |
| Readiness | Checks Redis connection | Checks Redis + model loaded in VRAM |
| Startup | 30s timeout | 120s timeout (model loading) |

### 5.5 GPU Pod Lifecycle
- Startup: load models into VRAM, run warm-up inference, mark ready
- Running: consume from Redis streams, batch process, publish results
- Graceful shutdown: finish current batch, unload models, clear VRAM cache
- OOM recovery: K8s restarts pod, batch size reduced via configurable env var

---

## 6. Data Storage

| Store | Purpose | Data |
|-------|---------|------|
| **S3** | Object storage | Raw uploads, page images, region crops, final JSON |
| **Redis** | Messaging + job state | Streams (inter-service), hashes (job tracking) |
| **Results DB (PostgreSQL)** | Final output + dedup | Structured JSON, document hash index |

**Results DB**: PostgreSQL — cloud agnostic, runs on K8s or any managed service (RDS, Cloud SQL, Azure DB). Schema:
- `jobs` table: `job_id (PK)`, `document_hash (indexed)`, `status`, `doc_type`, `result_s3_key`, `created_at`, `completed_at`
- Dedup: `SELECT result_s3_key FROM jobs WHERE document_hash = $1 AND status = 'completed' LIMIT 1`
- Job status: `SELECT status, result_s3_key FROM jobs WHERE job_id = $1`

**S3 key structure:**
```
ocr-pipeline/
  jobs/{job_id}/
    raw/document.pdf
    pages/page_001.png
    pages/page_002.png
    regions/page_009_region_003.png
    output/result.json
```

**Dedup at Gateway:** SHA-256 hash of raw upload → query Results DB. If match found, return existing result immediately. No GPU work dispatched.

---

## 7. Output Formats

**Surya OCR output:** Plain text + spatial metadata
```json
{
    "text": "Patient: John Doe\nAge: 45\nDiagnosis: ...",
    "confidence": 0.92,
    "format": "plain",
    "source": "surya",
    "line_bboxes": [[x1,y1,x2,y2], ...],
    "line_confidences": [0.95, 0.88, ...]
}
```

**LightOnOCR output:** HTML-formatted text
```json
{
    "text": "<table><tr><td>Amoxicillin</td><td>500mg</td><td>TID</td></tr></table>",
    "confidence": 0.72,
    "format": "html",
    "source": "lightonocr"
}
```

**PyMuPDF output:** Plain digital text
```json
{
    "text": "Laboratory Report\nPatient: John Doe ...",
    "confidence": 1.0,
    "format": "plain",
    "source": "pymupdf"
}
```

**Post-Extraction normalizes all three into structured JSON per industry template.**

---

## 8. Error Handling

| Scenario | Handling |
|----------|---------|
| GPU pod unresponsive | Region timeout (30s Surya, 60s LightOnOCR) → retry once → mark failed |
| GPU OOM | K8s restarts pod, reduce batch size via env var |
| Prep Service fails on a page | Skip page, log error, continue with remaining pages |
| Validator uncertain (low confidence) | Pass through with `doc_type: "unknown"`, let pipeline process |
| All regions timeout | Job fails, publish to `jobs:dead`, notify caller |
| Job exceeds 5 min total | Job timeout, return partial results if any, publish to `jobs:dead` |
| Duplicate upload | Gateway dedup returns existing result, no processing |
| Non-target document | Validator rejects, fast response with rejection reason |
| Redis connection lost | Service health check fails, readiness probe fails, K8s stops routing traffic |

---

## 9. Performance Estimates

**Throughput for 10-page scanned medical PDF:**

| Phase | Time | Notes |
|-------|------|-------|
| Gateway + S3 upload | ~200ms | |
| Prep Service (render + cleanup) | ~500ms | Parallel page processing, 10 pages |
| Document Validator | ~100ms | Keyword/rule-based, fast |
| Surya Layout (10 pages, 1 batch) | ~200ms | A100 GPU batch |
| Orchestrator routing | ~50ms | CPU, lightweight |
| Surya OCR (~25 printed regions, 1 batch) | ~500ms | A100 GPU batch |
| LightOnOCR (1 handwriting crop) | ~2s | VLM autoregressive |
| Orchestrator merge | ~50ms | CPU |
| Post-Extraction | ~200ms | Template extraction (rule-based) |
| **Total** | **~3.5-4s** | **For 10-page document** |

**Compared to current monolith:** ~10s sequential → ~3.5s parallel. ~3x improvement.

**Throughput at scale:** With CPU services auto-scaled and GPU pods saturated, the pipeline can handle concurrent documents. Each new document adds minimal latency since GPU batching absorbs the load.

---

## 10. Technology Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.12 |
| API Framework | FastAPI |
| Message Bus | Redis Streams |
| Object Storage | S3 (compatible) |
| Container Runtime | Docker |
| Orchestration | Kubernetes |
| Auto-scaling | KEDA (queue-depth driven) |
| OCR (printed) | Surya OCR |
| OCR (handwriting) | LightOnOCR (lightonai/LightOnOCR-2-1B) |
| PDF Processing | PyMuPDF (fitz) |
| Image Processing | OpenCV, PIL |
| GPU | NVIDIA A100 24GB × 2 |
| Monitoring | Prometheus + Grafana (existing) |

---

## 11. Production Readiness (Deferred to Implementation)

The following are required for production but are out of scope for this architecture spec. Each will be addressed during implementation:

| Area | Notes |
|------|-------|
| **Authentication** | API key / JWT on Gateway. Job results scoped to caller. S3 bucket ACLs. |
| **Rate limiting** | Max upload size (50MB), max pages per document (100), per-caller rate limits at Gateway. |
| **Data retention** | S3 lifecycle policies: intermediate artifacts (page images, crops) TTL 7 days, raw uploads per compliance policy. |
| **Observability** | OpenTelemetry tracing across all services, `job_id` as correlation/trace ID. Per-service metrics: queue depth, processing time, GPU utilization, confidence distributions. Structured JSON logging. |
| **Redis resilience** | Redis AOF persistence, Sentinel or Cluster for HA. In-flight job recovery after Redis restart via S3 state reconstruction. |
| **Callback mechanism** | POST to `callback_url` with job result payload. Retry 3× with exponential backoff. HTTPS required. |
| **Plugin versioning** | Validator and Post-Extraction plugins are Python modules loaded via config path. Versioned alongside service images. |
| **Stream schema evolution** | Message payloads include a `schema_version` field. Consumers handle unknown fields gracefully for rolling updates. |

---

## 12. Migration Path

The current monolithic `ocr_service.py` (595 lines) will be decomposed into 7 independent services. Each service gets its own:
- Dockerfile
- K8s deployment manifest
- Redis stream consumer
- Health check endpoint
- Unit + integration tests

**Build order (dependency-driven):**
1. Redis Streams infrastructure + S3 bucket setup
2. Gateway API (entry point)
3. Prep Service (extracts from existing `pdf_to_images()`, `image_preprocessor_advanced.py`, `image_quality_analyzer.py`)
4. Document Validator (new service, pluggable interface)
5. Surya GPU Service (extracts from existing `surya_engine.py`, adds batch methods)
6. LightOnOCR GPU Service (extracts from existing `lightonocr_adapter.py`)
7. Orchestrator (new service, the brain)
8. Post-Extraction (extracts from existing pipeline patterns, adds industry templates)
9. K8s manifests, KEDA config, monitoring dashboards
