# OCR Microservices Pipeline

A production-grade, event-driven OCR system purpose-built for digitizing Indian healthcare documents at scale. The pipeline accepts scanned PDFs and camera-captured images of medical records -- prescriptions, lab reports, discharge summaries, immunization cards, and more -- and produces structured, machine-readable JSON that conforms to India's **ABDM (Ayushman Bharat Digital Mission) FHIR R4** specification.

The system is decomposed into **8 independent microservices** that communicate exclusively through **Redis Streams**. Each service is a single-responsibility worker: one splits PDFs, another validates content, another runs GPU-accelerated OCR, another classifies document types, and so on. This architecture allows each component to scale independently and to be deployed on hardware matched to its workload -- CPU pods for I/O-bound tasks, GPU pods for inference-heavy tasks.

In production, the pipeline runs on **3 NVIDIA A100 24 GB GPUs** across a Kubernetes cluster:
- **GPU 1**: Surya OCR -- layout analysis and printed-text recognition
- **GPU 2**: LightOnOCR -- vision-language model for handwritten text
- **GPU 3**: vLLM serving Gemma 3 27B (AWQ) -- structured data extraction via DSPy

The design handles thousands of concurrent documents by leveraging Redis Streams consumer groups for parallel processing, KEDA-based autoscaling tied to stream backlog depth, and batch-level GPU inference to maximize throughput.

---

## Table of Contents

1. [What Is This](#1-what-is-this)
2. [Architecture](#2-architecture)
3. [Prerequisites](#3-prerequisites)
4. [Quick Start](#4-quick-start)
5. [Project Structure](#5-project-structure)
6. [The 8 Microservices](#6-the-8-microservices)
7. [The OCR Pipeline Flow](#7-the-ocr-pipeline-flow)
8. [The FHIR Conversion Flow](#8-the-fhir-conversion-flow)
9. [Configuration](#9-configuration)
10. [Running Locally (Mac Development)](#10-running-locally-mac-development)
11. [Deploying to Kubernetes](#11-deploying-to-kubernetes)
12. [Adding a New HI Type](#12-adding-a-new-hi-type)
13. [Adding a New OCR Engine](#13-adding-a-new-ocr-engine)
14. [Troubleshooting](#14-troubleshooting)
15. [API Reference](#15-api-reference)

---

## 1. What Is This

### The Problem

India's healthcare ecosystem generates billions of paper-based medical documents every year. These documents -- handwritten prescriptions, printed lab reports, discharge summaries from hospitals large and small -- contain critical patient information that is locked inside unstructured images and PDFs. The Ayushman Bharat Digital Mission (ABDM) requires this information to be converted into standardized FHIR R4 JSON so it can flow through India's digital health infrastructure (ABHA health records, UHI, HIMS integrations).

### The Solution

This system is an end-to-end OCR-to-FHIR pipeline that:

1. **Accepts** medical documents as PDF uploads or camera-captured images via a REST API.
2. **Splits** multi-page PDFs into individual page images, detects whether pages are born-digital (embedded text) or scanned, and applies adaptive preprocessing (deskew, denoise, contrast enhancement) only when document quality is poor.
3. **Validates** that uploaded documents are actually medical in nature using keyword-based classification, rejecting non-medical uploads early to save GPU resources.
4. **Analyzes layout** using Surya's layout detection model to identify distinct regions on each page -- paragraphs, headings, tables, and critically, handwritten regions.
5. **Routes regions** to the correct OCR engine: printed text goes to Surya OCR for batch recognition, handwritten regions go to LightOnOCR (a vision-language model optimized for handwriting).
6. **Merges** OCR results from all engines in spatial reading order, producing a unified text representation of the entire document.
7. **Classifies** the document into one of 7 ABDM Health Information (HI) Types using a fine-tuned BioLORD-2023 sentence-transformer, with Gemma 3 27B as a fallback for ambiguous cases.
8. **Extracts** structured fields (patient name, medications, lab values, diagnoses) by sending the OCR text and a type-specific JSON template to Gemma 3 27B via DSPy, with assertion-based validation to guarantee output quality.
9. **Stores** the final FHIR-compliant JSON in S3 and updates the job status in PostgreSQL, allowing the caller to poll for results.

### Supported ABDM HI Types

| HI Type | Template | Example Documents |
|---------|----------|-------------------|
| Prescription | `prescription.json` | Doctor's Rx pad, medication lists |
| Diagnostic Report | `diagnostic_report.json` | CBC, LFT, blood work, urine analysis |
| Discharge Summary | `discharge_summary.json` | Hospital discharge paperwork |
| OP Consultation | `op_consultation.json` | Outpatient visit notes |
| Immunization Record | `immunization_record.json` | Vaccination cards, dose records |
| Wellness Record | `wellness_record.json` | Annual checkup, health screening |
| Health Document Record | `health_document_record.json` | Medical certificates, referral letters |

### Three Input Paths

Not all documents are the same. The pipeline handles three fundamentally different types of input:

| Input Type | How Detected | OCR Engine | Output Format |
|------------|-------------|------------|---------------|
| Scanned printed text | PDF with no embedded text, or image files | Surya OCR | Plain text |
| Handwritten regions | Surya layout analysis detects "Handwriting" label | LightOnOCR (VLM) | HTML (tables/structure preserved) |
| Born-digital PDF | PyMuPDF extracts >50 words per page | PyMuPDF text extraction (no OCR needed) | Plain text |

---

## 2. Architecture

### System Diagram

```
                                    +------------------+
                                    |   Client / UI    |
                                    |  POST /api/v1/   |
                                    |    documents     |
                                    +--------+---------+
                                             |
                                             v
                                  +----------+----------+
                                  |   [1] Gateway API   |  CPU
                                  |      port 8000      |
                                  |  upload, dedup, S3  |
                                  +----------+----------+
                                             |
                                    publish: jobs:incoming
                                             |
                                             v
                                  +----------+----------+
                                  |   [2] Prep Service  |  CPU
                                  |      port 8001      |
                                  | PDF split, quality  |
                                  | analysis, adaptive  |
                                  |   DPI, preprocess   |
                                  +----------+----------+
                                             |
                                    publish: jobs:prepped
                                             |
                                             v
                                  +----------+----------+
                                  |  [3] Doc Validator  |  CPU
                                  |      port 8002      |
                                  | medical keyword     |
                                  | classification      |
                                  +----------+----------+
                                             |
                                    publish: jobs:validated
                                             |
                                             v
                                  +----------+----------+
                                  |  [4] Orchestrator   |  CPU
                                  |      port 8003      |
                                  | layout analysis     |
                                  | routing, fan-out,   |
                                  | merge results       |
                                  +-----+-----+--------+
                                        |     |
                          +-------------+     +---------------+
                          |                                   |
                 jobs:ocr:surya                     jobs:ocr:lightonocr
                          |                                   |
                          v                                   v
               +----------+----------+          +-------------+-----------+
               |  [5] Surya GPU      |  A100    |  [6] LightOnOCR GPU    |  A100
               |     port 8004       |   GPU    |      port 8005         |   GPU
               | batch OCR + layout  |          | VLM handwriting OCR    |
               +----------+----------+          +-------------+-----------+
                          |                                   |
                     jobs:ocr:results                    jobs:ocr:results
                          |                                   |
                          +-------------+---------------------+
                                        |
                               jobs:merge:complete
                                        |
                          +-------------+-------------+
                          |                           |
                          v                           v
               +----------+----------+     +----------+-----------+
               | [7] FHIR Service    |     |  [8] vLLM Server     |  A100
               |     port 8007       |     |   port 8000 (int)    |   GPU
               | BioLORD classifier  |     | Gemma 3 27B (AWQ)    |
               | + DSPy extraction   +---->+ inference endpoint   |
               +----------+----------+     +----------------------+
                          |
                    publish: jobs:done
                          |
                          v
                   +------+------+
                   |   Gateway   |
                   | updates DB  |
                   | (polls via  |
                   |  consumer)  |
                   +-------------+
```

### Service Table

| # | Service | Port | Compute | Redis Consumes | Redis Publishes | Purpose |
|---|---------|------|---------|----------------|-----------------|---------|
| 1 | Gateway API | 8000 | CPU 256-512 Mi | `jobs:done` | `jobs:incoming` | HTTP upload, SHA-256 dedup, S3 storage, job DB |
| 2 | Prep Service | 8001 | CPU 512 Mi-1 Gi | `jobs:incoming` | `jobs:prepped` | PDF type detection, page rendering, quality analysis, preprocessing |
| 3 | Document Validator | 8002 | CPU 256-512 Mi | `jobs:prepped` | `jobs:validated` | Medical keyword matching, doc type classification, rejection gate |
| 4 | Orchestrator | 8003 | CPU 512 Mi-1 Gi | `jobs:validated`, `jobs:layout:results`, `jobs:ocr:results` | `jobs:layout`, `jobs:ocr:surya`, `jobs:ocr:lightonocr`, `jobs:merge:complete` | Layout-based region routing, fan-out to OCR engines, merge results |
| 5 | Surya GPU | 8004 | A100 24 GB GPU | `jobs:layout`, `jobs:ocr:surya` | `jobs:layout:results`, `jobs:ocr:results` | Batch layout detection + batch text recognition |
| 6 | LightOnOCR GPU | 8005 | A100 24 GB GPU | `jobs:ocr:lightonocr` | `jobs:ocr:results` | VLM-based handwriting OCR (HTML output) |
| 7 | FHIR Service | 8007 | CPU 1-2 Gi | `jobs:merge:complete` | `jobs:done` | BioLORD HI Type classification, DSPy structured extraction |
| 8 | vLLM Server | 8000 (internal) | A100 24 GB GPU | N/A (HTTP) | N/A (HTTP) | Gemma 3 27B inference server (OpenAI-compatible API) |

### Redis Streams Topology

```
jobs:incoming -----> [Prep] -----> jobs:prepped -----> [Validator] -----> jobs:validated
                                                                              |
                                                                              v
                                                                       [Orchestrator]
                                                                        /    |    \
                                                                       /     |     \
                                                          jobs:layout  |  jobs:ocr:surya  jobs:ocr:lightonocr
                                                              |        |        |                |
                                                              v        |        v                v
                                                         [Surya GPU]   |   [Surya GPU]    [LightOnOCR GPU]
                                                              |        |        |                |
                                                 jobs:layout:results   |   jobs:ocr:results     |
                                                              |        |        |                |
                                                              +--------+--------+--- jobs:ocr:results
                                                                       |
                                                                       v
                                                              [Orchestrator merges]
                                                                       |
                                                              jobs:merge:complete
                                                                       |
                                                              +--------+--------+
                                                              |                 |
                                                              v                 v
                                                       [FHIR Service]   [Post-Extraction]
                                                              |                 |
                                                         jobs:done         jobs:done
                                                              |                 |
                                                              +--------+--------+
                                                                       |
                                                                       v
                                                                  [Gateway]
                                                              (updates job DB)
```

Every stream uses **consumer groups**, meaning multiple instances of any service can process messages in parallel without duplication. KEDA ScaledObjects monitor stream lag and spin up additional pods when backlogs grow.

---

## 3. Prerequisites

### For Local Development (Mac / Linux)

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.12+ | Required. The project uses 3.12 type hints extensively. |
| pip / uv | Latest | `uv` recommended for faster installs |
| PyMuPDF (fitz) | >= 1.23 | PDF rendering and digital text extraction |
| OpenCV | >= 4.8 | Image preprocessing (headless variant: `opencv-python-headless`) |
| PyTorch | >= 2.0 | MPS backend on Apple Silicon, CUDA on Linux/GPU |
| Node.js | >= 18 | Only needed for PPTX documentation generation in `docs/` |

**No Redis, PostgreSQL, S3, or Kubernetes required for local development.** All infrastructure dependencies are mocked in the test suite. You can run all 123 tests and experiment with individual OCR engines without any external services.

### For Production (Kubernetes)

| Requirement | Details |
|-------------|---------|
| Kubernetes | 1.28+ with GPU support |
| GPU Nodes | 3x NVIDIA A100 24 GB (or equivalent: A10G, L40S with reduced batch sizes) |
| Redis | 7.x (Alpine image, AOF persistence) |
| PostgreSQL | 13+ (job tracking and dedup) |
| S3 | AWS S3 or S3-compatible (MinIO for self-hosted) |
| KEDA | 2.x (for autoscaling based on Redis stream lag) |
| NVIDIA Device Plugin | For GPU scheduling in K8s |
| Container Registry | To host the 7 service Docker images |

### Hardware Guidance

| Environment | GPU | Surya Batch Sizes | LightOnOCR | vLLM |
|-------------|-----|-------------------|------------|------|
| Mac M4 Pro 48 GB | MPS | det=32, rec=128 | float32, works | Not supported (CPU too slow) |
| A100 24 GB (prod) | CUDA | det=512, rec=1024 | bfloat16, fast | Gemma 3 27B AWQ, 8K context |
| CPU only | None | det=8, rec=16 | float32, slow | Not recommended |

---

## 4. Quick Start

### Clone and Install

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract

# Create virtual environment
python3.12 -m venv .venv
source .venv/bin/activate

# Install all dependencies (OCR engines, ML, Redis, S3, FHIR, dev tools)
pip install -e ".[all]"
```

If you only need specific components:

```bash
pip install -e ".[surya]"        # Just Surya OCR
pip install -e ".[fhir]"         # FHIR service (DSPy, sentence-transformers, SetFit)
pip install -e ".[redis,s3,db]"  # Infrastructure clients
pip install -e ".[dev]"          # pytest, ruff
```

### Run the Test Suite

The entire test suite runs without any external dependencies (Redis, S3, PostgreSQL are all mocked):

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/ --noconftest -v
```

This runs all 123 tests covering every microservice, the shared library, Redis Streams client, S3 client, Pydantic models, the FHIR classifier, DSPy modules, and the normalizer.

Key flags:
- `PYTHONPATH=src` -- required so Python can find `ocr_pipeline` and `fhir_service` packages
- `--noconftest` -- skips the root `conftest.py` which has fixtures for the legacy monolith; the `tests/services/` tests are self-contained

### Test Surya OCR on a Real Document

```bash
PYTHONPATH=src .venv/bin/python -c "
from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
import cv2

engine = SuryaBatchEngine()
engine.initialize()   # Auto-detects MPS/CUDA/CPU

img = cv2.imread('path/to/medical_record.png')
results = engine.recognize_batch([img])
print(results[0].text)
print(f'Confidence: {results[0].confidence:.2f}')
"
```

### Test the FHIR Classifier

```bash
PYTHONPATH=src .venv/bin/python -c "
from fhir_service.classifier import HITypeClassifier

classifier = HITypeClassifier(config={
    'model': 'FremyCompany/BioLORD-2023',
    'confidence_threshold': 0.85,
    'margin_threshold': 0.05,
})
classifier.load()

result = classifier.classify('Tab Paracetamol 500mg 1-0-1 for 5 days oral after food')
print(f'HI Type: {result[\"hi_type\"]}')
print(f'Confidence: {result[\"confidence\"]:.3f}')
print(f'Needs LLM fallback: {result[\"needs_fallback\"]}')
"
```

---

## 5. Project Structure

```
ocr-aws-textract/
|
+-- src/
|   +-- ocr_pipeline/              # The 8 microservices (core pipeline)
|   |   +-- __init__.py
|   |   +-- gateway/               # Service 1: HTTP API, upload, dedup
|   |   +-- prep/                  # Service 2: PDF split, quality, preprocessing
|   |   +-- validator/             # Service 3: Medical document classification
|   |   +-- orchestrator/          # Service 4: Layout routing, fan-out, merge
|   |   +-- surya_gpu/             # Service 5: Batch OCR + layout (GPU)
|   |   +-- lightonocr_gpu/        # Service 6: VLM handwriting OCR (GPU)
|   |   +-- post_extraction/       # Service 7 (alt): Regex-based field extraction
|   |   +-- shared/                # Shared library used by all services
|   |       +-- config.py          #   YAML config loader with env var overrides
|   |       +-- redis_streams.py   #   Async Redis Streams publish/consume/ack
|   |       +-- s3_client.py       #   S3 upload/download for images and bytes
|   |       +-- models.py          #   Pydantic models for all inter-service messages
|   |       +-- health.py          #   FastAPI health check router factory
|   |
|   +-- fhir_service/              # Service 7: FHIR conversion (BioLORD + DSPy)
|   |   +-- app.py                 #   FastAPI app with lifespan (loads classifier)
|   |   +-- consumer.py            #   Redis consumer: classify, extract, store
|   |   +-- classifier.py          #   HITypeClassifier (SetFit or cosine similarity)
|   |   +-- normalizer.py          #   Unify plain/HTML/digital text with [PAGE N] markers
|   |   +-- dspy_modules/          #   DSPy signatures, modules, assertions
|   |   |   +-- signatures.py      #     ClassifyHIType + ExtractToTemplate signatures
|   |   |   +-- extract_module.py  #     ChainOfThought extraction with validation
|   |   |   +-- classify_module.py #     ChainOfThought classification (LLM fallback)
|   |   |   +-- assertions.py      #     JSON validation, schema matching, PII checks
|   |   +-- templates/             #   ABDM FHIR JSON templates (one per HI Type)
|   |   +-- models/                #   Fine-tuned BioLORD-2023 model checkpoint
|   |
|   +-- ocr_service/               # Legacy monolith (retained, not in active pipeline)
|   |   +-- core/                  #   OCR engines, preprocessing, quality analysis
|   |   +-- module/                #   Medical FHIR converter (ABDM), shared utilities
|   |   +-- api/                   #   Legacy FastAPI endpoints
|   |
|   +-- compiled/                  # Build artifacts (bytecode, wheel)
|
+-- config/
|   +-- services.yaml              # Central config for ALL 8 services (ports, streams, thresholds)
|   +-- engine_config.yaml         # OCR engine config (Surya, LightOnOCR, VLM routing)
|   +-- environments/              # Environment-specific overrides
|   +-- prompts/                   # LLM prompt templates
|
+-- deploy/
|   +-- k8s/                       # Kubernetes manifests (one per service + infra)
|   |   +-- namespace.yaml         #   ocr-pipeline namespace
|   |   +-- redis.yaml             #   Redis 7 Alpine with AOF
|   |   +-- postgres.yaml          #   PostgreSQL 13 with PVC
|   |   +-- gateway.yaml           #   Gateway deployment + service
|   |   +-- prep.yaml              #   Prep deployment + service
|   |   +-- validator.yaml         #   Validator deployment + service
|   |   +-- orchestrator.yaml      #   Orchestrator deployment + service
|   |   +-- surya-gpu.yaml         #   Surya GPU deployment (A100, nvidia.com/gpu: 1)
|   |   +-- lightonocr-gpu.yaml    #   LightOnOCR GPU deployment (A100)
|   |   +-- post-extraction.yaml   #   Post-extraction deployment
|   |   +-- fhir-service.yaml      #   FHIR service deployment
|   |   +-- vllm-server.yaml       #   vLLM Gemma 3 27B deployment (A100)
|   |   +-- keda-scalers.yaml      #   KEDA autoscaling for 5 services
|   |   +-- db-secret.yaml         #   Database credentials secret
|   +-- docker/
|       +-- docker-compose.yml     #   Compose for local multi-container dev
|       +-- Dockerfile.*           #   Per-service Dockerfiles (8 total)
|       +-- .env.example           #   Environment variable template
|
+-- tests/
|   +-- services/                  # Microservice unit tests (all mocked, no infra needed)
|   |   +-- test_gateway.py        #   Gateway API upload, dedup, job polling
|   |   +-- test_prep.py           #   PDF split, quality analysis, adaptive DPI
|   |   +-- test_validator.py      #   Medical keyword matching, doc type patterns
|   |   +-- test_orchestrator.py   #   Layout routing, fan-out, merge, job state
|   |   +-- test_surya_gpu.py      #   Batch engine, consumer, batcher
|   |   +-- test_lightonocr_gpu.py #   VLM engine, consumer
|   |   +-- test_post_extraction.py#   Normalizer, medical extractor
|   |   +-- test_fhir_classifier.py#   HITypeClassifier cosine + SetFit modes
|   |   +-- test_fhir_consumer.py  #   FHIR consumer end-to-end
|   |   +-- test_fhir_dspy.py      #   DSPy signatures, extraction, assertions
|   |   +-- test_fhir_normalizer.py#   HTML stripping, page markers
|   |   +-- test_shared_models.py  #   All Pydantic model validation
|   |   +-- test_shared_redis.py   #   RedisStreamClient publish/consume/ack
|   |   +-- test_shared_s3.py      #   S3Client upload/download/exists
|   +-- (other legacy test files)
|
+-- scripts/
|   +-- finetune_biolord.py        # Fine-tune BioLORD-2023 on mega corpus with SetFit
|   +-- process_samples.py         # Run OCR on sample documents
|   +-- process_and_convert_to_fhir.py  # End-to-end OCR + FHIR conversion script
|   +-- intelligent_ocr_pipeline.py     # Standalone intelligent pipeline script
|
+-- docs/
|   +-- fhir-conversion-service-design.docx   # FHIR service design document
|   +-- ocr-microservices-architecture.pptx    # Architecture presentation
|   +-- FHIR_AUTO_CONVERSION_GUIDE.md          # FHIR conversion guide
|   +-- FHIR_RESOURCE_MAPPING.md               # FHIR resource mapping reference
|   +-- project_tree.txt                        # Full project tree snapshot
|
+-- checkpoints/                   # ML model training checkpoints
+-- pyproject.toml                 # Python package config (hatchling, deps, tools)
+-- Dockerfile                     # Standalone OCR service container
+-- CLAUDE.md                      # AI assistant instructions
```

### The `shared/` Package

Every microservice imports from `ocr_pipeline.shared`. This package provides five foundational components:

| Module | What It Does |
|--------|-------------|
| `config.py` | Loads `config/services.yaml`, merges `defaults` with per-service config, applies environment variable overrides (`REDIS_URL`, `S3_BUCKET`, `S3_ENDPOINT`, `DATABASE_URL`). Every service calls `load_service_config("service_name")` at startup. |
| `redis_streams.py` | `RedisStreamClient` wraps async Redis with `publish()` (serializes Pydantic models to JSON), `consume()` (reads from consumer groups), `ack()`, `ensure_group()`, and `health_check()`. All inter-service communication flows through this class. |
| `s3_client.py` | `S3Client` provides `upload_bytes()`, `download_bytes()`, `upload_image()` (OpenCV ndarray to PNG), `download_image()` (PNG to ndarray), and `exists()`. Used by every service that reads or writes document data. |
| `models.py` | Pydantic v2 models that define the contract between services: `JobMessage`, `PrepResult`, `ValidationResult`, `LayoutResult`, `OCRRegionRequest`, `OCRRegionResult`, `MergedDocument`, `PostExtractionResult`. These are serialized to JSON in Redis Streams. |
| `health.py` | `create_health_router()` factory that creates a `/health` endpoint for any FastAPI service. Accepts an optional async `check_fn` for deep health checks (e.g., "is the GPU model loaded?"). |

---

## 6. The 8 Microservices

### 6.1 Gateway API (Port 8000)

**What it does:** The Gateway is the system's front door. It exposes a REST API for document upload (`POST /api/v1/documents`) and job status polling (`GET /api/v1/jobs/{job_id}`). On upload, it computes a SHA-256 hash of the document for deduplication (returning the existing job ID if the same document was already processed), uploads the raw file to S3, creates a job record in PostgreSQL, and publishes a `JobMessage` to the `jobs:incoming` Redis stream. A background consumer thread reads from `jobs:done` and updates the job's status and result S3 key in the database.

**Consumes from:** `jobs:done`
**Publishes to:** `jobs:incoming`

**Key files:**
| File | Description |
|------|-------------|
| `src/ocr_pipeline/gateway/app.py` | FastAPI app with upload and poll endpoints |
| `src/ocr_pipeline/gateway/consumer.py` | `GatewayConsumer` reads completed jobs, updates DB |
| `src/ocr_pipeline/gateway/db.py` | `JobDB` class -- PostgreSQL job table, dedup index, CRUD |

**Runs on:** CPU (256 Mi request, 512 Mi limit). Horizontally scalable -- multiple replicas behind a load balancer.

**How to test:**
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_gateway.py --noconftest -v
```

---

### 6.2 Prep Service (Port 8001)

**What it does:** The Prep Service is responsible for turning raw uploads into clean, OCR-ready page images. For PDFs, it uses PyMuPDF to detect whether the document is born-digital (has embedded text), scanned (no text), or hybrid. Born-digital pages have their text extracted directly -- no OCR needed. Scanned pages are rendered to images at an adaptive DPI: a quality analysis is run on the first page, and if quality is poor (blur, low contrast, skew), the DPI is bumped from 200 to 300. Each page image is then preprocessed if needed (deskew, CLAHE contrast enhancement, denoising) and uploaded to S3. For raw image uploads, the same quality-conditional preprocessing is applied.

**Consumes from:** `jobs:incoming`
**Publishes to:** `jobs:prepped`

**Key files:**
| File | Description |
|------|-------------|
| `src/ocr_pipeline/prep/consumer.py` | `PrepConsumer` with `_process_pdf()` and `_process_image()` |
| `src/ocr_pipeline/prep/pdf_handler.py` | `detect_pdf_type()`, `extract_digital_text()`, `render_pages()` using PyMuPDF |
| `src/ocr_pipeline/prep/image_cleaner.py` | `analyze_quality()` (blur/contrast/resolution/skew scoring), `choose_dpi()`, `preprocess_if_needed()`, `deskew()`, `enhance_contrast()`, `denoise()` |
| `src/ocr_pipeline/prep/app.py` | FastAPI app with health endpoint |

**Runs on:** CPU (512 Mi-1 Gi). Uses a `ThreadPoolExecutor` with configurable worker count (default 4) for parallel PDF rendering.

**How to test:**
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_prep.py --noconftest -v
```

---

### 6.3 Document Validator (Port 8002)

**What it does:** The Validator acts as a gatekeeper that prevents non-medical documents from consuming GPU resources. It takes the first page's text (from digital extraction or a quick OCR pass) and checks it against a configurable list of medical keywords (e.g., "patient", "diagnosis", "prescription", "hemoglobin", "mg", "tablet"). If fewer than 30% of the expected keywords are found, the document is rejected with `is_target=false`. If it passes, the validator also classifies the document type (prescription, lab report, discharge summary, radiology) based on keyword pattern overlap. The validator interface is pluggable -- `MedicalValidator` extends `DocumentValidator` (an abstract base class), so you can swap in a different validator for non-medical industries.

**Consumes from:** `jobs:prepped`
**Publishes to:** `jobs:validated`

**Key files:**
| File | Description |
|------|-------------|
| `src/ocr_pipeline/validator/consumer.py` | `ValidatorConsumer` -- reads prepped results, runs validation |
| `src/ocr_pipeline/validator/medical.py` | `MedicalValidator` -- keyword matching, doc type pattern classification |
| `src/ocr_pipeline/validator/base.py` | `DocumentValidator` abstract base class (pluggable per industry) |
| `src/ocr_pipeline/validator/app.py` | FastAPI app with health endpoint |

**Runs on:** CPU (256 Mi). Extremely lightweight -- keyword matching is sub-millisecond.

**How to test:**
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_validator.py --noconftest -v
```

---

### 6.4 Orchestrator (Port 8003)

**What it does:** The Orchestrator is the pipeline's brain. It consumes three different streams and manages the entire lifecycle of a document's OCR processing. When it receives a validated document, it sends page images to Surya GPU for layout analysis. When layout results come back, it examines each detected region's label and routes it to the correct OCR engine: printed text regions (Text, Paragraph, Title, Header, Footer, Table) go to Surya OCR via `jobs:ocr:surya`, handwritten regions go to LightOnOCR via `jobs:ocr:lightonocr`, and figures/images are skipped. It tracks how many regions were fanned out using a Redis hash (`JobStateManager`), and as OCR results arrive on `jobs:ocr:results`, it increments the completion counter. When all regions are done, it merges results in spatial reading order (sorted by page number, then top-to-bottom, then left-to-right) and publishes the unified document to `jobs:merge:complete`.

**Consumes from:** `jobs:validated`, `jobs:layout:results`, `jobs:ocr:results`
**Publishes to:** `jobs:layout`, `jobs:ocr:surya`, `jobs:ocr:lightonocr`, `jobs:merge:complete`

**Key files:**
| File | Description |
|------|-------------|
| `src/ocr_pipeline/orchestrator/consumer.py` | `OrchestratorConsumer` -- the main event loop handling 3 message types |
| `src/ocr_pipeline/orchestrator/router.py` | `RegionRouter` -- maps layout labels to OCR engine targets |
| `src/ocr_pipeline/orchestrator/merger.py` | `merge_regions()` -- spatial reading-order sort; `merge_and_group()` -- group by page |
| `src/ocr_pipeline/orchestrator/job_state.py` | `JobStateManager` -- Redis hash-based tracking of region fan-out/completion |
| `src/ocr_pipeline/orchestrator/app.py` | FastAPI app with health endpoint |

**Runs on:** CPU (512 Mi-1 Gi). Stateless except for Redis job state hashes. The orchestrator does no heavy computation itself -- it coordinates.

**How to test:**
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_orchestrator.py --noconftest -v
```

---

### 6.5 Surya GPU (Port 8004)

**What it does:** The Surya GPU service is the primary OCR engine. It runs two models on a single GPU through a shared `FoundationPredictor`: a layout detection model that identifies regions (text blocks, headers, tables, handwriting, figures) and a recognition model that reads text from those regions. The service operates in batch mode for throughput -- a `Batcher` collects incoming requests until a batch is full (layout: 16 pages, OCR: 64 regions) or a timeout expires (500 ms), then processes the entire batch in a single GPU forward pass. The consumer loop prioritizes OCR requests over layout requests to avoid starving the recognition pipeline.

**Consumes from:** `jobs:layout`, `jobs:ocr:surya`
**Publishes to:** `jobs:layout:results`, `jobs:ocr:results`

**Key files:**
| File | Description |
|------|-------------|
| `src/ocr_pipeline/surya_gpu/engine.py` | `SuryaBatchEngine` -- wraps Surya's `RecognitionPredictor`, `DetectionPredictor`, `LayoutPredictor`. Auto-detects device (CUDA/MPS/CPU). Returns `OCRResult` with text, confidence, line-level bboxes. |
| `src/ocr_pipeline/surya_gpu/consumer.py` | `SuryaGPUConsumer` -- dual-stream consumer with priority batching |
| `src/ocr_pipeline/surya_gpu/batcher.py` | `Batcher` -- collects items until `max_size` or `timeout_ms`, then flushes |
| `src/ocr_pipeline/surya_gpu/app.py` | FastAPI app with GPU readiness health check |

**Runs on:** A100 24 GB GPU. Requests: 16 Gi memory, 4 CPU, 1 GPU. Limits: 28 Gi memory, 8 CPU, 1 GPU. Startup probe allows 150 seconds for model loading.

**How to test:**
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_surya_gpu.py --noconftest -v
```

---

### 6.6 LightOnOCR GPU (Port 8005)

**What it does:** LightOnOCR handles the regions that Surya's layout model labels as "Handwriting." It uses `lightonai/LightOnOCR-2-1B`, a vision-language model (VLM) specifically designed for handwritten text recognition. Unlike traditional OCR which outputs plain text, LightOnOCR outputs HTML that preserves the spatial structure of handwritten content (tables, columns). The engine processes one region at a time (VLMs are memory-intensive), converts the image to a chat-style prompt, and generates up to 1024 tokens. Confidence is estimated via a word-count heuristic (since VLMs do not natively output confidence scores): if the output has more than 5 words, confidence scales linearly up to a cap of 85%.

**Consumes from:** `jobs:ocr:lightonocr`
**Publishes to:** `jobs:ocr:results`

**Key files:**
| File | Description |
|------|-------------|
| `src/ocr_pipeline/lightonocr_gpu/engine.py` | `LightOnOCREngine` -- loads model and processor from HuggingFace, runs `generate()`, strips `[ASSISTANT]` tags from output. `load()` auto-detects device and dtype (bfloat16 on CUDA, float32 on MPS/CPU). `unload()` frees GPU memory. |
| `src/ocr_pipeline/lightonocr_gpu/consumer.py` | `LightOnOCRConsumer` -- downloads crop images from S3, runs recognition, publishes results with `format="html"` and `source="lightonocr"` |
| `src/ocr_pipeline/lightonocr_gpu/app.py` | FastAPI app with model-loaded health check |

**Runs on:** A100 24 GB GPU. The 2.1B parameter model fits comfortably in 24 GB with bfloat16 precision.

**How to test:**
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_lightonocr_gpu.py --noconftest -v
```

---

### 6.7 FHIR Service (Port 8007)

**What it does:** The FHIR Service is the final intelligence layer. It takes the merged OCR text from the Orchestrator and produces ABDM-compliant structured JSON. The process has three stages:

1. **Normalization:** The `normalizer` unifies three text formats -- plain text from Surya, HTML from LightOnOCR, and raw text from PyMuPDF -- into a single clean text string with `[PAGE N]` markers between pages. HTML tags are stripped while preserving table structure (table cells become pipe-delimited).

2. **Classification:** The `HITypeClassifier` uses a fine-tuned BioLORD-2023 model (via SetFit) to classify the text into one of 7 ABDM HI Types in approximately 15 ms. If the confidence is below 0.85 or the margin between top-2 predictions is below 0.05, the classifier flags `needs_fallback=true`, and a DSPy `ClassifyModule` sends the text to Gemma 3 27B via vLLM for a more reliable (but slower, 2-3 second) classification.

3. **Extraction:** The service loads the appropriate JSON template (e.g., `prescription.json`) and sends the OCR text + template to Gemma 3 27B through DSPy's `ExtractToTemplate` signature. DSPy's `ChainOfThought` generates the filled JSON, and assertion checks validate that the output is parseable JSON and contains all required template keys. The result is uploaded to S3.

**Consumes from:** `jobs:merge:complete`
**Publishes to:** `jobs:done`

**Key files:**
| File | Description |
|------|-------------|
| `src/fhir_service/consumer.py` | `FHIRConsumer` -- the main processing loop: normalize, classify, load template, extract, upload |
| `src/fhir_service/classifier.py` | `HITypeClassifier` -- dual-mode: fine-tuned SetFit (preferred) or cosine similarity against reference embeddings |
| `src/fhir_service/normalizer.py` | `normalize_pages()` -- unifies plain/HTML/digital text with page markers |
| `src/fhir_service/app.py` | FastAPI app with classifier-loaded health check |
| `src/fhir_service/dspy_modules/signatures.py` | `ClassifyHIType` and `ExtractToTemplate` DSPy signatures |
| `src/fhir_service/dspy_modules/extract_module.py` | `ExtractModule` -- ChainOfThought extraction with JSON validation assertions |
| `src/fhir_service/dspy_modules/classify_module.py` | `ClassifyModule` -- ChainOfThought classification (Gemma 3 fallback) |
| `src/fhir_service/dspy_modules/assertions.py` | `validate_json()`, `matches_schema()`, `valid_hi_type()`, `non_empty_pii()`, `medications_have_name()`, `lab_values_have_units()` |
| `src/fhir_service/templates/*.json` | 8 ABDM FHIR JSON templates (one per HI Type + unknown fallback) |

**Runs on:** CPU for classification (BioLORD is a small model). Extraction calls vLLM over HTTP (GPU is on the vLLM server). Memory: 1-2 Gi for the sentence-transformer model.

**How to test:**
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_classifier.py tests/services/test_fhir_consumer.py tests/services/test_fhir_dspy.py tests/services/test_fhir_normalizer.py --noconftest -v
```

---

### 6.8 vLLM Server (Port 8000 internal)

**What it does:** The vLLM server runs Gemma 3 27B IT with AWQ 4-bit quantization, exposing an OpenAI-compatible `/v1/chat/completions` endpoint. The FHIR Service's DSPy modules call this endpoint for HI Type classification fallback and structured data extraction. AWQ quantization reduces the 27B model's memory footprint from ~54 GB (float16) to ~14 GB, fitting comfortably on a single A100 24 GB GPU with 0.9 GPU memory utilization. The maximum context length is 8192 tokens, which accommodates even lengthy multi-page OCR documents.

**Consumes from:** N/A (HTTP server, not a stream consumer)
**Publishes to:** N/A

**Key files:**
| File | Description |
|------|-------------|
| `deploy/k8s/vllm-server.yaml` | Kubernetes deployment: model args, GPU resources, HF token secret, health probes |
| `config/services.yaml` (vllm_server section) | Model name, quantization, max_model_len, gpu_memory_utilization |

**Runs on:** A100 24 GB GPU. Requests: 28 Gi memory, 1 GPU. Startup probe allows up to 360 seconds for model download and loading.

**How to test:** The vLLM server is tested indirectly through the FHIR Service's DSPy module tests (which mock the HTTP calls). For integration testing with a live vLLM instance:

```bash
# Check health
curl http://vllm-gemma:8000/health

# Test inference
curl http://vllm-gemma:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "google/gemma-3-27b-it", "messages": [{"role": "user", "content": "Classify this medical document: Tab Paracetamol 500mg"}]}'
```

---

## 7. The OCR Pipeline Flow

Here is a step-by-step walkthrough of what happens when a user uploads a 6-page scanned prescription PDF.

### Step 1: Upload to Gateway

The user sends a `POST /api/v1/documents` request with the PDF as a multipart file upload.

The Gateway:
- Reads the file bytes and computes a SHA-256 hash
- Checks PostgreSQL for an existing completed job with the same hash (dedup). If found, returns the existing job ID immediately with `status: "duplicate"`
- Generates a UUID job ID (e.g., `a1b2c3d4-...`)
- Uploads the raw PDF to S3 at `jobs/a1b2c3d4/raw/prescription.pdf`
- Inserts a row into the `jobs` table with `status='processing'`
- Publishes a `JobMessage` to `jobs:incoming` with the job ID, S3 key, and file type `"pdf"`
- Returns `202 Accepted` with `{"job_id": "a1b2c3d4-...", "status": "processing"}`

### Step 2: Prep Service Processes the PDF

The Prep consumer picks up the message from `jobs:incoming`:

- Downloads the raw PDF from S3
- Runs `detect_pdf_type()`: opens the PDF with PyMuPDF, samples the first 3 pages, counts words per page. Since this is a scanned document, no pages have >= 50 words of embedded text, so `type="scanned"`
- Since all 6 pages need OCR, renders page 0 at 200 DPI as a quality sample
- Runs `analyze_quality()` on the sample: checks Laplacian variance (blur), pixel std deviation (contrast), resolution, and Hough line detection (skew). Suppose quality score = 62 (below threshold 70)
- `choose_dpi()` bumps DPI to 300 because quality is poor
- Re-renders all 6 pages at 300 DPI
- For each page, `preprocess_if_needed()` runs: detects skew and applies rotation correction, enhances contrast with CLAHE, denoises
- Uploads 6 cleaned PNG images to S3: `jobs/a1b2c3d4/pages/page_000.png` through `page_005.png`
- Publishes a `PrepResult` to `jobs:prepped` with the 6 S3 keys and `page_count=6`

### Step 3: Validator Checks Medical Keywords

The Validator consumer picks up the message from `jobs:prepped`:

- Since there are no digital text pages (it's scanned), it downloads `page_000.png` from S3
- Extracts words from the image using a quick text check (or uses the first page's OCR text if available)
- Runs `MedicalValidator.validate()`: finds keywords like "prescription", "tablet", "mg", "dosage", "patient" -- 8 matches out of a required 5, giving score = 1.0
- Matches against doc type patterns: "prescription" pattern has the most keyword overlap (rx, prescription, medication, dosage, tablet, mg)
- Publishes a `ValidationResult` to `jobs:validated`: `is_target=true`, `doc_type="prescription"`, `confidence=1.0`

### Step 4: Orchestrator Requests Layout Analysis

The Orchestrator picks up the `ValidationResult` from `jobs:validated`:

- Since `is_target=true`, it publishes an `OCRRegionRequest` to `jobs:layout` requesting layout analysis of the document's pages

### Step 5: Surya GPU Runs Layout Detection

The Surya GPU consumer picks up the layout request from `jobs:layout`:

- Downloads the 6 page images from S3
- Adds them to the layout batcher. Once the batch has 6 items (or timeout expires), flushes
- Runs `SuryaBatchEngine.layout_batch()`: processes all 6 images in a single GPU forward pass
- For each page, returns detected regions with labels: most are "Text" or "Paragraph", but page 3 has a "Handwriting" region (the doctor's signature and handwritten notes) and page 5 has a "Table" region (medication list)
- Publishes a `LayoutResult` to `jobs:layout:results` with all pages and their regions

### Step 6: Orchestrator Routes Regions to OCR Engines

The Orchestrator picks up the `LayoutResult` from `jobs:layout:results`:

- Iterates through all regions across all 6 pages
- Uses `RegionRouter.route()` for each region:
  - "Text", "Paragraph", "Title", "Header", "Footer", "Table" labels -> route to `surya` -> published to `jobs:ocr:surya`
  - "Handwriting" label on page 3 -> route to `lightonocr` -> crops the region, uploads to S3, published to `jobs:ocr:lightonocr`
  - "Figure" or "Image" labels -> skipped
- Suppose 14 printed regions and 1 handwriting region = 15 total
- Creates a Redis hash via `JobStateManager`: `total_regions=15`, `completed_regions=0`

### Step 7: Parallel OCR Processing

**Surya GPU** picks up the 14 printed-text region requests from `jobs:ocr:surya`:
- Collects regions into batches of up to 64
- For each region, downloads the page image, crops to the region's bounding box
- Runs `SuryaBatchEngine.recognize_batch()` on the batch
- For each region, publishes an `OCRRegionResult` to `jobs:ocr:results` with `format="plain"`, `source="surya"`

**LightOnOCR GPU** picks up the 1 handwriting region from `jobs:ocr:lightonocr`:
- Downloads the cropped region image from S3
- Runs `LightOnOCREngine.recognize()`: creates a chat prompt with the image, generates up to 1024 tokens
- Output is HTML (e.g., `<p>Dr. Sharma<br/>Rx: Take as directed</p>`)
- Publishes an `OCRRegionResult` to `jobs:ocr:results` with `format="html"`, `source="lightonocr"`

### Step 8: Orchestrator Merges Results

As each `OCRRegionResult` arrives on `jobs:ocr:results`:

- The Orchestrator stores the result in the Redis hash and increments `completed_regions`
- After the 15th result arrives, `is_complete()` returns `true`
- Retrieves all 15 region results from Redis
- Runs `merge_regions()`: sorts by page number, then by y-coordinate (top), then by x-coordinate (left) -- producing reading order
- Publishes a `MergedDocument` to `jobs:merge:complete` with all pages and their merged, ordered regions

The merged document now contains the complete text of the 6-page prescription, with the handwritten region's HTML normalized alongside the printed text.

---

## 8. The FHIR Conversion Flow

The FHIR Service picks up the `MergedDocument` from `jobs:merge:complete` and converts it to ABDM-compliant structured JSON.

### Step 1: Normalization

The `normalizer.normalize_pages()` function processes the merged document:

- Iterates through pages sorted by page number
- For each page, adds a `[PAGE N]` marker (1-indexed)
- For each region within the page:
  - If `format="plain"` (from Surya or PyMuPDF): appends text as-is
  - If `format="html"` (from LightOnOCR): strips HTML tags while preserving structure (`<br>` becomes newlines, `</td>` becomes ` | `, `</tr>` becomes newlines)

Result: a single clean text string like:
```
[PAGE 1]
Prescription Date: 15/03/2025
Patient Name: Rajesh Kumar
Age: 45 years
...
[PAGE 3]
Dr. Sharma
Rx: Take as directed
...
[PAGE 5]
Tab Paracetamol | 500mg | 1-0-1 | 5 days
Cap Amoxicillin | 250mg | TID | 7 days
```

### Step 2: HI Type Classification (BioLORD)

The `HITypeClassifier` classifies the normalized text:

- **If fine-tuned SetFit model exists** (at `src/fhir_service/models/biolord-hitype/`):
  - Runs `model.predict()` -- returns the predicted label index
  - Runs `model.predict_proba()` -- returns probability distribution across all 7 HI Types
  - Maps the index to a label name via `label_mapping.json`
  - Classification takes approximately 15 ms on CPU

- **If only base BioLORD-2023 is available** (no fine-tuned model):
  - Encodes the text using the sentence-transformer
  - Computes cosine similarity against 7 pre-computed reference embeddings (one per HI Type)
  - Picks the highest-scoring type

- The classifier returns `{"hi_type": "Prescription", "confidence": 0.94, "needs_fallback": false}`

### Step 3: LLM Fallback (If Needed)

If `confidence < 0.85` or the margin between top-2 scores is below `0.05`:

- The `ClassifyModule` (DSPy) sends the text to Gemma 3 27B via vLLM
- DSPy's `ChainOfThought` reasoning generates a classification with explanation
- This takes 2-3 seconds but is more reliable for edge cases
- Replaces the BioLORD classification

### Step 4: Template Loading

Based on the classified HI Type, the consumer loads the corresponding template:

```python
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
```

For "Prescription", the template (`src/fhir_service/templates/prescription.json`) defines the expected structure: `smartData.medications[]` (with name, dose, frequency, duration), `smartData.diagnosis[]`, `smartData.symptoms[]`, `pii.document[].Patient` (Name, Gender, Age), and more.

### Step 5: Structured Extraction via DSPy + Gemma 3

The `ExtractModule` sends three inputs to Gemma 3 27B through the `ExtractToTemplate` DSPy signature:

- `ocr_text`: the normalized text (may span multiple pages)
- `hi_type`: "Prescription"
- `template_schema`: the JSON template as a string

DSPy's `ChainOfThought` generates a reasoning trace followed by the filled JSON. The module then validates the output:

1. `validate_json()` -- is the output valid JSON?
2. `matches_schema()` -- does the output contain all keys from the template?

If either check fails, DSPy's `Assert` mechanism retries the generation (up to `max_retries` times).

### Step 6: Upload and Complete

- The filled JSON is enriched with `extractedText` (the raw OCR text) and `hiTypeConfidence` (the classification score)
- Uploaded to S3 at `jobs/{job_id}/output/fhir_result.json`
- A `PostExtractionResult` is published to `jobs:done` with `status="completed"` and the S3 key
- The Gateway consumer reads this, updates the PostgreSQL job row to `status='completed'` with the result S3 key
- The user polls `GET /api/v1/jobs/{job_id}` and receives the completed result

---

## 9. Configuration

### `config/services.yaml` -- The Central Configuration File

Every configurable value in the system lives in this file. The design rule is **no hardcoding** -- all thresholds, stream names, ports, batch sizes, model names, and routing labels are read from this YAML at service startup.

The file has two top-level sections:

```yaml
defaults:          # Shared across all services
  redis_url: "redis://localhost:6379"
  s3_bucket: "ocr-pipeline"
  s3_endpoint: null
  db_url: "postgresql://localhost/ocr_pipeline"
  s3_key_prefix: "jobs"
  redis_job_key_prefix: "job"

services:          # Per-service configuration
  gateway:
    port: 8000
    streams: ...
  prep:
    port: 8001
    ...
```

When a service calls `load_service_config("prep")`, the config loader merges `defaults` with `services.prep`, then applies environment variable overrides. The merge order is: `defaults` < `services.{name}` < `environment variables`.

### Complete Configuration Reference

#### Defaults Section

| Key | Type | Default | Description |
|-----|------|---------|-------------|
| `redis_url` | string | `redis://localhost:6379` | Redis connection URL |
| `s3_bucket` | string | `ocr-pipeline` | S3 bucket name for all document storage |
| `s3_endpoint` | string | `null` | S3 endpoint URL (for MinIO/LocalStack, null for AWS) |
| `db_url` | string | `postgresql://localhost/ocr_pipeline` | PostgreSQL connection string |
| `s3_key_prefix` | string | `jobs` | Prefix for all S3 keys (e.g., `jobs/{job_id}/...`) |
| `redis_job_key_prefix` | string | `job` | Prefix for Redis job state hashes (e.g., `job:{job_id}`) |

#### Gateway

| Key | Default | Description |
|-----|---------|-------------|
| `port` | `8000` | HTTP server port |
| `streams.publish` | `["jobs:incoming"]` | Stream to publish new jobs to |
| `streams.consume` | `["jobs:done"]` | Stream to read completed jobs from |
| `consumer_group` | `"gateway-group"` | Redis consumer group name |

#### Prep

| Key | Default | Description |
|-----|---------|-------------|
| `port` | `8001` | HTTP server port |
| `workers` | `4` | ThreadPoolExecutor workers for parallel PDF rendering |
| `adaptive_dpi.clean_printed` | `200` | DPI for high-quality scanned pages |
| `adaptive_dpi.poor_quality` | `300` | DPI for low-quality or handwritten pages |
| `quality_threshold` | `70` | Quality score below which preprocessing is triggered |
| `min_digital_words` | `50` | Minimum words per page to classify as born-digital |
| `sample_pages_for_type` | `3` | Number of pages to sample for PDF type detection |
| `quality_thresholds.blur_laplacian_var` | `100.0` | Laplacian variance threshold for blur detection |
| `quality_thresholds.contrast_std` | `50.0` | Pixel standard deviation threshold for contrast |
| `quality_thresholds.min_height` | `600` | Minimum acceptable image height (px) |
| `quality_thresholds.min_width` | `800` | Minimum acceptable image width (px) |
| `pdf_type_thresholds.born_digital_ratio` | `0.8` | Ratio above which PDF is classified born-digital |
| `pdf_type_thresholds.scanned_ratio` | `0.2` | Ratio below which PDF is classified scanned |

#### Validator

| Key | Default | Description |
|-----|---------|-------------|
| `port` | `8002` | HTTP server port |
| `min_keyword_score` | `0.3` | Minimum keyword match ratio to pass validation |
| `keywords_for_match` | `5` | Denominator for keyword score calculation |
| `medical_keywords` | (30+ keywords) | List of medical keywords to search for |
| `doc_type_patterns` | (4 patterns) | Keyword lists per document type (prescription, lab_report, etc.) |

#### Orchestrator

| Key | Default | Description |
|-----|---------|-------------|
| `port` | `8003` | HTTP server port |
| `timeouts.surya_region_s` | `30` | Timeout for a single Surya OCR region (seconds) |
| `timeouts.lightonocr_region_s` | `60` | Timeout for a single LightOnOCR region (seconds) |
| `timeouts.job_total_s` | `300` | Total timeout for an entire job (seconds) |
| `region_routing.surya_labels` | `["Text", "Paragraph", "Title", "Header", "Footer", "Table"]` | Layout labels routed to Surya OCR |
| `region_routing.lightonocr_labels` | `["Handwriting"]` | Layout labels routed to LightOnOCR |
| `region_routing.skip_labels` | `["Figure", "Image"]` | Layout labels that are skipped (no OCR) |
| `region_routing.default_route` | `"surya"` | Default route for unrecognized labels |

#### Surya GPU

| Key | Default | Description |
|-----|---------|-------------|
| `port` | `8004` | HTTP server port |
| `batch.layout_max_pages` | `16` | Maximum pages per layout detection batch |
| `batch.ocr_max_regions` | `64` | Maximum regions per OCR recognition batch |
| `batch.collect_timeout_ms` | `500` | Time to wait for a batch to fill before flushing |
| `device` | `"auto"` | Force GPU device (auto/cuda/mps/cpu) |

#### LightOnOCR GPU

| Key | Default | Description |
|-----|---------|-------------|
| `port` | `8005` | HTTP server port |
| `model` | `"lightonai/LightOnOCR-2-1B"` | HuggingFace model name |
| `max_tokens` | `1024` | Maximum generation tokens per region |
| `device` | `"auto"` | Force GPU device |
| `confidence_heuristic.min_words_for_good` | `5` | Word count threshold for reasonable confidence |
| `confidence_heuristic.low_confidence` | `30.0` | Confidence assigned when word count is low |
| `confidence_heuristic.word_multiplier` | `2.0` | Score = word_count * multiplier |
| `confidence_heuristic.max_confidence` | `85.0` | Maximum possible confidence score |

#### FHIR Service

| Key | Default | Description |
|-----|---------|-------------|
| `port` | `8007` | HTTP server port |
| `classification.model` | `"FremyCompany/BioLORD-2023"` | Base model (or path to fine-tuned SetFit model) |
| `classification.confidence_threshold` | `0.85` | Below this, LLM fallback is triggered |
| `classification.margin_threshold` | `0.05` | If top-2 predictions are within this margin, fallback |
| `classification.fallback_to_llm` | `true` | Whether to enable LLM fallback |
| `extraction.vllm_url` | `"http://vllm-gemma:8000/v1"` | vLLM server endpoint |
| `extraction.model` | `"google/gemma-3-27b-it"` | LLM model name |
| `extraction.max_retries` | `3` | DSPy assertion retry count |
| `extraction.max_tokens` | `4096` | Maximum tokens for extraction response |
| `templates_dir` | `"src/fhir_service/templates"` | Path to FHIR JSON templates |

#### vLLM Server

| Key | Default | Description |
|-----|---------|-------------|
| `port` | `8000` | Internal HTTP port (not exposed externally) |
| `model` | `"google/gemma-3-27b-it"` | HuggingFace model to serve |
| `quantization` | `"awq"` | Quantization method (AWQ 4-bit) |
| `max_model_len` | `8192` | Maximum context length |
| `gpu_memory_utilization` | `0.9` | Fraction of GPU memory to use |

### Environment Variable Overrides

These environment variables override values from `services.yaml`:

| Variable | Overrides | Example |
|----------|-----------|---------|
| `REDIS_URL` | `defaults.redis_url` | `redis://redis.ocr-pipeline.svc.cluster.local:6379` |
| `S3_BUCKET` | `defaults.s3_bucket` | `production-ocr-documents` |
| `S3_ENDPOINT` | `defaults.s3_endpoint` | `http://minio:9000` (for MinIO) |
| `DATABASE_URL` | `defaults.db_url` | `postgresql://user:pass@postgres:5432/ocr_pipeline` |
| `TORCH_DEVICE` | Device selection | `cuda`, `mps`, `cpu` |
| `SERVICES_CONFIG_PATH` | Config file location | `/etc/ocr-pipeline/services.yaml` |
| `HUGGING_FACE_HUB_TOKEN` | HF model downloads | (token for gated models) |

---

## 10. Running Locally (Mac Development)

Local development on a Mac (especially Apple Silicon with MPS) is fully supported for everything except vLLM (which requires a Linux CUDA GPU).

### Running Surya OCR on MPS

Surya's `SuryaBatchEngine` auto-detects MPS on Apple Silicon:

```bash
PYTHONPATH=src .venv/bin/python -c "
from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
import cv2

engine = SuryaBatchEngine()
success = engine.initialize()
print(f'Initialized: {success}')

# Layout analysis
img = cv2.imread('path/to/document.png')
layout = engine.layout_batch([img])
for region in layout[0]['regions']:
    print(f'  {region[\"label\"]:15s} bbox={region[\"bbox\"]}')

# OCR
results = engine.recognize_batch([img])
print(f'Text: {results[0].text[:200]}...')
print(f'Confidence: {results[0].confidence:.2f}')
print(f'Lines: {len(results[0].line_texts)}')
"
```

### Running Tests Without Redis/S3

All microservice tests use mocks. No infrastructure is required:

```bash
# Run all service tests (123 tests)
PYTHONPATH=src .venv/bin/python -m pytest tests/services/ --noconftest -v

# Run specific service tests
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_gateway.py --noconftest -v
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_prep.py --noconftest -v
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_orchestrator.py --noconftest -v
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_classifier.py --noconftest -v
```

### Testing the FHIR Classifier

You can test classification accuracy locally without vLLM (BioLORD runs on CPU):

```bash
PYTHONPATH=src .venv/bin/python -c "
from fhir_service.classifier import HITypeClassifier

# Using base BioLORD (no fine-tuning needed)
classifier = HITypeClassifier(config={'model': 'FremyCompany/BioLORD-2023', 'confidence_threshold': 0.85})
classifier.load()

test_cases = [
    'Tab Paracetamol 500mg 1-0-1 for 5 days oral',
    'Hemoglobin 12.5 g/dL Reference Range 13-17',
    'Patient admitted on 15/01/2024 discharged 22/01/2024',
    'Chief complaint: chest pain for 3 days',
    'BCG vaccine dose 1 administered intramuscular',
]

for text in test_cases:
    result = classifier.classify(text)
    print(f'{text[:55]:57s} -> {result[\"hi_type\"]:25s} ({result[\"confidence\"]:.3f})')
"
```

### Fine-Tuning BioLORD on the Mega Corpus

If you have access to the mega corpus (external repository), you can fine-tune BioLORD for better classification accuracy:

```bash
PYTHONPATH=src .venv/bin/python scripts/finetune_biolord.py
```

This script:
1. Loads labelled training phrases from the mega corpus (200 per HI Type)
2. Creates synthetic training sentences by combining terms
3. Fine-tunes BioLORD-2023 using SetFit (contrastive learning, 20 iterations)
4. Evaluates on a 10% held-out set
5. Saves the model to `src/fhir_service/models/biolord-hitype/`
6. Runs quick verification tests on realistic OCR output

The fine-tuned model is automatically picked up by the `HITypeClassifier` if the model path in config points to the local directory.

---

## 11. Deploying to Kubernetes

### Step 1: Create Namespace

```bash
kubectl apply -f deploy/k8s/namespace.yaml
```

This creates the `ocr-pipeline` namespace where all services will be deployed.

### Step 2: Deploy Infrastructure (Redis + PostgreSQL)

```bash
# Create database credentials secret
kubectl apply -f deploy/k8s/db-secret.yaml

# Deploy Redis (AOF persistence, 1 Gi request / 2 Gi limit)
kubectl apply -f deploy/k8s/redis.yaml

# Deploy PostgreSQL (with PVC for persistent storage)
kubectl apply -f deploy/k8s/postgres.yaml

# Verify both are running
kubectl -n ocr-pipeline get pods
kubectl -n ocr-pipeline exec deploy/redis -- redis-cli ping   # Should return PONG
```

### Step 3: Set Up GPU Node Pool

Ensure your cluster has a GPU node pool with at least 3 A100 24 GB GPUs. Label the nodes:

```bash
# Label GPU nodes
kubectl label nodes <gpu-node-1> gpu-type=a100-24gb
kubectl label nodes <gpu-node-2> gpu-type=a100-24gb
kubectl label nodes <gpu-node-3> gpu-type=a100-24gb

# Ensure NVIDIA device plugin is installed
kubectl get daemonset -n kube-system | grep nvidia
```

The GPU services use `nodeSelector: gpu-type: a100-24gb` and `nvidia.com/gpu: "1"` resource requests.

### Step 4: Create HuggingFace Token Secret

Required for downloading Gemma 3 (gated model):

```bash
kubectl -n ocr-pipeline create secret generic hf-token \
  --from-literal=token=hf_your_token_here
```

### Step 5: Build and Push Docker Images

```bash
# From project root
REGISTRY=your-registry.example.com

# Build all service images
docker build -f deploy/docker/Dockerfile.gateway -t $REGISTRY/ocr-pipeline/gateway:latest .
docker build -f deploy/docker/Dockerfile.prep -t $REGISTRY/ocr-pipeline/prep:latest .
docker build -f deploy/docker/Dockerfile.validator -t $REGISTRY/ocr-pipeline/validator:latest .
docker build -f deploy/docker/Dockerfile.orchestrator -t $REGISTRY/ocr-pipeline/orchestrator:latest .
docker build -f deploy/docker/Dockerfile.surya-gpu -t $REGISTRY/ocr-pipeline/surya-gpu:latest .
docker build -f deploy/docker/Dockerfile.lightonocr-gpu -t $REGISTRY/ocr-pipeline/lightonocr-gpu:latest .
docker build -f deploy/docker/Dockerfile.post-extraction -t $REGISTRY/ocr-pipeline/post-extraction:latest .
docker build -f deploy/docker/Dockerfile.fhir-service -t $REGISTRY/ocr-pipeline/fhir-service:latest .

# Push all
for svc in gateway prep validator orchestrator surya-gpu lightonocr-gpu post-extraction fhir-service; do
  docker push $REGISTRY/ocr-pipeline/$svc:latest
done
```

### Step 6: Deploy Services (Order Matters)

Deploy in dependency order -- GPU services first (they take longest to start), then CPU services:

```bash
# 1. GPU services (need model download + loading, 60-150s startup)
kubectl apply -f deploy/k8s/vllm-server.yaml        # Gemma 3 27B (~5 min startup)
kubectl apply -f deploy/k8s/surya-gpu.yaml           # Surya models (~2 min startup)
kubectl apply -f deploy/k8s/lightonocr-gpu.yaml      # LightOnOCR (~2 min startup)

# 2. Wait for GPU services to pass startup probes
kubectl -n ocr-pipeline wait --for=condition=ready pod -l app=vllm-gemma --timeout=600s
kubectl -n ocr-pipeline wait --for=condition=ready pod -l app=surya-gpu --timeout=300s
kubectl -n ocr-pipeline wait --for=condition=ready pod -l app=lightonocr-gpu --timeout=300s

# 3. CPU services
kubectl apply -f deploy/k8s/fhir-service.yaml
kubectl apply -f deploy/k8s/orchestrator.yaml
kubectl apply -f deploy/k8s/validator.yaml
kubectl apply -f deploy/k8s/prep.yaml
kubectl apply -f deploy/k8s/gateway.yaml
kubectl apply -f deploy/k8s/post-extraction.yaml
```

### Step 7: Deploy KEDA Autoscaling

```bash
# Install KEDA (if not already installed)
helm install keda kedacore/keda --namespace keda --create-namespace

# Deploy ScaledObjects
kubectl apply -f deploy/k8s/keda-scalers.yaml
```

The KEDA configuration scales 5 services based on Redis stream lag:
- **Prep**: 2-10 replicas, scales when `jobs:incoming` lag > 5
- **Validator**: 2-10 replicas, scales when `jobs:prepped` lag > 5
- **Orchestrator**: 2-4 replicas, scales when `jobs:validated` lag > 5
- **Post-extraction**: 2-10 replicas, scales when `jobs:merge:complete` lag > 5
- **FHIR Service**: 2-8 replicas, scales when `jobs:merge:complete` lag > 5

Polling interval is 15 seconds, cooldown is 30-60 seconds.

### Step 8: Verify Health

```bash
# Check all pods are running
kubectl -n ocr-pipeline get pods

# Check each service health
kubectl -n ocr-pipeline port-forward svc/gateway 8000:8000 &
curl http://localhost:8000/health

kubectl -n ocr-pipeline port-forward svc/surya-gpu 8004:8004 &
curl http://localhost:8004/health

kubectl -n ocr-pipeline port-forward svc/fhir-service 8007:8007 &
curl http://localhost:8007/health
```

---

## 12. Adding a New HI Type

Suppose you need to add support for "Surgical Record" documents. Here are the exact steps:

### Step 1: Create the Template

Create `src/fhir_service/templates/surgical_record.json`:

```json
{
  "hiType": "Surgical Record",
  "hiTypeConfidence": 0.0,
  "extractedText": "",
  "smartData": {
    "procedure": [
      {"name": "", "date": "", "surgeon": ""}
    ],
    "anesthesia": {"type": "", "administered_by": ""},
    "preOperativeFindings": "",
    "postOperativeFindings": "",
    "complications": [],
    "diagnosis": [{"name": ""}]
  },
  "pii": {
    "document": [
      {
        "PageNum": 1,
        "Patient": {"Name": "", "Gender": "", "Age": {"Years": null}}
      }
    ]
  }
}
```

### Step 2: Register the Template

In `src/fhir_service/consumer.py`, add to the `_HI_TYPE_TO_FILE` mapping:

```python
_HI_TYPE_TO_FILE = {
    ...
    "Surgical Record": "surgical_record.json",
}
```

### Step 3: Add Training Phrases

In `scripts/finetune_biolord.py`, add to `_DOCUMENT_LEVEL_PHRASES`:

```python
_DOCUMENT_LEVEL_PHRASES = {
    ...
    "Surgical Record": [
        "Operative note surgical procedure performed under anesthesia",
        "Pre-operative diagnosis post-operative diagnosis procedure name",
        "Surgeon name anesthesiologist procedure date OR number",
        "Incision made dissection performed hemostasis achieved closure",
        "Patient taken to recovery room in stable condition",
    ],
}
```

### Step 4: Retrain the Classifier

```bash
PYTHONPATH=src .venv/bin/python scripts/finetune_biolord.py
```

This fine-tunes BioLORD-2023 with the new training phrases and saves the updated model to `src/fhir_service/models/biolord-hitype/`.

### Step 5: Update the Classifier

In `src/fhir_service/classifier.py`, add to `HI_TYPES` and `_REFERENCE_TEXTS`:

```python
HI_TYPES = [
    ...
    "Surgical Record",
]

_REFERENCE_TEXTS = {
    ...
    "Surgical Record": "surgical operation procedure operative note anesthesia incision suture pre-operative post-operative",
}
```

### Step 6: Update Validator Keywords (Optional)

If surgical records have distinct keywords not already in the medical keywords list, add them in `config/services.yaml`:

```yaml
validator:
  medical_keywords:
    - surgical
    - procedure
    - anesthesia
    - incision
    - suture
    # ... existing keywords
  doc_type_patterns:
    surgical_record: ["surgical", "procedure", "operative", "anesthesia", "incision"]
```

---

## 13. Adding a New OCR Engine

Suppose you want to add a new OCR engine called "CustomOCR" that runs on GPU. Here are the steps:

### Step 1: Create the Engine Module

Create `src/ocr_pipeline/customocr_gpu/` with the following files:

```
src/ocr_pipeline/customocr_gpu/
  __init__.py
  engine.py        # CustomOCREngine class with load(), recognize(), unload()
  consumer.py      # CustomOCRConsumer (reads from Redis, calls engine)
  app.py           # FastAPI app with health check
```

The engine must implement at minimum:

```python
class CustomOCREngine:
    def load(self, device: str = "auto") -> None: ...
    def is_loaded(self) -> bool: ...
    def recognize(self, image: np.ndarray) -> tuple[str, float]: ...
    def unload(self) -> None: ...
```

### Step 2: Add Routing Configuration

In `config/services.yaml`, add the new service and update the orchestrator's routing:

```yaml
services:
  customocr_gpu:
    port: 8008
    streams:
      consume: ["jobs:ocr:customocr"]
      publish: ["jobs:ocr:results"]
    consumer_group: "customocr-group"
    model: "your-org/custom-model"
    device: "auto"

  orchestrator:
    region_routing:
      surya_labels: ["Text", "Paragraph", "Title", "Header", "Footer", "Table"]
      lightonocr_labels: ["Handwriting"]
      customocr_labels: ["YourNewLabel"]    # <-- add this
      skip_labels: ["Figure", "Image"]
      default_route: "surya"
```

### Step 3: Update the Router

In `src/ocr_pipeline/orchestrator/router.py`, add support for the new route:

```python
class RegionRouter:
    def __init__(self, routing_config: dict):
        ...
        self._customocr_labels = set(routing_config.get("customocr_labels", []))

    def route(self, label: str) -> str:
        if label in self._customocr_labels:
            return "customocr"
        ...
```

### Step 4: Update the Orchestrator Consumer

In `src/ocr_pipeline/orchestrator/consumer.py`, add stream resolution and publishing for the new engine:

```python
customocr_stream = next((s for s in publish_streams if "ocr:customocr" in s), "jobs:ocr:customocr")

if route == "customocr":
    req = OCRRegionRequest(job_id=job_id, ...)
    await self._redis.publish(customocr_stream, req)
```

### Step 5: Create Dockerfile and K8s Manifest

Create `deploy/docker/Dockerfile.customocr-gpu` and `deploy/k8s/customocr-gpu.yaml` following the pattern of the existing GPU services.

### Step 6: Write Tests

Create `tests/services/test_customocr_gpu.py` with mocked engine and Redis interactions.

---

## 14. Troubleshooting

### "surya-ocr not installed"

```
ERROR: surya-ocr not installed
```

**Cause:** The `surya-ocr` package is not in the environment.
**Fix:**
```bash
pip install surya-ocr
# or
pip install -e ".[surya]"
```

### "pad_token_id" Error with Transformers

```
ValueError: ... pad_token_id ...
```

**Cause:** Version mismatch between `transformers` and `surya-ocr`. LightOnOCR requires `transformers>=5.0.0` while some Surya versions work with 4.x.
**Fix:** Check the version requirements in `pyproject.toml` and install the correct version:
```bash
pip install "transformers>=5.0.0"
```

### "ModuleNotFoundError: No module named 'ocr_pipeline'"

**Cause:** Python cannot find the source packages because `src/` is not on the Python path.
**Fix:** Always set `PYTHONPATH=src` before running:
```bash
PYTHONPATH=src python your_script.py
# or for tests:
PYTHONPATH=src .venv/bin/python -m pytest tests/services/ --noconftest -v
```

### Tests Failing with "fixture not found"

```
fixture 'some_fixture' not found
```

**Cause:** The root `conftest.py` has fixtures for the legacy monolith that are not compatible with the new microservice tests.
**Fix:** Use the `--noconftest` flag:
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/ --noconftest -v
```

### GPU Out of Memory (OOM)

```
RuntimeError: CUDA out of memory
# or
RuntimeError: MPS backend out of memory
```

**Cause:** Batch sizes are too large for the available GPU memory.
**Fix:** Reduce batch sizes in `config/services.yaml`:
```yaml
services:
  surya_gpu:
    batch:
      layout_max_pages: 8       # Reduce from 16
      ocr_max_regions: 32       # Reduce from 64
```

For MPS (Mac), the default batch sizes are already conservative. If still OOMing, set environment variables:
```bash
export SURYA_DET_BATCH_SIZE=16
export SURYA_REC_BATCH_SIZE=64
```

### Redis Connection Refused

```
ConnectionRefusedError: ... redis://localhost:6379
```

**Cause:** No Redis server running locally.
**Fix:** For development, you do not need Redis -- all tests use mocks. If you want a local Redis for integration testing:
```bash
docker run -d -p 6379:6379 redis:7-alpine
```

### FHIR Classifier Returns "UNKNOWN" for Everything

**Cause:** The BioLORD model is not loaded, or the fine-tuned model path does not exist.
**Fix:**
```bash
# Check that the base model downloads successfully
PYTHONPATH=src .venv/bin/python -c "
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('FremyCompany/BioLORD-2023')
print('Model loaded successfully')
"

# If using fine-tuned model, verify the path
ls src/fhir_service/models/biolord-hitype/
# Should contain: config.json, model.safetensors, model_head.pkl, label_mapping.json
```

### vLLM Server Not Starting (Kubernetes)

**Cause:** The Gemma 3 model is gated on HuggingFace and requires authentication.
**Fix:**
1. Accept the model license at https://huggingface.co/google/gemma-3-27b-it
2. Create a token at https://huggingface.co/settings/tokens
3. Create the K8s secret:
```bash
kubectl -n ocr-pipeline create secret generic hf-token --from-literal=token=hf_your_token
```

---

## 15. API Reference

### POST /api/v1/documents

Upload a document for OCR processing.

**Request:**
```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -F "file=@/path/to/prescription.pdf"
```

**Response (202 Accepted):**
```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "processing"
}
```

**Response (200 OK, duplicate document):**
```json
{
  "job_id": "existing-job-id-from-first-upload",
  "status": "duplicate"
}
```

### GET /api/v1/jobs/{job_id}

Poll the status of a processing job.

**Request:**
```bash
curl http://localhost:8000/api/v1/jobs/a1b2c3d4-e5f6-7890-abcd-ef1234567890
```

**Response (200 OK, still processing):**
```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "processing",
  "doc_type": null,
  "result_s3_key": null,
  "created_at": "2025-03-14T10:30:00+00:00",
  "completed_at": null
}
```

**Response (200 OK, completed):**
```json
{
  "job_id": "a1b2c3d4-e5f6-7890-abcd-ef1234567890",
  "status": "completed",
  "doc_type": "prescription",
  "result_s3_key": "jobs/a1b2c3d4/output/fhir_result.json",
  "created_at": "2025-03-14T10:30:00+00:00",
  "completed_at": "2025-03-14T10:30:12+00:00"
}
```

**Response (404 Not Found):**
```json
{
  "detail": "Job not found"
}
```

### GET /health

Available on every service. Returns service health status.

**Request:**
```bash
# Gateway
curl http://localhost:8000/health

# Surya GPU
curl http://localhost:8004/health

# FHIR Service
curl http://localhost:8007/health
```

**Response (200 OK, healthy):**
```json
{
  "service": "gateway",
  "status": "healthy"
}
```

**Response (503 Service Unavailable, unhealthy):**
```json
{
  "service": "surya_gpu",
  "status": "unhealthy"
}
```

GPU services return unhealthy until their models are fully loaded and ready for inference.

### End-to-End Example

Upload a prescription, poll until complete, retrieve the result:

```bash
# 1. Upload
JOB_ID=$(curl -s -X POST http://localhost:8000/api/v1/documents \
  -F "file=@prescription.pdf" | python3 -c "import sys,json; print(json.load(sys.stdin)['job_id'])")
echo "Job ID: $JOB_ID"

# 2. Poll until done (simple loop)
while true; do
  STATUS=$(curl -s http://localhost:8000/api/v1/jobs/$JOB_ID | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])")
  echo "Status: $STATUS"
  if [ "$STATUS" = "completed" ] || [ "$STATUS" = "failed" ]; then
    break
  fi
  sleep 2
done

# 3. Get the result
curl -s http://localhost:8000/api/v1/jobs/$JOB_ID | python3 -m json.tool
```

The FHIR result JSON (stored in S3) will contain structured fields like:

```json
{
  "hiType": "Prescription",
  "hiTypeConfidence": 0.94,
  "extractedText": "[PAGE 1]\nPrescription Date: 15/03/2025...",
  "smartData": {
    "medications": [
      {
        "name": "Paracetamol",
        "dose": {"custom": "500mg"},
        "frequency": {"custom": "1-0-1", "type": "TID"},
        "duration": {"custom": "5 days"}
      }
    ],
    "diagnosis": [{"name": "Acute Upper Respiratory Infection"}],
    "symptoms": [{"name": "Fever"}, {"name": "Sore throat"}]
  },
  "pii": {
    "document": [
      {
        "Patient": {"Name": "Rajesh Kumar", "Gender": "Male", "Age": {"Years": 45}},
        "Report": {"Doctor": "Dr. Sharma", "Facility": "City Hospital"}
      }
    ]
  }
}
```
