# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Healthcare OCR Microservices Pipeline -- a production-ready system for medical document OCR with ABDM-compliant FHIR R4 conversion. 8 microservices communicate via Redis Streams, deployed on Kubernetes with KEDA auto-scaling.

**Stack**: Python + FastAPI, Surya OCR (GPU), LightOnOCR (handwriting VLM), vLLM + Gemma 3 27B (extraction), DSPy (structured output), BioLORD-2023 fine-tuned classifier, Redis Streams, S3, PostgreSQL

**Infrastructure**: 3x A100 24GB GPUs (Surya OCR, LightOnOCR, vLLM/Gemma 3), Kubernetes + KEDA

## Architecture

```
POST /api/v1/documents
    |
[1] Gateway (8000) --> jobs:incoming
    |
[2] Prep (8001) --> jobs:prepped
    |  PDF splitting, image cleaning, quality analysis, adaptive DPI
    |
[3] Validator (8002) --> jobs:validated
    |  Medical keyword scoring, document type detection
    |
[4] Orchestrator (8003) --> jobs:ocr:surya / jobs:ocr:lightonocr
    |  Surya layout detection, region routing by label, merge results
    |
[5] Surya GPU (8004) --> jobs:ocr:results         [A100 GPU]
[6] LightOnOCR GPU (8005) --> jobs:ocr:results     [A100 GPU]
    |
    +--> Orchestrator merges --> jobs:merge:complete
         |
    [7] Post-Extraction (8006) --> jobs:done
    [8] FHIR Service (8007) --> jobs:done
         |  BioLORD classifier --> DSPy + vLLM/Gemma 3 extraction
         |  --> ABDM FHIR R4 Bundle (8 HI Types)
```

All inter-service communication is via Redis Streams. S3 stores documents and results. PostgreSQL tracks job state and dedup.

### Service Ports

| Service | Port | Description |
|---------|------|-------------|
| Gateway | 8000 | Upload API, job status polling |
| Prep | 8001 | PDF/image preprocessing |
| Validator | 8002 | Medical document classification |
| Orchestrator | 8003 | Layout detection, region routing, merge |
| Surya GPU | 8004 | Batch OCR (printed text) |
| LightOnOCR GPU | 8005 | Handwriting OCR (VLM) |
| Post-Extraction | 8006 | Legacy post-extraction |
| FHIR Service | 8007 | HI Type classification + FHIR conversion |
| vLLM Server | 8000 | Gemma 3 27B inference (internal) |

### Region Routing (Orchestrator)

Surya performs layout detection, then regions are routed by label (from `config/services.yaml`):
- **Surya**: Text, Paragraph, Title, Header, Footer, Table
- **LightOnOCR**: Handwriting
- **Skip**: Figure, Image

## Directory Structure

```
src/
  ocr_pipeline/                    # OCR microservices (7 services)
    shared/                        # Shared: Redis, S3, models, config, health
      config.py                    # Loads config/services.yaml with env overrides
      redis_streams.py             # Redis Streams client
      s3_client.py                 # S3 client
      models.py                    # Pydantic models (JobMessage, MergedDocument, etc.)
      health.py                    # Health check router factory
    gateway/                       # Service 1: Upload API + dedup
      app.py                       # FastAPI app (POST /api/v1/documents, GET /api/v1/jobs/{id})
      consumer.py                  # Redis consumer
      db.py                        # PostgreSQL job tracking + document hash dedup
    prep/                          # Service 2: PDF/image preprocessing
      consumer.py, app.py
      pdf_handler.py               # PDF page splitting
      image_cleaner.py             # Quality-based image preprocessing
    validator/                     # Service 3: Document classification
      consumer.py, app.py, base.py
      medical.py                   # Medical keyword scoring
    orchestrator/                  # Service 4: Region routing + merge
      consumer.py, app.py
      router.py                    # RegionRouter (label -> engine routing)
      merger.py                    # Multi-region result merger
      job_state.py                 # Job state tracking
    surya_gpu/                     # Service 5: Batch OCR (A100 GPU)
      consumer.py, app.py
      engine.py                    # SuryaBatchEngine
      batcher.py                   # Batch collection with timeout
    lightonocr_gpu/                # Service 6: Handwriting VLM (A100 GPU)
      consumer.py, app.py
      engine.py                    # LightOnOCR engine wrapper
    post_extraction/               # Service 7: Legacy post-extraction
      consumer.py, app.py
      base_extractor.py, medical_extractor.py, normalizer.py

  fhir_service/                    # Service 8: FHIR conversion
    classifier.py                  # BioLORD-2023 fine-tuned SetFit classifier (7 HI Types)
    normalizer.py                  # 3-format text normalizer (page-aware)
    consumer.py                    # Redis consumer (classify -> extract -> template fill)
    app.py                         # FastAPI app
    dspy_modules/                  # DSPy structured extraction
      signatures.py                # ClassifyHIType, ExtractToTemplate signatures
      assertions.py                # DSPy assertion constraints
      classify_module.py           # Classification module
      extract_module.py            # Extraction module
    templates/                     # 8 ABDM HI Type JSON templates
    models/biolord-hitype/         # Fine-tuned BioLORD model (SafeTensors + SetFit)

config/
  services.yaml                    # Central config -- ALL tunable values live here
  engine_config.yaml               # OCR engine config

deploy/
  docker/                          # Dockerfiles per service
  k8s/                             # K8s manifests + KEDA scalers

tests/services/                    # Microservice unit tests
scripts/                           # Fine-tuning, processing scripts
docs/                              # Specs, plans, design docs
```

## Common Commands

```bash
# Run all microservice tests
PYTHONPATH=src .venv/bin/python -m pytest tests/services/ --noconftest -v

# Run a single test file
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_gateway.py --noconftest -v

# Test Surya OCR engine directly
PYTHONPATH=src .venv/bin/python -c "from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine; ..."

# Fine-tune BioLORD classifier
PYTHONPATH=src .venv/bin/python scripts/finetune_biolord.py

# Docker Compose
docker-compose -f deploy/docker/docker-compose.yml up -d
```

## API Endpoints

### Gateway (`/api/v1`)
- `POST /api/v1/documents` -- Upload document (multipart), returns `{job_id, status}` (202)
- `GET /api/v1/jobs/{job_id}` -- Poll job status

### All Services
- `GET /health` -- Health check (via shared `create_health_router`)

## Key Technical Details

**FHIR Pipeline (Service 8)**:
1. BioLORD-2023 fine-tuned SetFit model classifies into 7 ABDM HI Types
2. If confidence < 0.85 or margin < 0.05 --> LLM fallback via DSPy
3. DSPy `ExtractToTemplate` signature fills JSON template via vLLM/Gemma 3 27B
4. HI Types: Prescription, Diagnostic Report, Discharge Summary, OP Consultation, Immunization Record, Wellness Record, Health Document Record

**Surya GPU (Service 5)**:
- Layout detection + batch OCR on A100 GPU
- Batch collection: max 16 pages (layout), 64 regions (OCR), 500ms timeout
- Device auto-detection: CUDA > MPS > CPU

**LightOnOCR GPU (Service 6)**:
- `lightonai/LightOnOCR-2-1B` VLM for handwriting recognition
- Confidence heuristic: min 5 words, 30-85% range

**vLLM Server**:
- Gemma 3 27B IT with AWQ quantization
- 8192 max model length, 0.9 GPU memory utilization

**KEDA Auto-scaling**:
- Scales on Redis stream lag (pending messages per consumer group)
- CPU services: min 2, max 10 replicas
- Orchestrator: min 2, max 4 replicas
- FHIR: min 2, max 8 replicas

## Configuration

All tunable values live in `config/services.yaml`. No hardcoding in code.

The `shared/config.py` loader merges: defaults -> service-specific -> env overrides.

**Environment variable overrides** (take precedence over YAML):
- `REDIS_URL` -- Redis connection string
- `S3_BUCKET` -- S3 bucket name
- `S3_ENDPOINT` -- S3 endpoint (for MinIO/localstack)
- `DATABASE_URL` -- PostgreSQL connection string
- `TORCH_DEVICE` -- PyTorch device override
- `SURYA_DEVICE` -- Surya OCR device (cuda/mps/cpu)
- `SERVICES_CONFIG_PATH` -- Override path to services.yaml
- `PYTHONPATH=src` -- Required for all imports

## Development Rules

- **NO hardcoding** -- all config values must come from `config/services.yaml`
- **NO git operations** without explicit user permission
- **Use `.venv/bin/python`** -- system Python lacks dependencies
- **`PYTHONPATH=src`** is required for all commands
- **`--noconftest`** flag needed for pytest (avoids root conftest issues)
- **Adding HI Types**: Add template in `src/fhir_service/templates/`, update `_HI_TYPE_TO_FILE` in `consumer.py`, retrain BioLORD classifier
- **Adding OCR engines**: Add service under `src/ocr_pipeline/`, add routing labels in `config/services.yaml` orchestrator section
- **Modifying region routing**: Update `config/services.yaml` under `services.orchestrator.region_routing`

## Known Issues: Transformers Version Conflict

**Surya OCR 0.17.1** requires `transformers>=4.56,<5.0`. **LightOnOCR** requires `transformers>=5.0`. They cannot coexist in the same Python environment.

**Production (K8s):** Not a problem — Surya and LightOnOCR run in separate Docker containers with separate dependencies. Each Dockerfile pins the correct transformers version.

**Local development (Mac .venv):** You can only test one engine at a time:
- To test Surya: `pip install "transformers>=4.56,<5.0"` (currently installed: 4.57.6)
- To test LightOnOCR: `pip install "transformers>=5.0"`
- Do NOT attempt to run both engines in the same session

**Resolution:** Wait for Surya to release transformers 5.x support, or use separate virtual environments per engine for local testing.
