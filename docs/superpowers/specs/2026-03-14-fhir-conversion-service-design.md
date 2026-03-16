# FHIR Conversion Service — Architecture Design Spec

**Date**: 2026-03-14
**Status**: Draft
**Scope**: ABDM HI Type classification and structured extraction from OCR output, replacing Post-Extraction service.

---

## 1. Overview

A microservice that converts OCR output (plain text from Surya, HTML from LightOnOCR, digital text from PyMuPDF) into ABDM-compliant Health Information (HI) Type JSON. Uses a two-step approach: sentence-transformer classification (BioLORD-2023) with LLM fallback, then template-guided structured extraction via DSPy + Gemma 3 27B on vLLM.

**Design principles:**
- Separate from OCR pipeline — OCR produces text, FHIR service produces structured JSON
- Classification is fast (CPU, ~15ms) — LLM only for hard cases (~20%)
- Extraction is LLM-powered via DSPy — programmatic, optimizable, model-portable
- vLLM for production scale — continuous batching handles thousands of concurrent requests
- Industry-pluggable — HI Type templates are swappable files

**Lives at:** `src/fhir_service/` in the `ocr-aws-textract` repo, alongside `src/ocr_pipeline/`

---

## 2. Services

Two new services added to the existing pipeline:

| # | Service | Runs On | Scales | Purpose |
|---|---------|---------|--------|---------|
| 7 | **FHIR Service** | CPU | Horizontally (2-8 replicas via KEDA) | Normalize, classify HI Type, call vLLM via DSPy, validate JSON |
| 8 | **vLLM Server** | A100 24GB GPU | Fixed (1 pod, continuous batching) | Serve Gemma 3 27B Q4 for classification fallback + extraction |

**Replaces:** Post-Extraction service (service #7 in the original OCR pipeline spec).

**Total system:** 8 services, 3 GPUs (Surya A100 + LightOnOCR A100 + vLLM A100).

---

## 3. Three Input Paths

| Path | Source | Format | OCR Involved? | Quality |
|------|--------|--------|---------------|---------|
| Printed text regions | Surya OCR | Plain text + bboxes | Yes | Good — high confidence |
| Handwriting regions | LightOnOCR | HTML | Yes | Variable — VLM output |
| Digital text pages | PyMuPDF `page.get_text()` | Plain text | No — direct extraction | Best — perfect text |

All three paths are normalized into unified text before classification and extraction.

---

## 4. Two-Step Processing

### Step 1: HI Type Classification

**Primary: BioLORD-2023 (fine-tuned on mega corpus)**
- Sentence-transformer embedding model, 420MB, runs on CPU
- Fine-tuned on 3,200+ lines of Indian medical vocabulary (mega corpus)
- Pre-computes 7 reference embeddings at startup (one per HI Type)
- At inference: embed document text → cosine similarity → top match + confidence
- ~15ms per classification
- Handles 80% of documents with high confidence

**Fallback: Gemma 3 27B (via vLLM)**
- When BioLORD confidence < configurable threshold
- ~20% of documents (ambiguous cases: OP Consultation vs Health Document Record)
- Gemma 3 classifies via DSPy module with few-shot examples
- ~2-3s additional latency

### Step 2: Template-Guided Extraction (Gemma 3 27B via DSPy)

- Load correct HI Type JSON template based on Step 1 classification
- DSPy `ExtractToTemplate` signature: `ocr_text + hi_type + template_schema → filled_json`
- DSPy assertions validate output: valid JSON, matches schema, required fields present
- Retry up to 3 times if assertions fail
- ~8-12s per document on A100 via vLLM

---

## 5. 8 ABDM HI Types

| HI Type | Key `smartData` Fields | Distinguishing Signals |
|---------|----------------------|----------------------|
| **Diagnostic Report** | `data[]` (test results with value, unit, range, method), `labVitals[]` | Test names, reference ranges, specimen, method |
| **Discharge Summary** | `diagnosis[]`, `symptoms[]`, `medications[]`, `medicalHistory`, `advice[]`, `followup`, `labVitals[]` | Admission/discharge dates, procedures, hospital stay |
| **Health Document Record** | `symptoms[]`, `diagnosis[]`, `medications[]`, `medicalHistory`, `advice[]`, `followup`, `labVitals[]` | Generic clinical record — catch-all |
| **Immunization Record** | `data[]` (panel="Immunization", scale_type="Nom") | Vaccine names, doses, dates |
| **OP Consultation** | `symptoms[]`, `diagnosis[]`, `medications[]`, `medicalHistory`, `advice[]`, `followup`, `labVitals[]` | Chief complaint, examination, clinical encounter |
| **Prescription** | `medications[]`, `diagnosis[]`, `symptoms[]`, `advice[]`, `followup`, `labVitals[]` | Rx, drug names, dosage, frequency, route |
| **Wellness Record** | `labVitals[]`, `data[]` (panel="Wellness") | Screening, routine tests, preventive |
| **UNKNOWN** | `null` | No match — insufficient medical signal |

**Common `pii` block across all types:**
```json
{
  "document": [{
    "PageNum": 1,
    "Patient": {"Name": "", "Gender": "", "Age": {"Years": null}},
    "Report": {"Doctor": "", "Facility": "", "GeneratedDate": ""}
  }]
}
```

---

## 6. DSPy Integration

### Signatures

```
ClassifyHIType:
  Input:  ocr_text (str)
  Output: hi_type (str), confidence (float)

ExtractToTemplate:
  Input:  ocr_text (str), hi_type (str), template_schema (str)
  Output: filled_json (str)
```

### Assertions (validation on every output)

| Assertion | What it checks |
|-----------|---------------|
| `valid_json` | Output parses as valid JSON |
| `matches_schema` | All required template fields present |
| `valid_dates` | Date fields match expected formats |
| `valid_hi_type` | Classification is one of 7 known types |
| `non_empty_pii` | Patient name or ID populated |
| `medications_have_name` | Each medication entry has a name |
| `lab_values_have_units` | Each labVital has name + value + unit |

Failed assertions trigger automatic retry with corrective prompt (up to 3 retries).

### Optimizer

Uses `BootstrapFewShot` or `MIPROv2` with mega corpus examples:
- Sample OCR texts + correct HI Type + expected JSON output
- Auto-tunes prompts to maximize assertion pass rate
- Saves optimized program to disk — loaded at startup

### Connection to vLLM

```python
lm = dspy.LM("openai/gemma-3-27b", api_base="http://vllm-gemma:8000/v1")
dspy.configure(lm=lm)
```

---

## 7. Multi-Page Document Handling

**Page Assembly (before classification):**
1. Pages arrive with page_num from Orchestrator — use that order
2. Detect and strip repeated headers/footers across pages
3. Detect multi-report scenarios (different patient names → split into separate jobs)
4. Reassemble with page markers: `[PAGE 1]\n{text}\n[PAGE 2]\n...`

**Gemma 3 handles multi-page natively:**
- 128K context window — a 10-page report (~4000 tokens) fits easily
- Full document sent in one prompt — no per-page extraction
- Prompt instructs: "Pages may have repeated headers — ignore duplicates. Test results may span page boundaries — merge them."

**Template `pii.document` supports multi-page:**
Each page can have its own PII entry with page-specific dates and metadata.

---

## 8. FHIR Service Components

```
src/fhir_service/
  __init__.py
  app.py                    # FastAPI health + readiness
  consumer.py               # Consumes jobs:merge:complete, publishes jobs:done
  normalizer.py             # Unify 3 input formats → clean text with page markers
  classifier.py             # BioLORD-2023 embedding classifier
  dspy_modules/
    __init__.py
    signatures.py           # ClassifyHIType, ExtractToTemplate
    classify_module.py      # DSPy module for Gemma fallback classification
    extract_module.py       # DSPy module for template extraction
    assertions.py           # JSON validation rules
    optimizer.py            # Prompt optimization using mega corpus
  templates/                # 8 HI Type JSON templates
    diagnostic_report.json
    discharge_summary.json
    health_document_record.json
    immunization_record.json
    op_consultation.json
    prescription.json
    wellness_record.json
    unknown.json
```

---

## 9. vLLM Server

**Dedicated A100 24GB pod serving Gemma 3 27B.**

| Component | Detail |
|-----------|--------|
| Model | `google/gemma-3-27b-it` (instruction-tuned) |
| Quantization | AWQ or GPTQ Q4 (~16GB VRAM) |
| Server | vLLM with OpenAI-compatible API |
| Port | 8000 |
| Batching | Continuous batching (PagedAttention) |
| Concurrency | Handles 10-20 concurrent requests on single A100 |
| Context window | 128K tokens |

**K8s deployment:**
```yaml
image: vllm/vllm-openai:latest
args: ["--model", "google/gemma-3-27b-it", "--quantization", "awq", "--max-model-len", "8192"]
resources:
  limits:
    nvidia.com/gpu: "1"
    memory: "28Gi"
```

**FHIR Service replicas send HTTP requests to vLLM:**
```
FHIR Service (replica 1) ──┐
FHIR Service (replica 2) ──┼──► vLLM K8s Service ──► vLLM Pod (A100)
FHIR Service (replica N) ──┘
```

---

## 10. Deployment

### New K8s Resources

| Component | Node Pool | Resources | Scaling |
|-----------|-----------|-----------|---------|
| FHIR Service | cpu-pool | 2Gi RAM, 1 CPU | KEDA on `jobs:merge:complete` queue depth, 2-8 replicas |
| vLLM Server | gpu-vllm | A100 24GB, full GPU | Fixed (1 pod) |

### Updated Redis Streams

| Change | Before | After |
|--------|--------|-------|
| `jobs:merge:complete` consumer | Post-Extraction | **FHIR Service** |
| `jobs:done` producer | Post-Extraction | **FHIR Service** |

Post-Extraction service is removed from the pipeline.

### Total System (8 services, 3 GPUs)

| # | Service | Type |
|---|---------|------|
| 1 | Gateway API | CPU |
| 2 | Prep Service | CPU |
| 3 | Document Validator | CPU |
| 4 | Orchestrator | CPU |
| 5 | Surya GPU | A100 #1 |
| 6 | LightOnOCR GPU | A100 #2 |
| 7 | **FHIR Service** | CPU |
| 8 | **vLLM Server (Gemma 3 27B)** | A100 #3 |

---

## 11. Performance

**6-page scanned medical report (within 30s budget):**

| Step | Time | Where |
|------|------|-------|
| Normalize 3 formats → text | ~50ms | FHIR Service (CPU) |
| BioLORD classify HI Type | ~15ms | FHIR Service (CPU) |
| Fallback Gemma classify (20% of docs) | ~2-3s | vLLM (GPU) |
| Load template + build DSPy prompt | ~10ms | FHIR Service (CPU) |
| Gemma 3 extraction | ~8-12s | vLLM (GPU) |
| Validate JSON + retry if needed | ~0-3s | FHIR Service + vLLM |
| Upload S3 + publish jobs:done | ~200ms | FHIR Service (CPU) |
| **Total** | **~10-15s** | **Within 30s budget** |

**At India scale:**
- vLLM continuous batching: ~10-20 concurrent extractions per A100
- FHIR Service: scales to 8 replicas via KEDA
- If one A100 insufficient: add second vLLM pod with load balancer

---

## 12. Technology Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.12 |
| LLM Framework | DSPy |
| Inference Server | vLLM |
| LLM Model | Gemma 3 27B (Google, Apache 2.0) |
| Embedding Model | BioLORD-2023 (fine-tuned on mega corpus) |
| Training Corpus | Mega Corpus — 3,200+ lines Indian medical vocabulary |
| Message Bus | Redis Streams |
| Object Storage | S3 |
| Container | Docker |
| Orchestration | Kubernetes + KEDA |

---

## 13. Configuration

All values in `config/services.yaml`:

```yaml
services:
  fhir_service:
    port: 8007
    streams:
      consume: ["jobs:merge:complete"]
      publish: ["jobs:done"]
    consumer_group: "fhir-group"
    classification:
      model: "BioLORD-2023"
      confidence_threshold: 0.85
      fallback_to_llm: true
    extraction:
      vllm_url: "http://vllm-gemma:8000/v1"
      model: "google/gemma-3-27b-it"
      max_retries: 3
      max_tokens: 4096
    templates_dir: "src/fhir_service/templates"

  vllm_server:
    port: 8000
    model: "google/gemma-3-27b-it"
    quantization: "awq"
    max_model_len: 8192
    gpu_memory_utilization: 0.9
```
