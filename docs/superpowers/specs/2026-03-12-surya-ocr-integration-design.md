# Surya OCR Integration Design

**Date**: 2026-03-12
**Status**: Approved
**Scope**: Replace Tesseract as primary OCR engine with Surya, remove TrOCR and Textract, keep PaddleOCR code inactive

---

## Context

The healthcare OCR service currently uses 4 engines: Tesseract (primary), PaddleOCR (complex layouts), TrOCR (handwriting), EasyOCR (supplementary). AWS Textract is used as a cloud fallback.

Surya OCR offers better accuracy (0.92 vs 0.85 for Tesseract), superior layout analysis (SegFormer + GNN reading order), strong handwriting support, and is trained from scratch with clean commercial provenance (Datalab, USA). It runs on MPS (Mac), CUDA (A100), and CPU.

## Decisions

- Surya replaces Tesseract as primary engine for all region types
- Surya replaces TrOCR for handwriting/signatures
- Textract removed entirely (code + deps)
- TrOCR removed entirely (code + deps)
- PaddleOCR code kept intact but removed from active routing
- EasyOCR kept as tertiary fallback
- Dev environment: M4 Pro 48GB (MPS), production: A100 80GB (CUDA)

## Engine Stack

| Role | Engine | Status |
|------|--------|--------|
| Primary | Surya | New |
| Fast fallback | Tesseract | Demoted |
| Tertiary | EasyOCR | Kept |
| Code kept, not routed | PaddleOCR | Inactive |
| Removed | TrOCR | Delete |
| Removed | Textract | Delete |

## New Files

### 1. `src/pyt/core/engines/surya_engine.py`

New Surya engine following the existing engine pattern.

**Result dataclass:**
```python
@dataclass
class SuryaOCRResult:
    text: str
    confidence: float
    processing_time: float
    line_bboxes: List[List[int]]
    layout_info: Optional[Dict]
    reading_order: Optional[List[int]]
    metadata: Dict[str, Any]
```

**Class interface:**
```python
class SuryaEngine:
    def __init__(self, config: Dict[str, Any] = None)
    def initialize(self) -> bool
    def recognize_text(self,
                      image: np.ndarray,
                      region_bbox: Optional[Tuple[int, int, int, int]] = None,
                      detect_layout: bool = True,
                      reading_order: bool = True) -> SuryaOCRResult
    def cleanup(self)
```

**Device auto-detection:**
- `torch.backends.mps.is_available()` -> MPS (M4 Pro)
- `torch.cuda.is_available()` -> CUDA (A100)
- Fallback to CPU

**Initialization:** Lazy load with background warm-up thread.

### 2. `src/pyt/core/engines/device_config.py`

Shared device detection and batch size configuration.

| Setting | MPS (M4 48GB) | CUDA (A100 80GB) | CPU |
|---------|---------------|-------------------|-----|
| device | mps | cuda | cpu |
| surya_det_batch | 32 | 512 | 8 |
| surya_rec_batch | 128 | 1024 | 16 |
| warm_up | background | background | skip |

**Environment variable overrides:**
- `SURYA_DEVICE` — override auto-detection
- `SURYA_DET_BATCH_SIZE` — detection batch size
- `SURYA_REC_BATCH_SIZE` — recognition batch size

## Modified Files

### 3. `src/pyt/core/engines/engine_router.py`

**Enum addition:**
```python
class OCREngineType(Enum):
    SURYA = "surya"      # New
    TESSERACT = "tesseract"
    PADDLEOCR = "paddleocr"  # Kept but not routed
    EASYOCR = "easyocr"
    # TROCR - removed
```

**Routing rules — Surya primary for all regions:**

| Region Type | Primary | Fallback 1 | Fallback 2 | Threshold |
|-------------|---------|------------|------------|-----------|
| PARAGRAPH | Surya | Tesseract | EasyOCR | 0.80 |
| HANDWRITING | Surya | Tesseract | — | 0.70 |
| SIGNATURE | Surya | EasyOCR | — | 0.60 |
| FORM_FIELD | Surya | Tesseract | EasyOCR | 0.85 |
| TABLE_CELL | Surya | Tesseract | — | 0.80 |
| TITLE | Surya | EasyOCR | Tesseract | 0.75 |
| HEADER | Surya | Tesseract | EasyOCR | 0.80 |
| FOOTER | Surya | Tesseract | EasyOCR | 0.80 |

**Surya capabilities:**
- Speed: 0.8x (GPU), 0.3x (CPU)
- Accuracy: 0.92
- Confidence reliability: 0.88
- Memory: 3.0x
- GPU capable: True

**PaddleOCR:** Removed from routing rules, not initialized, code stays.

**TrOCR:** All references removed.

### 4. `src/pyt/core/orchestrator/main_orchestrator.py`

**Updated cascade tiers:**

| Tier | Engine | Triggered When |
|------|--------|----------------|
| Tier 1 | Surya | Always |
| Tier 2 | Tesseract | Surya confidence < 0.95 |
| Tier 3 | EasyOCR | Tier 2 confidence < 0.90 |

Consensus voting between Surya + Tesseract when both run. PaddleOCR excluded from voting.

### 5. `src/pyt/module/engine_adapter.py`

- Add `adapt_surya_config()` method
- Add Surya branch in `call_engine_with_adapted_config()` and `_convert_result_to_dict()`
- Remove TrOCR adapter method (`adapt_trocr_config`, TrOCR branches)
- Remove Textract adapter method

### 5b. `src/pyt/core/engines/engine_manager.py`

- Add `SURYA = "surya"` to the `OCREngineType` enum (this is a separate enum from the one in engine_router.py)
- Remove `TROCR` from enum if present
- Both routing systems must be consistent

### 5c. `src/pyt/core/engines/region_based_ocr.py`

- Currently hard-imports only `TesseractEngine`
- Add Surya as primary engine for region-based processing
- Tesseract becomes fallback in this path too

### 5d. `src/pyt/core/orchestrator/engine_selector.py`

- Remove `_customize_trocr_config` method
- Add Surya engine selection logic
- Remove TrOCR enum references

### 6. `api/unified_api.py`

**OCR flow change:**
```
Before: Tesseract -> PaddleOCR -> Textract
After:  Surya -> Tesseract -> EasyOCR
```

- Remove `_textract_client`, `TEXTRACT_AVAILABLE`, Textract-specific logic
- Keep boto3 imports (still needed for AWS Bedrock / Mistral 7B)
- Add `SURYA_AVAILABLE` flag
- Surya as first choice, Tesseract as fallback
- Health endpoint reports Surya status
- No changes to API contract (same endpoints, same request/response)

### 7. `requirements.ocr.txt`

**Add:**
- `surya-ocr` (pin specific version after install)
- `torch` (required by Surya, pin with platform variants: CPU/CUDA/MPS)
- `easyocr` (currently optional, now required as tertiary fallback)

**Keep (required for Bedrock, NOT removed):**
- `boto3>=1.28.0` — used by AWS Bedrock (Mistral 7B), not just Textract
- `botocore>=1.31.0` — same reason

**Keep (unused but code present):**
- `paddlepaddle>=2.5.0`
- `paddleocr>=2.7.0`

## Deleted Files

- `src/pyt/core/engines/trocr_engine.py`

## Deleted References

Grep-based cleanup sweep across entire codebase for TrOCR and Textract references:

**TrOCR removal (~18 files):**
- `src/pyt/core/engines/engine_router.py` — enum, routing rules, capabilities, `_process_with_engine` branch
- `src/pyt/core/engines/engine_manager.py` — enum value
- `src/pyt/core/orchestrator/engine_selector.py` — `_customize_trocr_config`, enum refs
- `src/pyt/module/engine_adapter.py` — `adapt_trocr_config`, TrOCR branches
- `src/pyt/module/confidence_selector.py` — TrOCR references
- `src/pyt/module/consensus_builder.py` — TrOCR references
- `src/pyt/module/fallback_manager.py` — TrOCR references
- `src/pyt/core/orchestrator/orchestrator_config.py` — TrOCR config
- `src/pyt/core/orchestrator/parallel_processor.py` — TrOCR references
- `src/pyt/core/orchestrator/test_orchestrator.py` — TrOCR test cases
- `src/pyt/core/orchestrator/document_profiler.py` — TrOCR references
- `src/pyt/shared/medical_utils.py` — TrOCR references
- `enabler/streamlit/streamlit_app.py` — UI text mentioning TrOCR

**Textract removal (keep boto3 for Bedrock):**
- `api/unified_api.py` — `_textract_client`, `TEXTRACT_AVAILABLE`, Textract fallback logic
- `api/services/ocr_service.py` — `get_textract_client()`, `perform_ocr_textract()`, response models
- `app.py` — `get_textract_client()`, `perform_ocr_textract()`, UI elements
- `enabler/streamlit/streamlit_app.py` — UI text mentioning Textract
- `enabler/tools/dependency_cluster_analyzer.py` — Textract references
- `Dockerfile` — Textract comments
- `CLAUDE.md`, `config/README.md` — documentation references

**Update UI strings** in `app.py` and Streamlit to reference Surya instead of Textract/TrOCR.

## Threshold Clarification

Two separate threshold systems exist and serve different purposes:

1. **Router per-region thresholds** (in `engine_router.py`): Used by the router to decide which engine to SELECT for a region type. These are minimum expected confidence levels.

2. **Orchestrator cascade thresholds** (in `main_orchestrator.py`): Used to decide whether to ESCALATE to the next tier. These are:
   - Primary → Secondary: confidence < 0.95
   - Secondary → Tertiary: confidence < 0.90
   - Tertiary minimum: confidence < 0.50

Both systems are updated independently. Router thresholds control engine selection; orchestrator thresholds control tier escalation.

## Testing Strategy

1. Surya engine unit test — verify `recognize_text` returns valid results
2. Device detection test — verify MPS/CUDA/CPU auto-detection
3. Router test — verify Surya is selected as primary for all region types
4. Cascade test — verify fallback to Tesseract then EasyOCR works
5. API integration test — verify `/api/smart-ai/ocr/read` works end-to-end
6. Health endpoint test — verify Surya status reported

## Performance Expectations

| Metric | M4 Pro (MPS) | A100 (CUDA) | CPU |
|--------|-------------|-------------|-----|
| Pages/min | ~60-100 | ~850-1200 | ~5-10 |
| Detection batch | 32 | 512 | 8 |
| Recognition batch | 128 | 1024 | 16 |
| Model load time | ~10-15s | ~5-8s | ~20-30s |
| VRAM/memory usage | ~8-12GB | ~50GB | ~4-6GB RAM |
