# OCR Routing Redesign & Critical Fixes — Design Spec

## Goal

Redesign the OCR processing pipeline into a deterministic, YAML-configurable routing flow: PyMuPDF (digital PDF) → Surya OCR (scanned) → VLM (handwriting regions) with region-level granularity, and fix 2 critical production issues first.

## Architecture

Pipeline Router pattern with a single `DocumentRouter` orchestrating a linear flow. Each engine is pluggable behind the existing `OCREngine(ABC)` interface in `engine_manager.py`, controlled by YAML config. Handwriting regions are cropped and sent individually to VLM providers, then stitched back into reading order. PaddleOCR has a disabled stub slot between Surya and VLM for future activation.

## Tech Stack

Python 3.11+, PyMuPDF (fitz), Surya OCR, OpenAI/Anthropic/Google SDKs (VLM), PaddleOCR v5 (stub), PyYAML, Pillow, NumPy

---

## Two Workstreams (Sequential)

**Workstream B (Critical Fixes)** executes first — 2 independent fixes.
**Workstream A (Routing Redesign)** executes second — depends on clean Surya engine.

Conflicting files between workstreams: `surya_engine.py`, `config.py`, `main_orchestrator.py`, `docker-compose.yml`.

---

## Workstream B: Critical Fixes

### B1. Docker Credentials Cleanup

**File:** `deploy/docker/docker-compose.yml`

Remove all hardcoded credentials. Specific lines to replace:
- Postgres `POSTGRES_USER` / `POSTGRES_PASSWORD` (container env + connection URLs)
- Grafana `GF_SECURITY_ADMIN_PASSWORD=admin`
- Add Redis password if not already set (`REDIS_PASSWORD`)
- All replaced with `${ENV_VAR}` references
- Add `.env.example` with placeholder values for all variables
- Ensure `.env` is in `.gitignore`

### B2. Surya Engine Memory Cleanup

**File:** `src/ocr_service/core/engines/surya_engine.py`

Add device-aware cache clearing:
- `torch.cuda.empty_cache()` for CUDA
- `torch.mps.empty_cache()` for MPS
- Call in `cleanup()` method
- Call after processing batches larger than a configurable threshold

**Note:** FHIR converter already has all 4 artifact types (lab, prescription, discharge, radiology) — no work needed. Tesseract `original_exception` bug does not exist in current code — no work needed.

---

## Workstream A: OCR Routing & Workflow Redesign

### A1. Pipeline Flow

```
Input (PDF / Image)
    │
    ▼
┌─────────────────────────────────┐
│  Stage 1: PyMuPDF Classification │  (per-page)
│  - Extract text via PyMuPDF      │
│  - Calculate image coverage      │
│  - text_len > 50 AND             │
│    image_coverage < 30%          │
│    → DIGITAL (text done)         │
│    → else: SCANNED (needs OCR)   │
│                                  │
│  Page image extraction:          │
│  - PyMuPDF page.get_pixmap()     │
│    at 300 DPI for scanned pages  │
│  - Returns numpy array for OCR   │
└─────────┬───────────┬───────────┘
          │           │
     digital      scanned
     pages        pages
          │           │
          │           ▼
          │  ┌────────────────────────┐
          │  │  Stage 2: Surya OCR     │
          │  │  - Recognition          │
          │  │  - Layout detection     │
          │  │  - Handwriting detect   │
          │  │    (confidence heuristic│
          │  │     + layout signals)   │
          │  └────────┬───────────────┘
          │           │
          │     ┌─────┴──────┐
          │     │            │
          │  printed    handwriting
          │  regions    regions (≥10%)
          │     │       AND surya
          │     │       confidence
          │     │       < threshold
          │     │            │
          │     │     ┌──────┴──────────┐
          │     │     │ [PaddleOCR slot] │ (disabled stub)
          │     │     └──────┬──────────┘
          │     │            │
          │     │            ▼
          │     │  ┌─────────────────────┐
          │     │  │ Stage 3: VLM        │
          │     │  │ - Crop bbox regions  │
          │     │  │ - Best-for-task      │
          │     │  │   provider routing   │
          │     │  │ - Send cropped image │
          │     │  └─────────┬───────────┘
          │     │            │
          │     ▼            ▼
          │  ┌──────────────────────────┐
          │  │  Stage 4: Region Stitcher │
          │  │  - Merge printed + VLM    │
          │  │  - Sort by reading order  │
          │  │  - Per-region metadata    │
          └──►│                          │
              └──────────┬───────────────┘
                         │
                         ▼
                  Unified Page Result
                  (text + confidence + regions)
```

### A2. Engine Interface & Migration

The existing base class is `OCREngine(ABC)` in `core/engines/engine_manager.py`:

```python
class OCREngine(ABC):
    def __init__(self, engine_type: OCREngineType, config: Dict[str, Any] = None):
        self.engine_type = engine_type
        self.config = config or {}
        self.is_initialized = False

    def initialize(self) -> bool: ...
    def process_image(self, image: Union[str, Path, Image.Image]) -> OCRResult: ...
    def cleanup(self): ...
    def is_available(self) -> bool:  # concrete, returns self.is_initialized
```

**New `OCREngineType` enum members** (added to `core/engines/__init__.py`):
- `PYMUPDF = "pymupdf"`
- `VLM = "vlm"`
- `PADDLE = "paddle"`

**`process_image` signature broadening:**
- Current signature accepts `Union[str, Path, Image.Image]`
- Broaden to `Union[str, Path, Image.Image, np.ndarray]` since the pipeline passes `np.ndarray` from PyMuPDF pixmap rendering
- Each engine converts internally as needed (e.g., VLM base64-encodes, Surya expects PIL)

**Migration plan:**
- New engines (PyMuPDF, VLM, PaddleOCR stub) extend `OCREngine(ABC)`, pass their `OCREngineType` to `super().__init__()`, and implement `process_image()`
- `SuryaEngine` currently does NOT extend `OCREngine` — it is standalone with `recognize_text()`. Refactor it to extend `OCREngine(engine_type=OCREngineType.SURYA)` and rename `recognize_text()` to `process_image()` (add a thin adapter if needed to preserve backward compat during migration)
- The `DocumentRouter` calls `engine.process_image()` uniformly on all engines
- Existing `OCREngineManager`, `engine_router.py`, and `engine_selector.py` are **deprecated** — `DocumentRouter` replaces their routing logic. They remain importable but are no longer in the active pipeline path

**Bbox normalization:** Surya returns bbox values as `list[float]`. All engines normalize to `tuple[int, int, int, int]` at the adapter boundary before returning `OCRResult`.

### A3. New Components

| Component | File | Purpose |
|-----------|------|---------|
| DocumentRouter | `core/orchestrator/document_router.py` | Main pipeline orchestrator — owns the full flow |
| PyMuPDF Engine | `core/engines/pymupdf_engine.py` | Digital PDF text extraction + per-page classification. Uses `page.get_pixmap(dpi=300)` for scanned page image extraction |
| VLM Engine | `core/engines/vlm_engine.py` | Multi-provider VLM interface |
| VLM Providers | `core/engines/vlm_providers/` | `gpt4o.py`, `claude.py`, `gemini.py` |
| VLM Router | `core/engines/vlm_router.py` | Best-for-task provider selection from YAML rules |
| Handwriting Detector | `core/engines/handwriting_detector.py` | Dual-signal detection (confidence heuristic + layout label matching) |
| Region Stitcher | `core/orchestrator/region_stitcher.py` | Merge multi-source results in reading order |
| PaddleOCR Engine | `core/engines/paddle_engine.py` | Disabled stub — raises `NotImplementedError` on `process_image()` |
| Pipeline Config | `core/config/pipeline_config.py` | YAML loader + validation dataclass |

### A4. Modified Components

| Component | File | Changes |
|-----------|------|---------|
| Surya Engine | `core/engines/surya_engine.py` | Extend `OCREngine(ABC)`, expose layout detection results via `process_image()` return value |
| Main Orchestrator | `core/orchestrator/main_orchestrator.py` | Delegate to DocumentRouter instead of direct engine calls |
| Config Manager | `core/config.py` | Load `engine_config.yaml` alongside existing config |
| Engine Manager | `core/engines/engine_manager.py` | No changes — `OCREngine(ABC)` remains the base. `OCREngineManager` deprecated but not removed |

### A5. Handwriting Detection

Dual-signal approach:

**Signal 1 — Confidence Heuristic (primary):**
- Compute per-line confidence from Surya recognition
- Lines with confidence < `line_confidence_floor` (default 0.60) flagged as potential handwriting
- Calculate: `low_confidence_line_area / total_line_area`
- This is the reliable signal — works with any Surya version

**Signal 2 — Layout Label Matching (supplementary):**
- Surya layout predictor returns `box.label` for each region (known labels: `Text`, `Title`, `Table`, `Figure`, `List`, `Caption`, `Formula`, `Footnote`, `Page-header`, `Page-footer`, `Section-header`)
- **Important:** Standard Surya does NOT have a `"Handwriting"` label. This signal checks for non-standard or future labels by matching against a configurable label list in YAML (`handwriting_labels: ["Handwriting", "Handwritten"]`)
- If no matching labels found, Signal 2 returns 0.0 — falls back entirely to Signal 1
- This is future-proofed for when Surya adds handwriting classification

**Combined decision:**
```python
layout_signal = match_layout_labels(surya_layout, config.handwriting_labels)
confidence_signal = compute_low_confidence_area(surya_lines, config.line_confidence_floor)

hw_pct = max(layout_signal, confidence_signal)

route_to_vlm = (
    hw_pct >= config.handwriting_threshold             # ≥ 10%
    and surya_avg_confidence < config.surya_confidence  # < pipeline threshold
    and vlm_region_count < config.max_vlm_regions       # cost cap
    and region_area >= config.min_region_area            # skip noise
)
```

**When `max_vlm_regions` cap is exceeded:** Sort flagged regions by area (largest first), route top N to VLM, remaining regions keep Surya's result with a `low_confidence_warning: true` flag in metadata.

### A6. Region-Level VLM Routing

Instead of sending full pages to VLM:

1. Surya layout detection provides bounding boxes for all regions
2. Handwriting detector flags specific regions based on confidence + optional layout labels
3. Region cropper extracts each flagged region as a separate image using bbox coordinates from the page image (rendered at 300 DPI by PyMuPDF)
4. VLM processes only cropped regions — smaller images, cheaper calls, better focus
5. Region stitcher merges results:
   - Printed regions: Surya text at original bbox position
   - Handwriting regions: VLM text at original bbox position
   - Reading order: group regions into rows using y-coordinate clustering (tolerance = median line height), then sort left-to-right within each row. Handles multi-column layouts.
   - Overlapping regions merged with higher-confidence result winning

### A7. VLM Best-for-Task Routing

Provider selection based on YAML routing rules with fallback chains:

```yaml
routing_rules:
  medical_handwriting:
    primary: "claude"
    fallback: ["gpt-4o", "gemini"]
  prescription:
    primary: "claude"
    fallback: ["gpt-4o"]
  general_handwriting:
    primary: "gpt-4o"
    fallback: ["claude", "gemini"]
  default:
    primary: "gpt-4o"
    fallback: ["claude", "gemini"]
```

The `VLMRouter` matches document type (from existing `document_profiler/master_profiler.py`) + region characteristics to a routing rule. If no specific rule matches, uses `default`. If the primary provider fails/times out, tries each fallback in order.

Individual VLM providers (`gpt4o.py`, `claude.py`, `gemini.py`) implement `VLMProviderBase` — NOT `OCREngine`. The `VLMEngine` class (section A3) extends `OCREngine(ABC)` and wraps the providers, acting as the adapter between the pipeline's `process_image()` interface and the provider-specific API calls.

```python
class VLMProviderBase(ABC):
    """Implemented by gpt4o.py, claude.py, gemini.py"""
    @abstractmethod
    async def recognize_region(self, image: np.ndarray, prompt: str) -> VLMResult: ...

    @abstractmethod
    def is_available(self) -> bool: ...  # checks API key env var exists and is non-empty

class VLMEngine(OCREngine):
    """Extends OCREngine, delegates to VLMProviderBase implementations"""
    def __init__(self):
        super().__init__(engine_type=OCREngineType.VLM)
    def process_image(self, image) -> OCRResult:
        # selects provider via VLMRouter, calls provider.recognize_region()
        ...
```

### A8. YAML Configuration Schema

File: `config/engine_config.yaml`

```yaml
pipeline:
  confidence_threshold: 0.85     # Surya-to-VLM routing gate
  handwriting_threshold: 0.10    # 10% area threshold
  line_confidence_floor: 0.60    # per-line handwriting heuristic
  max_vlm_regions: 10            # cost cap per document
  min_region_area: 500           # px², skip tiny noise regions
  vlm_dry_run: false             # if true: log VLM routing decisions but skip API calls, use Surya result
  vlm_retry_count: 2             # retries per VLM provider before trying fallback
  handwriting_labels:            # layout labels to match (future-proofed)
    - "Handwriting"
    - "Handwritten"

engines:
  pymupdf:
    enabled: true
    digital_text_min_length: 50    # chars per page
    image_coverage_max: 0.30       # 30%
    render_dpi: 300                # DPI for scanned page image extraction

  surya:
    enabled: true
    device: auto                   # auto/mps/cuda/cpu
    det_batch_size: null           # null = auto-detect from device
    rec_batch_size: null

  paddle:
    enabled: false                 # disabled by default, stub only
    version: "v5"

  vlm:
    enabled: true
    providers:
      gpt-4o:
        api_key_env: "OPENAI_API_KEY"
        model: "gpt-4o"
        max_tokens: 4096
        timeout: 30
      claude:
        api_key_env: "ANTHROPIC_API_KEY"
        model: "claude-sonnet-4-20250514"
        max_tokens: 4096
        timeout: 30
      gemini:
        api_key_env: "GOOGLE_API_KEY"
        model: "gemini-2.0-flash"
        max_tokens: 4096
        timeout: 30
    routing_rules:
      medical_handwriting:
        primary: "claude"
        fallback: ["gpt-4o", "gemini"]
      prescription:
        primary: "claude"
        fallback: ["gpt-4o"]
      general_handwriting:
        primary: "gpt-4o"
        fallback: ["claude", "gemini"]
      default:
        primary: "gpt-4o"
        fallback: ["claude", "gemini"]

  tesseract:
    enabled: false                 # legacy, not in main routing
  easyocr:
    enabled: false                 # legacy, not in main routing
```

**Note:** `confidence_threshold` exists only at the `pipeline` level. It controls the Surya-to-VLM routing gate. There is no separate `engines.surya.confidence_threshold` to avoid ambiguity.

**PipelineConfig dataclass** validates at startup:
- All referenced providers have API key env vars set (or warns)
- Thresholds are in valid ranges (0.0-1.0)
- At least one engine enabled
- Disabled engines are not imported or initialized
- Routing rule fallback providers must exist in providers list

### A9. PaddleOCR Stub

`core/engines/paddle_engine.py` — a pure stub:
- Extends `OCREngine(ABC)`
- `initialize()` → returns `False` with log message "PaddleOCR not yet implemented"
- `process_image()` → raises `NotImplementedError("PaddleOCR v5 integration pending")`
- `cleanup()` → no-op
- No PaddleOCR import — the file has zero external dependencies
- When `paddle.enabled: false` in YAML, the class is never instantiated by `DocumentRouter`

Pipeline slot: after Surya confidence check, before VLM routing. When PaddleOCR is fully implemented and `enabled: true`, scanned pages with moderate confidence go to PaddleOCR before falling through to VLM.

### A10. Microservices Config Sharing

All services load the same `engine_config.yaml`:

- **Docker:** mounted as read-only volume across all service containers
  ```yaml
  volumes:
    - ./config/engine_config.yaml:/app/config/engine_config.yaml:ro
  ```
- **Non-Docker:** `ENGINE_CONFIG_PATH` env var points to shared file
- **PipelineConfig** lives in `core/config/pipeline_config.py` — importable by any service
- Config is loaded once at startup, cached in-process

### A11. Data Flow Types

```python
@dataclass
class PageClassification:
    page_number: int
    is_digital: bool
    text: str | None              # populated if digital
    image: np.ndarray | None      # populated if scanned (rendered at configured DPI)

@dataclass
class RegionResult:
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    text: str
    source: str              # "surya", "vlm", "pymupdf", "paddle"
    confidence: float
    region_type: str         # "printed", "handwriting", "table", etc.
    low_confidence_warning: bool  # true if region exceeded VLM cap

@dataclass
class PageResult:
    page_number: int
    regions: list[RegionResult]
    full_text: str           # stitched reading-order text
    handwriting_percentage: float
    processing_sources: list[str]  # engines used

@dataclass
class DocumentResult:
    pages: list[PageResult]
    full_text: str
    total_confidence: float
    engine_stats: dict       # per-engine timing and usage
```

---

## Error Handling

- **PyMuPDF failure** (corrupted PDF): Treat all pages as scanned, fall through to Surya. Image extraction via PIL/cv2 fallback
- **Surya failure**: Log error, skip page with warning in result metadata
- **VLM provider timeout/error**: Try each fallback provider in order per routing rule. If all fail, return Surya result with `low_confidence_warning: true`
- **All engines fail for a page**: Return empty result with error metadata, don't crash the document
- **Config validation failure**: Startup fails with clear error message listing invalid fields
- **VLM dry-run mode**: When `vlm_dry_run: true`, log which regions would be sent to which VLM provider (including rule match and provider selection), but skip the API call and use Surya's result instead. Useful for tuning thresholds before incurring VLM costs.

## Testing Strategy

- Unit tests per engine (mock external APIs)
- Integration tests for full pipeline with fixture documents
- YAML config validation tests (valid, invalid, edge cases)
- Handwriting detection tests with known confidence scores and layout results
- Region stitcher tests with overlapping/adjacent/multi-column regions
- VLM routing rule matching tests with fallback chain scenarios
- VLM dry-run mode verification

---

## Out of Scope

- API authentication (removed from this workstream)
- PaddleOCR full implementation (stub only — raises NotImplementedError)
- VLM provider benchmarking (future — needed for best-for-task tuning)
- Config hot-reload via SIGHUP (future enhancement)
- Cost tracking / billing per VLM call (future)
