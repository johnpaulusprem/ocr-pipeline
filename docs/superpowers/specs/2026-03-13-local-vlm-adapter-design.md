# Local VLM Adapter — Pluggable OCR Fallback Design

**Date:** 2026-03-13
**Status:** Approved

## Problem Statement

The OCR cascade currently ends at Tesseract/EasyOCR when Surya produces poor results. EasyOCR is being removed. A pluggable final fallback using local VLM models (starting with LightOnOCR-2-1B) is needed. The adapter must be swappable via YAML config — today LightOnOCR, tomorrow any other model.

## Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Adapter pattern | Abstract `LocalOCRAdapter` base class | Local models have different lifecycle (load once, hold GPU memory) vs cloud VLMs (stateless API calls). Dedicated interface keeps it clean. |
| First implementation | `LightOnOCRAdapter` wrapping `lightonai/LightOnOCR-2-1B` | 1B params, native MPS support, state-of-the-art OCR accuracy, ~4GB at float32 |
| Configuration | YAML under `engines.local_vlm` | Consistent with existing engine config pattern. Swap model = change YAML. |
| Model loading | Lazy — loads on first fallback hit, not at startup | Avoids holding GPU memory when cascade never reaches it |
| Cascade position | Final fallback after Tesseract | Full-page VLM OCR is the heaviest operation, used only when traditional engines fail |
| Device selection | Auto-detect: CUDA (EC2) → MPS (Mac) → CPU | Matches existing `device_config.py` detection order |
| Input mode | Full page image | LightOnOCR is designed for document-level OCR, not region cropping |
| EasyOCR | Removed from cascade | Replaced by local VLM as final fallback |

## Cascade Flow

```
Document Input (PDF or Image)
    │
    ├─ PDF → PyMuPDF digital text extraction
    │        ├─ Good text? → DONE (source: pymupdf)
    │        └─ Scanned/failed → render to image, continue ↓
    │
    ├─ Image → Surya OCR
    │          ├─ Good quality? → DONE (source: surya)
    │          └─ Poor (conf < 60%, words < 10, garbage) → continue ↓
    │
    ├─ Tesseract OCR
    │  ├─ Good quality? → DONE (source: tesseract)
    │  └─ Poor → continue ↓
    │
    └─ Local VLM Adapter (LightOnOCR-2-1B)
       ├─ enabled: true → run full-page OCR → DONE (source: local_vlm)
       └─ enabled: false → return best result from above
```

Quality check (`is_ocr_result_poor`) criteria (unchanged):
- Confidence < 60%
- Word count < 10
- Alphanumeric ratio < 70%

## Adapter Interface

```python
# src/ocr_service/core/engines/local_vlm/adapter.py

from abc import ABC, abstractmethod
import numpy as np
import torch


class LocalOCRAdapter(ABC):
    """Pluggable adapter for local VLM-based OCR models.

    Lifecycle:
        adapter = SomeAdapter(model_name, max_tokens)
        adapter.load_model(device, dtype)    # Called once, lazy
        text, conf = adapter.recognize_page(image)  # Called per page
        adapter.unload()                     # Cleanup
    """

    @abstractmethod
    def load_model(self, device: str, dtype: torch.dtype) -> None:
        """Load model and processor into memory. Called once on first use."""

    @abstractmethod
    def recognize_page(self, image: np.ndarray) -> tuple[str, float]:
        """Run OCR on a full page image.

        Args:
            image: Page image as numpy array (BGR, from OpenCV).

        Returns:
            (extracted_text, confidence) where confidence is 0.0-100.0.
        """

    @abstractmethod
    def unload(self) -> None:
        """Release model from GPU/memory."""

    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model is currently loaded in memory."""
```

## LightOnOCR Adapter Implementation

```python
# src/ocr_service/core/engines/local_vlm/lightonocr_adapter.py

class LightOnOCRAdapter(LocalOCRAdapter):
    def __init__(self, model_name: str, max_tokens: int = 1024):
        self._model_name = model_name
        self._max_tokens = max_tokens
        self._model = None
        self._processor = None

    def load_model(self, device: str, dtype: torch.dtype) -> None:
        from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
        self._device = device
        self._dtype = dtype
        self._model = LightOnOcrForConditionalGeneration.from_pretrained(
            self._model_name, torch_dtype=dtype
        ).to(device)
        self._processor = LightOnOcrProcessor.from_pretrained(self._model_name)

    def recognize_page(self, image: np.ndarray) -> tuple[str, float]:
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Convert BGR numpy → PIL RGB
        from PIL import Image
        import cv2
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        # Build conversation (LightOnOCR chat template format)
        # HF chat template uses "url" key for both URLs and PIL Image objects
        conversation = [{"role": "user", "content": [{"type": "image", "url": pil_image}]}]

        inputs = self._processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {
            k: v.to(device=self._device, dtype=self._dtype) if v.is_floating_point() else v.to(self._device)
            for k, v in inputs.items()
        }

        output_ids = self._model.generate(**inputs, max_new_tokens=self._max_tokens)
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        text = self._processor.decode(generated_ids, skip_special_tokens=True)

        # LightOnOCR doesn't return confidence — use word count heuristic
        word_count = len(text.split())
        confidence = min(85.0, word_count * 2.0) if word_count > 5 else 30.0

        return text, confidence

    def unload(self) -> None:
        import torch
        del self._model
        del self._processor
        self._model = None
        self._processor = None
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_loaded(self) -> bool:
        return self._model is not None
```

## Adapter Registry

```python
# src/ocr_service/core/engines/local_vlm/registry.py

_ADAPTER_REGISTRY: dict[str, type[LocalOCRAdapter]] = {}


def register_adapter(name: str, cls: type[LocalOCRAdapter]) -> None:
    _ADAPTER_REGISTRY[name] = cls


def get_adapter(name: str) -> type[LocalOCRAdapter]:
    if name not in _ADAPTER_REGISTRY:
        raise KeyError(f"Unknown local VLM adapter: {name!r}. Available: {list(_ADAPTER_REGISTRY.keys())}")
    return _ADAPTER_REGISTRY[name]


# Auto-register built-in adapters
from .lightonocr_adapter import LightOnOCRAdapter
register_adapter("lightonocr", LightOnOCRAdapter)
```

## YAML Configuration

Addition to `config/engine_config.yaml`:

```yaml
engines:
  # ... existing pymupdf, surya, tesseract, vlm sections unchanged ...

  local_vlm:
    enabled: true
    adapter: "lightonocr"
    model: "lightonai/LightOnOCR-2-1B"
    max_tokens: 1024
    device: auto    # auto → cuda (EC2) / mps (Mac) / cpu
```

## PipelineConfig Addition

```python
# In src/ocr_service/core/config/pipeline_config.py

@dataclass
class LocalVLMConfig:
    enabled: bool = False
    adapter: str = "lightonocr"
    model: str = "lightonai/LightOnOCR-2-1B"
    max_tokens: int = 1024
    device: str = "auto"

@dataclass
class EnginesConfig:
    pymupdf: PyMuPDFConfig = field(default_factory=PyMuPDFConfig)
    surya: SuryaConfig = field(default_factory=SuryaConfig)
    paddle: PaddleConfig = field(default_factory=PaddleConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    tesseract: SimpleEngineConfig = field(default_factory=SimpleEngineConfig)
    easyocr: SimpleEngineConfig = field(default_factory=SimpleEngineConfig)
    local_vlm: LocalVLMConfig = field(default_factory=LocalVLMConfig)    # NEW
```

### Methods to update in `PipelineConfig`

1. **`_parse()`** — add parsing for `local_vlm`:
   ```python
   local_vlm = LocalVLMConfig(**engines_raw.get("local_vlm", {}))
   ```
   Pass `local_vlm=local_vlm` to `EnginesConfig(...)`.

2. **`_validate()`** — include `local_vlm.enabled` in `any_enabled` check.

3. **`get_enabled_engines()`** — add block for `local_vlm` returning its config.

## Cascade Integration (API Service Changes)

In `src/ocr_service/api/services/ocr_service.py`:

### Remove

- All EasyOCR code: `EASYOCR_AVAILABLE`, `_easyocr_reader`, `get_easyocr_reader()`, `perform_ocr_easyocr()`
- EasyOCR from `perform_ocr()` auto mode (Step 3)
- EasyOCR from health check response
- EasyOCR specific engine route

### Add

- `_local_vlm_adapter: LocalOCRAdapter | None` module-level singleton
- `get_local_vlm_adapter()` — lazy loader reading from YAML config
- `perform_ocr_local_vlm(image)` — calls `adapter.recognize_page(image)`
- In `perform_ocr()` auto mode, replace EasyOCR step with local VLM step:

```python
# AUTO MODE cascade:
# Step 1: Surya (best quality)
# Step 2: Tesseract (fast, reliable)
# Step 3: Local VLM (heavyweight final fallback)
if local_vlm_available:
    text_vlm, conf_vlm = perform_ocr_local_vlm(image)
    if text_vlm and (conf_vlm > best_conf or is_ocr_result_poor(best_text, best_conf)):
        return text_vlm, conf_vlm, "local_vlm"
```

### Device Auto-Detection

Matches existing `device_config.py` order (CUDA → MPS → CPU):

```python
def _resolve_device(device_str: str) -> tuple[str, torch.dtype]:
    if device_str == "auto":
        if torch.cuda.is_available():
            return "cuda", torch.bfloat16
        elif torch.backends.mps.is_available():
            return "mps", torch.float32
        else:
            return "cpu", torch.float32
    dtype = torch.float32 if device_str in ("mps", "cpu") else torch.bfloat16
    return device_str, dtype
```

### EasyOCR Cleanup in ocr_service.py

Beyond removing EasyOCR functions, also update:
- `HealthResponse` Pydantic model: replace `easyocr_available: bool` → `local_vlm_available: bool`
- `Base64Request` model: remove `easyocr` from engine comment, add `local_vlm`
- `health_check()` endpoint: return `local_vlm_available` instead of `easyocr_available`
- `service_info()` endpoint: replace `easyocr` with `local_vlm` in available engines
- `ocr_read()` and `ocr_read_base64()` docstrings: update engine list

### EasyOCR Cleanup in Other Files

- `src/ocr_service/core/engines/__init__.py`: add `LOCAL_VLM = "local_vlm"` to `OCREngineType` enum (keep `EASYOCR` for backward compat but it won't be used)
- `src/ocr_service/core/engines/easyocr_engine.py`: leave as-is (dead code, not in active routing)
- `src/ocr_service/core/orchestrator/engine_selector.py`: leave as-is (DocumentRouter uses its own selection, not this cascade)

## File Structure

```
src/ocr_service/core/engines/
├── local_vlm/
│   ├── __init__.py              # NEW — exports LocalOCRAdapter, get_adapter
│   ├── adapter.py               # NEW — LocalOCRAdapter ABC
│   ├── registry.py              # NEW — adapter name → class mapping
│   └── lightonocr_adapter.py    # NEW — LightOnOCRAdapter
├── engine_manager.py            # untouched
├── surya_engine.py              # untouched
├── pymupdf_engine.py            # untouched
├── vlm_engine.py                # untouched (cloud VLM)
└── ...
```

## Files Changed

| File | Change |
|------|--------|
| `src/ocr_service/core/engines/local_vlm/adapter.py` | NEW — ABC |
| `src/ocr_service/core/engines/local_vlm/registry.py` | NEW — adapter registry |
| `src/ocr_service/core/engines/local_vlm/lightonocr_adapter.py` | NEW — LightOnOCR impl |
| `src/ocr_service/core/engines/local_vlm/__init__.py` | NEW — package exports |
| `src/ocr_service/core/config/pipeline_config.py` | ADD `LocalVLMConfig` dataclass, update `_parse()`, `_validate()`, `get_enabled_engines()` |
| `src/ocr_service/core/engines/__init__.py` | ADD `LOCAL_VLM` to `OCREngineType` enum |
| `src/ocr_service/api/services/ocr_service.py` | REMOVE EasyOCR, ADD local VLM fallback, update Pydantic models |
| `config/engine_config.yaml` | ADD `local_vlm` section |
| `pyproject.toml` | ADD `lightonocr` optional dep, update `all` group |

## Files Untouched

- `src/ocr_service/core/orchestrator/document_router.py` — keeps its own VLM routing for handwriting
- `src/ocr_service/core/engines/vlm_engine.py` — cloud VLM providers unchanged
- `src/ocr_service/core/engines/vlm_providers/` — all cloud providers unchanged
- `src/ocr_service/api/app.py` — app factory unchanged
- `src/ocr_service/workflow.py` — unchanged
- `src/ocr_service/__main__.py` — unchanged

## Dependencies

Update `pyproject.toml` optional dependencies:

```toml
[project.optional-dependencies]
# existing groups unchanged...
lightonocr = ["transformers>=5.0.0", "torch>=2.0", "pypdfium2>=4.0"]
# Update 'all' group to include lightonocr instead of easyocr:
all = ["ocr-service[surya,tesseract,lightonocr,vlm,science,dev]"]
```

Note: `easyocr` optional dep group is kept for backward compatibility but removed from `all`.

## Scope

**In scope:**
- `LocalOCRAdapter` ABC and registry
- `LightOnOCRAdapter` implementation
- Remove EasyOCR from cascade
- Add local VLM as final fallback in API service cascade
- YAML configuration for local VLM
- `LocalVLMConfig` dataclass in pipeline config
- Device auto-detection (MPS/CUDA/CPU)

**Out of scope:**
- DocumentRouter changes (keeps its own cloud VLM routing)
- Training or fine-tuning LightOnOCR
- Batch processing (one page at a time)
- Model quantization (future optimization)
