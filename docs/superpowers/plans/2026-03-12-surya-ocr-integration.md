# Surya OCR Integration — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace Tesseract as primary OCR engine with Surya, remove TrOCR and Textract, keep PaddleOCR code inactive.

**Architecture:** Drop-in Surya engine following existing engine pattern (recognize_text interface). Router updated to route all regions to Surya as primary, Tesseract as fallback, EasyOCR as tertiary. Device auto-detection for MPS (M4 Pro), CUDA (A100), CPU.

**Tech Stack:** surya-ocr, torch, PIL, numpy, FastAPI

**Spec:** `docs/superpowers/specs/2026-03-12-surya-ocr-integration-design.md`

---

## File Structure

### New Files
| File | Responsibility |
|------|---------------|
| `src/pyt/core/engines/surya_engine.py` | Surya OCR engine wrapper — detection, recognition, layout, reading order |
| `src/pyt/core/engines/device_config.py` | Device auto-detection (MPS/CUDA/CPU) and batch size config |
| `src/pyt/test/test_surya_engine.py` | Unit tests for Surya engine |
| `src/pyt/test/test_device_config.py` | Unit tests for device config |

### Modified Files
| File | Change |
|------|--------|
| `src/pyt/core/engines/engine_router.py` | Add SURYA enum, routing rules, capabilities, process_with_engine branch |
| `src/pyt/core/engines/engine_manager.py` | Add SURYA to OCREngineType enum |
| `src/pyt/core/engines/region_based_ocr.py` | Add Surya as primary engine |
| `src/pyt/core/orchestrator/engine_selector.py` | Add SURYA enum, remove TrOCR config, add Surya selection |
| `src/pyt/core/orchestrator/main_orchestrator.py` | Update cascade tiers, remove TrOCR instantiation |
| `src/pyt/core/orchestrator/document_profiler.py` | Replace TrOCR refs with Surya |
| `src/pyt/module/engine_adapter.py` | Add adapt_surya_config, remove adapt_trocr_config |
| `src/pyt/module/orchestrator_config.py` | Replace TrOCR engine config with Surya |
| `src/pyt/module/confidence_selector.py` | Replace TrOCR refs with Surya |
| `src/pyt/module/consensus_builder.py` | Replace TrOCR refs with Surya |
| `src/pyt/module/fallback_manager.py` | Replace TrOCR refs with Surya |
| `src/pyt/module/parallel_processor.py` | Replace TrOCR refs with Surya |
| `src/pyt/module/test_orchestrator.py` | Replace TrOCR refs with Surya |
| `src/pyt/module/document_profiler/analyzers/processing_analyzer.py` | Replace TrOCR refs with Surya |
| `src/pyt/shared/medical_utils.py` | Update comment ref |
| `api/unified_api.py` | Remove Textract, add Surya as primary OCR path |
| `api/services/ocr_service.py` | Remove Textract functions and references |
| `app.py` | Remove Textract, update UI strings |
| `enabler/streamlit/streamlit_app.py` | Update UI strings |
| `requirements.ocr.txt` | Add surya-ocr, torch, easyocr |

### Deleted Files
| File | Reason |
|------|--------|
| `src/pyt/core/engines/trocr_engine.py` | TrOCR engine removed, replaced by Surya |

---

## Chunk 1: Foundation — Device Config + Surya Engine

### Task 1: Install dependencies

**Files:**
- Modify: `requirements.ocr.txt`

- [ ] **Step 1: Read current requirements**

Read `requirements.ocr.txt` to see current state.

- [ ] **Step 2: Add new dependencies**

Add to `requirements.ocr.txt`:
```
surya-ocr>=0.17.0,<0.18.0
torch>=2.0.0
easyocr>=1.7.0
```

- [ ] **Step 3: Install dependencies**

Run: `uv pip install -r requirements.ocr.txt`
Expected: All packages install successfully. Surya model weights will download on first use.

- [ ] **Step 4: Verify surya import works**

Run:
```bash
python -c "
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor
from surya.detection import DetectionPredictor
from surya.layout import LayoutPredictor
print('Surya OK — all imports work')
"
```
Expected: `Surya OK — all imports work`

- [ ] **Step 5: Commit**

```bash
git add requirements.ocr.txt
git commit -m "deps: add surya-ocr, torch, easyocr to requirements"
```

---

### Task 2: Create device_config.py

**Files:**
- Create: `src/pyt/core/engines/device_config.py`
- Create: `src/pyt/test/test_device_config.py`

- [ ] **Step 1: Write the failing test**

Create `src/pyt/test/test_device_config.py`:
```python
"""Tests for device configuration auto-detection."""
import os
import pytest
from unittest.mock import patch


def test_get_device_config_returns_dataclass():
    from pyt.core.engines.device_config import get_device_config, DeviceConfig
    config = get_device_config()
    assert isinstance(config, DeviceConfig)
    assert config.device in ("mps", "cuda", "cpu")
    assert config.surya_det_batch > 0
    assert config.surya_rec_batch > 0


def test_cpu_fallback():
    from pyt.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=False):
        config = get_device_config()
        assert config.device == "cpu"
        assert config.surya_det_batch == 8
        assert config.surya_rec_batch == 16


def test_mps_detection():
    from pyt.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=True):
        config = get_device_config()
        assert config.device == "mps"
        assert config.surya_det_batch == 32
        assert config.surya_rec_batch == 128


def test_cuda_detection():
    from pyt.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=True):
        config = get_device_config()
        assert config.device == "cuda"
        assert config.surya_det_batch == 512
        assert config.surya_rec_batch == 1024


def test_env_var_override():
    from pyt.core.engines.device_config import get_device_config
    with patch.dict(os.environ, {
        "SURYA_DEVICE": "cpu",
        "SURYA_DET_BATCH_SIZE": "4",
        "SURYA_REC_BATCH_SIZE": "8",
    }):
        config = get_device_config()
        assert config.device == "cpu"
        assert config.surya_det_batch == 4
        assert config.surya_rec_batch == 8


def test_warm_up_skipped_on_cpu():
    from pyt.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=False):
        config = get_device_config()
        assert config.warm_up is False


def test_warm_up_enabled_on_gpu():
    from pyt.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=True):
        config = get_device_config()
        assert config.warm_up is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest src/pyt/test/test_device_config.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.pyt.core.engines.device_config'`

- [ ] **Step 3: Write minimal implementation**

Create `src/pyt/core/engines/device_config.py`:
```python
"""Device auto-detection and batch size configuration for OCR engines."""
import os
import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceConfig:
    """Device and batch size configuration."""
    device: str
    surya_det_batch: int
    surya_rec_batch: int
    warm_up: bool


# Default batch sizes per device
_DEVICE_DEFAULTS = {
    "mps": {"surya_det_batch": 32, "surya_rec_batch": 128, "warm_up": True},
    "cuda": {"surya_det_batch": 512, "surya_rec_batch": 1024, "warm_up": True},
    "cpu": {"surya_det_batch": 8, "surya_rec_batch": 16, "warm_up": False},
}


def _detect_device() -> str:
    """Auto-detect best available device."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_device_config() -> DeviceConfig:
    """Get device config with env var overrides.

    Environment variables:
        SURYA_DEVICE: Override device (mps, cuda, cpu)
        SURYA_DET_BATCH_SIZE: Override detection batch size
        SURYA_REC_BATCH_SIZE: Override recognition batch size
    """
    device = os.environ.get("SURYA_DEVICE", _detect_device())
    defaults = _DEVICE_DEFAULTS.get(device, _DEVICE_DEFAULTS["cpu"])

    config = DeviceConfig(
        device=device,
        surya_det_batch=int(os.environ.get("SURYA_DET_BATCH_SIZE", defaults["surya_det_batch"])),
        surya_rec_batch=int(os.environ.get("SURYA_REC_BATCH_SIZE", defaults["surya_rec_batch"])),
        warm_up=defaults["warm_up"],
    )

    logger.info(f"Device config: {config}")
    return config
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest src/pyt/test/test_device_config.py -v`
Expected: All 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/pyt/core/engines/device_config.py src/pyt/test/test_device_config.py
git commit -m "feat: add device auto-detection config for Surya OCR"
```

---

### Task 3: Create surya_engine.py

**Files:**
- Create: `src/pyt/core/engines/surya_engine.py`
- Create: `src/pyt/test/test_surya_engine.py`

- [ ] **Step 1: Write the failing test**

Create `src/pyt/test/test_surya_engine.py`:
```python
"""Tests for Surya OCR engine wrapper."""
import numpy as np
import pytest
from unittest.mock import patch, MagicMock


@pytest.fixture
def mock_surya_predictors():
    """Mock Surya predictors to avoid loading real models in tests."""
    mock_foundation = MagicMock()
    mock_recognition = MagicMock()
    mock_detection = MagicMock()
    mock_layout = MagicMock()

    with patch("pyt.core.engines.surya_engine.FoundationPredictor", return_value=mock_foundation), \
         patch("pyt.core.engines.surya_engine.RecognitionPredictor", return_value=mock_recognition), \
         patch("pyt.core.engines.surya_engine.DetectionPredictor", return_value=mock_detection), \
         patch("pyt.core.engines.surya_engine.LayoutPredictor", return_value=mock_layout):
        yield {
            "foundation": mock_foundation,
            "recognition": mock_recognition,
            "detection": mock_detection,
            "layout": mock_layout,
        }


def _make_mock_text_line(text="Patient Name: John", confidence=0.95, bbox=(10, 20, 200, 40)):
    line = MagicMock()
    line.text = text
    line.confidence = confidence
    line.bbox = list(bbox)
    line.polygon = [[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]]]
    return line


def _make_mock_prediction(text_lines=None):
    pred = MagicMock()
    if text_lines is None:
        text_lines = [_make_mock_text_line()]
    pred.text_lines = text_lines
    pred.image_bbox = [0, 0, 800, 600]
    return pred


def test_engine_initializes(mock_surya_predictors):
    from pyt.core.engines.surya_engine import SuryaEngine
    engine = SuryaEngine()
    assert engine.initialize() is True
    assert engine.is_initialized is True


def test_engine_not_initialized_before_init():
    with patch("pyt.core.engines.surya_engine.FoundationPredictor"), \
         patch("pyt.core.engines.surya_engine.RecognitionPredictor"), \
         patch("pyt.core.engines.surya_engine.DetectionPredictor"), \
         patch("pyt.core.engines.surya_engine.LayoutPredictor"):
        from pyt.core.engines.surya_engine import SuryaEngine
        engine = SuryaEngine()
        assert engine.is_initialized is False


def test_recognize_text_returns_result(mock_surya_predictors):
    from pyt.core.engines.surya_engine import SuryaEngine, SuryaOCRResult

    mock_pred = _make_mock_prediction([
        _make_mock_text_line("Patient Name: John Doe", 0.95, (10, 20, 300, 40)),
        _make_mock_text_line("DOB: 1990-01-15", 0.92, (10, 50, 250, 70)),
    ])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    result = engine.recognize_text(image)

    assert isinstance(result, SuryaOCRResult)
    assert "Patient Name: John Doe" in result.text
    assert "DOB: 1990-01-15" in result.text
    assert result.confidence > 0
    assert result.processing_time >= 0
    assert len(result.line_bboxes) == 2


def test_recognize_text_with_region_bbox(mock_surya_predictors):
    from pyt.core.engines.surya_engine import SuryaEngine

    mock_pred = _make_mock_prediction([_make_mock_text_line("Test", 0.90)])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    result = engine.recognize_text(image, region_bbox=(10, 20, 300, 200))
    assert result.text == "Test"


def test_recognize_text_empty_result(mock_surya_predictors):
    from pyt.core.engines.surya_engine import SuryaEngine

    mock_pred = _make_mock_prediction([])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    result = engine.recognize_text(image)
    assert result.text == ""
    assert result.confidence == 0.0


def test_cleanup(mock_surya_predictors):
    from pyt.core.engines.surya_engine import SuryaEngine
    engine = SuryaEngine()
    engine.initialize()
    engine.cleanup()
    assert engine.is_initialized is False


def test_recognize_text_without_init_raises(mock_surya_predictors):
    from pyt.core.engines.surya_engine import SuryaEngine
    engine = SuryaEngine()
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="not initialized"):
        engine.recognize_text(image)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest src/pyt/test/test_surya_engine.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Write implementation**

Create `src/pyt/core/engines/surya_engine.py`:
```python
"""Surya OCR engine wrapper — detection, recognition, layout analysis."""
import logging
import os
import time
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from .device_config import get_device_config

logger = logging.getLogger(__name__)

# Lazy imports — set after initialize()
FoundationPredictor = None
RecognitionPredictor = None
DetectionPredictor = None
LayoutPredictor = None

try:
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    from surya.layout import LayoutPredictor
    HAS_SURYA = True
except ImportError:
    HAS_SURYA = False


@dataclass
class SuryaOCRResult:
    """Result from Surya OCR processing."""
    text: str
    confidence: float
    processing_time: float
    line_bboxes: List[List[int]] = field(default_factory=list)
    layout_info: Optional[Dict[str, Any]] = None
    reading_order: Optional[List[int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class SuryaEngine:
    """Surya OCR engine with auto device detection and lazy model loading."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_initialized = False
        self._device_config = get_device_config()
        self._recognition_predictor = None
        self._detection_predictor = None
        self._layout_predictor = None
        self._warm_up_complete = False
        self.logger = logging.getLogger(f"{__name__}.surya")

    def initialize(self) -> bool:
        """Initialize Surya models. Returns True if successful."""
        if not HAS_SURYA:
            self.logger.error("surya-ocr package not installed")
            return False

        try:
            # Set device via environment before loading models
            os.environ["TORCH_DEVICE"] = self._device_config.device
            os.environ["DETECTOR_BATCH_SIZE"] = str(self._device_config.surya_det_batch)
            os.environ["RECOGNITION_BATCH_SIZE"] = str(self._device_config.surya_rec_batch)

            # Share one FoundationPredictor to avoid doubling memory (~4-6GB each)
            foundation = FoundationPredictor()
            self._recognition_predictor = RecognitionPredictor(foundation)
            self._detection_predictor = DetectionPredictor()
            self._layout_predictor = LayoutPredictor(foundation)

            self.is_initialized = True
            self.logger.info(
                f"Surya initialized on {self._device_config.device} "
                f"(det_batch={self._device_config.surya_det_batch}, "
                f"rec_batch={self._device_config.surya_rec_batch})"
            )

            # Background warm-up
            if self._device_config.warm_up:
                thread = threading.Thread(target=self._warm_up, daemon=True)
                thread.start()

            return True

        except Exception as e:
            self.logger.error(f"Surya initialization failed: {e}")
            self.is_initialized = False
            return False

    def _warm_up(self):
        """Run a dummy image through the pipeline to warm up models."""
        try:
            dummy = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
            self._recognition_predictor([dummy], det_predictor=self._detection_predictor)
            self._warm_up_complete = True
            self.logger.info("Surya warm-up complete")
        except Exception as e:
            self.logger.warning(f"Surya warm-up failed: {e}")

    def recognize_text(
        self,
        image: np.ndarray,
        region_bbox: Optional[Tuple[int, int, int, int]] = None,
        detect_layout: bool = False,
        reading_order: bool = False,
    ) -> SuryaOCRResult:
        """Process image and extract text using Surya.

        Args:
            image: Input image as numpy array (BGR or RGB, HxWxC)
            region_bbox: Optional (x1, y1, x2, y2) to crop before processing
            detect_layout: Run layout analysis
            reading_order: Include reading order in results

        Returns:
            SuryaOCRResult with extracted text and metadata
        """
        if not self.is_initialized:
            raise RuntimeError("Surya engine not initialized. Call initialize() first.")

        start_time = time.time()

        # Crop to region if specified
        if region_bbox is not None:
            x1, y1, x2, y2 = region_bbox
            image = image[y1:y2, x1:x2]

        # Convert numpy (BGR) to PIL (RGB)
        if len(image.shape) == 3 and image.shape[2] == 3:
            pil_image = Image.fromarray(image[:, :, ::-1])
        else:
            pil_image = Image.fromarray(image)

        # Run recognition (includes detection)
        predictions = self._recognition_predictor(
            [pil_image], det_predictor=self._detection_predictor
        )

        # Extract results
        pred = predictions[0]
        lines = pred.text_lines

        if not lines:
            return SuryaOCRResult(
                text="",
                confidence=0.0,
                processing_time=time.time() - start_time,
                line_bboxes=[],
                metadata={"engine": "surya", "device": self._device_config.device},
            )

        text = "\n".join(line.text for line in lines)
        avg_confidence = sum(line.confidence for line in lines) / len(lines)
        line_bboxes = [line.bbox for line in lines]

        # Optional layout analysis
        layout_info = None
        if detect_layout:
            layout_preds = self._layout_predictor([pil_image])
            layout_pred = layout_preds[0]
            layout_info = {
                "regions": [
                    {
                        "label": box.label,
                        "bbox": box.bbox,
                        "position": box.position,
                    }
                    for box in layout_pred.bboxes
                ]
            }

        processing_time = time.time() - start_time

        return SuryaOCRResult(
            text=text,
            confidence=avg_confidence,
            processing_time=processing_time,
            line_bboxes=line_bboxes,
            layout_info=layout_info,
            reading_order=[box.position for box in layout_pred.bboxes] if detect_layout and layout_info else None,
            metadata={
                "engine": "surya",
                "device": self._device_config.device,
                "num_lines": len(lines),
                "image_bbox": pred.image_bbox,
            },
        )

    def cleanup(self):
        """Release models from memory."""
        self._recognition_predictor = None
        self._detection_predictor = None
        self._layout_predictor = None
        self.is_initialized = False
        self.logger.info("Surya engine cleaned up")
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest src/pyt/test/test_surya_engine.py -v`
Expected: All 7 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/pyt/core/engines/surya_engine.py src/pyt/test/test_surya_engine.py
git commit -m "feat: add Surya OCR engine wrapper with device auto-detection"
```

---

## Chunk 2: Engine Registration — Router, Manager, Adapter

### Task 4: Add SURYA to OCREngineType enums

There are 3 separate OCREngineType enums that must stay in sync.

**Files:**
- Modify: `src/pyt/core/engines/engine_manager.py`
- Modify: `src/pyt/core/engines/engine_router.py`
- Modify: `src/pyt/core/orchestrator/engine_selector.py`

- [ ] **Step 1: Add SURYA to engine_manager.py enum**

Read `src/pyt/core/engines/engine_manager.py`, find the `OCREngineType` enum (~line 22).

Add `SURYA = "surya"` to the enum.

- [ ] **Step 2: Add SURYA to engine_router.py enum and remove TROCR**

Read `src/pyt/core/engines/engine_router.py`, find the `OCREngineType` enum (~line 25).

Replace `TROCR = "trocr"` with `SURYA = "surya"`.

- [ ] **Step 3: Add SURYA to engine_selector.py enum and remove TROCR**

Read `src/pyt/core/orchestrator/engine_selector.py`, find the `OCREngineType` enum (~line 14).

Replace `TROCR = "trocr"` with `SURYA = "surya"`.

- [ ] **Step 4: Commit**

```bash
git add src/pyt/core/engines/engine_manager.py src/pyt/core/engines/engine_router.py src/pyt/core/orchestrator/engine_selector.py
git commit -m "feat: add SURYA to OCREngineType enums, remove TROCR"
```

---

### Task 5: Update engine_router.py — Surya routing

**Files:**
- Modify: `src/pyt/core/engines/engine_router.py`

- [ ] **Step 1: Replace TrOCR import with Surya import**

Replace line 18:
```python
from .trocr_engine import TrOCREngine, TrOCRModel, ProcessingMode, TrOCRResult
```
with:
```python
from .surya_engine import SuryaEngine, SuryaOCRResult
```

- [ ] **Step 2: Replace TrOCR capabilities with Surya capabilities**

Replace TrOCR `EngineCapabilities` block (~lines 145-164) with:
```python
OCREngineType.SURYA: EngineCapabilities(
    engine_type=OCREngineType.SURYA,
    strengths=["layout_analysis", "multilingual", "handwriting", "reading_order", "tables"],
    weaknesses=["gpu_preferred", "model_load_time"],
    best_for=[RegionType.PARAGRAPH, RegionType.HANDWRITING, RegionType.SIGNATURE,
              RegionType.FORM_FIELD, RegionType.TABLE_CELL, RegionType.TITLE,
              RegionType.HEADER, RegionType.FOOTER],
    languages=["en", "zh", "ja", "ko", "hi", "ar", "fr", "de", "es", "pt", "ru", "th", "vi"],
    processing_speed=0.8,
    accuracy_rating=0.92,
    confidence_reliability=0.88,
    memory_usage=3.0,
    gpu_capable=True,
),
```

- [ ] **Step 3: Replace TrOCR initialization with Surya**

Replace TrOCR init block (~lines 205-209) with:
```python
try:
    self.engines[OCREngineType.SURYA] = SuryaEngine()
    self.engines[OCREngineType.SURYA].initialize()
    self.logger.info("Surya engine initialized")
except Exception as e:
    self.logger.warning(f"Surya engine failed to initialize: {e}")
```

- [ ] **Step 4: Update all routing rules — Surya primary for all regions**

Update `_initialize_routing_rules()` to make Surya primary for every region type. Replace TrOCR as primary for HANDWRITING and SIGNATURE. Remove PaddleOCR from fallback chains.

Each `RoutingDecision` should follow:
- Primary: `OCREngineType.SURYA`
- Fallbacks: `[OCREngineType.TESSERACT, OCREngineType.EASYOCR]` (varies by region)
- Use thresholds from spec routing table

- [ ] **Step 5: Add Surya branch to _process_with_engine()**

Add handling for `OCREngineType.SURYA` in the `_process_with_engine()` method (~line 547):
```python
elif engine_type == OCREngineType.SURYA:
    engine = self.engines[OCREngineType.SURYA]
    return engine.recognize_text(
        region,
        region_bbox=bbox if bbox != (0, 0, 0, 0) else None,
        detect_layout=(region_type in [RegionType.TABLE_CELL, RegionType.PARAGRAPH]),
    )
```

- [ ] **Step 6: Remove TrOCR handwriting override logic**

Remove the TrOCR-specific handwriting detection override (~lines 376-378).

- [ ] **Step 7: Commit**

```bash
git add src/pyt/core/engines/engine_router.py
git commit -m "feat: update engine router — Surya primary, remove TrOCR routing"
```

---

### Task 6: Update engine_adapter.py

**Files:**
- Modify: `src/pyt/module/engine_adapter.py`

- [ ] **Step 1: Read the file**

Read `src/pyt/module/engine_adapter.py` to see current structure.

- [ ] **Step 2: Remove adapt_trocr_config method**

Delete the `adapt_trocr_config()` method (~lines 127-163).

- [ ] **Step 3: Add adapt_surya_config method**

Add after the existing adapt methods:
```python
def adapt_surya_config(self, raw_config: Dict[str, Any]) -> Tuple[Optional[Tuple[int, int, int, int]], bool, bool]:
    """Adapt raw config to Surya engine parameters.

    Returns:
        (region_bbox, detect_layout, reading_order)
    """
    region_bbox = raw_config.get("region_bbox")
    detect_layout = raw_config.get("detect_layout", False)
    reading_order = raw_config.get("reading_order", False)
    return region_bbox, detect_layout, reading_order
```

- [ ] **Step 4: Update call_engine_with_adapted_config — replace TrOCR branch with Surya**

Replace the TrOCR branch (~lines 228-233) with:
```python
elif engine_name.lower() == "surya":
    region_bbox, detect_layout, reading_order = self.adapt_surya_config(raw_config)
    result = engine_module.recognize_text(
        image, region_bbox=region_bbox,
        detect_layout=detect_layout, reading_order=reading_order,
    )
```

- [ ] **Step 5: Update _convert_result_to_dict — replace TrOCR conversion with Surya**

Replace TrOCR result conversion (~lines 294-306) with:
```python
elif engine_name.lower() == "surya":
    return {
        "text": ocr_result.text,
        "confidence": ocr_result.confidence,
        "processing_time": ocr_result.processing_time,
        "line_bboxes": ocr_result.line_bboxes,
        "layout_info": ocr_result.layout_info,
        "metadata": ocr_result.metadata,
    }
```

- [ ] **Step 6: Commit**

```bash
git add src/pyt/module/engine_adapter.py
git commit -m "feat: update engine adapter for Surya, remove TrOCR adapter"
```

---

### Task 7: Update region_based_ocr.py

**Files:**
- Modify: `src/pyt/core/engines/region_based_ocr.py`

- [ ] **Step 1: Read the file**

Read `src/pyt/core/engines/region_based_ocr.py`.

- [ ] **Step 2: Add Surya import alongside Tesseract**

Add after the TesseractEngine import:
```python
from .surya_engine import SuryaEngine
```

- [ ] **Step 3: Update to use Surya as primary, Tesseract as fallback**

In the class constructor or processing method, instantiate SuryaEngine as primary and fall back to TesseractEngine on failure. Follow the existing pattern of try/except for graceful degradation.

- [ ] **Step 4: Commit**

```bash
git add src/pyt/core/engines/region_based_ocr.py
git commit -m "feat: add Surya as primary engine in region-based OCR"
```

---

## Chunk 3: Orchestrator Updates

### Task 8: Update orchestrator cascade tiers

**Files:**
- Modify: `src/pyt/core/orchestrator/main_orchestrator.py`

- [ ] **Step 1: Read the file**

Read `src/pyt/core/orchestrator/main_orchestrator.py`, focus on cascade tier definitions and TrOCR references (~lines 591-595).

- [ ] **Step 2: Remove TrOCR engine fallback instantiation**

Remove TrOCR instantiation block (~lines 591-595).

- [ ] **Step 3: Update cascade tiers**

Update the tier engine lists:
- Tier 1 (primary): `["surya"]`
- Tier 2 (secondary): `["tesseract"]`
- Tier 3 (tertiary): `["easyocr"]`

Remove PaddleOCR from any tier.

- [ ] **Step 4: Commit**

```bash
git add src/pyt/core/orchestrator/main_orchestrator.py
git commit -m "feat: update orchestrator cascade — Surya tier 1, Tesseract tier 2, EasyOCR tier 3"
```

---

### Task 9: Update engine_selector.py

**Files:**
- Modify: `src/pyt/core/orchestrator/engine_selector.py`

- [ ] **Step 1: Read the file**

Read `src/pyt/core/orchestrator/engine_selector.py`.

- [ ] **Step 2: Delete _customize_trocr_config method**

Delete `_customize_trocr_config()` (~lines 635-645) and the call to it (~lines 296-297).

- [ ] **Step 3: Replace TrOCR timeout and confidence with Surya**

Replace:
- `OCREngineType.TROCR: 60.0` → `OCREngineType.SURYA: 45.0` (timeout, ~line 419)
- `OCREngineType.TROCR: 0.88` → `OCREngineType.SURYA: 0.92` (confidence weight, ~line 442)

- [ ] **Step 4: Replace TrOCR handwriting selection with Surya**

Update handwriting ratio check (~line 453) to use `OCREngineType.SURYA` instead of `OCREngineType.TROCR`.

- [ ] **Step 5: Update engine config dictionaries**

Replace all TrOCR configuration entries (~lines 776, 801, 833-834) with Surya equivalents.

- [ ] **Step 6: Commit**

```bash
git add src/pyt/core/orchestrator/engine_selector.py
git commit -m "feat: update engine selector for Surya, remove TrOCR selection logic"
```

---

### Task 10: Update remaining orchestrator module files

**Files:**
- Modify: `src/pyt/module/orchestrator_config.py`
- Modify: `src/pyt/module/confidence_selector.py`
- Modify: `src/pyt/module/consensus_builder.py`
- Modify: `src/pyt/module/fallback_manager.py`
- Modify: `src/pyt/module/parallel_processor.py`
- Modify: `src/pyt/module/test_orchestrator.py`
- Modify: `src/pyt/core/orchestrator/document_profiler.py`
- Modify: `src/pyt/module/document_profiler/analyzers/processing_analyzer.py`
- Modify: `src/pyt/shared/medical_utils.py`

For each file, the change is the same pattern: replace `trocr`/`TrOCR`/`TROCR` references with `surya`/`Surya`/`SURYA`.

- [ ] **Step 1: orchestrator_config.py — replace TrOCR EngineConfig with Surya**

Replace the TrOCR EngineConfig definition (~lines 192-196) with Surya config. Replace all TrOCR references in routing configs (~lines 215, 226, 240, 251, 266, 277) with Surya.

- [ ] **Step 2: confidence_selector.py — replace TrOCR**

Replace TrOCR in engines list (~line 601) and ConfidenceScore (~lines 634-635) with Surya.

- [ ] **Step 3: consensus_builder.py — replace TrOCR**

Replace TrOCR confidence weight (~line 140) and mock engine definition (~lines 950-951) with Surya.

- [ ] **Step 4: fallback_manager.py — replace TrOCR**

Replace TrOCR condition checks (~lines 763, 773) and batch_size config (~line 836) with Surya.

- [ ] **Step 5: parallel_processor.py — replace TrOCR**

Replace mock TrOCR engine (~line 661) and engines list (~line 680) with Surya.

- [ ] **Step 6: test_orchestrator.py — replace TrOCR**

Replace TrOCR in mock profile engines list (~line 117) with Surya.

- [ ] **Step 7: document_profiler.py — replace TrOCR**

Replace `primary_engine = "trocr"` (~line 547) with `"surya"`. Replace TrOCR as secondary engine (~lines 560-561) with Surya.

- [ ] **Step 8: processing_analyzer.py — replace TrOCR**

Replace TrOCR in timing configs (~line 95), engine check (~line 198), and processing time constant (~line 304) with Surya.

- [ ] **Step 9: medical_utils.py — update comment**

Replace comment reference `core/engines/trocr_engine.py::_apply_medical_postprocessing()` (~line 95) with reference to `core/engines/surya_engine.py`.

- [ ] **Step 10: Commit**

```bash
git add src/pyt/module/orchestrator_config.py src/pyt/module/confidence_selector.py \
  src/pyt/module/consensus_builder.py src/pyt/module/fallback_manager.py \
  src/pyt/module/parallel_processor.py src/pyt/module/test_orchestrator.py \
  src/pyt/core/orchestrator/document_profiler.py \
  src/pyt/module/document_profiler/analyzers/processing_analyzer.py \
  src/pyt/shared/medical_utils.py
git commit -m "refactor: replace all TrOCR references with Surya across orchestrator modules"
```

---

## Chunk 3b: Delete TrOCR Engine

### Task 11: Delete trocr_engine.py

**Files:**
- Delete: `src/pyt/core/engines/trocr_engine.py`

- [ ] **Step 1: Verify no remaining imports**

Run: `grep -r "trocr_engine" src/ api/ --include="*.py"`
Expected: No results (all imports already replaced in previous tasks)

- [ ] **Step 2: Delete the file**

Run: `rm src/pyt/core/engines/trocr_engine.py`

- [ ] **Step 3: Commit**

```bash
git add -A src/pyt/core/engines/trocr_engine.py
git commit -m "refactor: delete TrOCR engine — replaced by Surya"
```

---

## Chunk 4: Remove Textract

### Task 12: Remove Textract from unified_api.py

**Files:**
- Modify: `api/unified_api.py`

- [ ] **Step 1: Read the Textract-related sections**

Read `api/unified_api.py` lines 89-97 (availability check), 499-513 (get_textract_client), 570-615 (perform_ocr_textract), 619-698 (fallback/routing logic).

- [ ] **Step 2: Remove Textract availability check and global client**

Remove `TEXTRACT_AVAILABLE` flag and `_textract_client` global (~lines 89-97). Keep boto3 imports (needed for Bedrock on ~line 853).

- [ ] **Step 3: Remove get_textract_client() function**

Delete `get_textract_client()` (~lines 499-513).

- [ ] **Step 4: Remove perform_ocr_textract() function**

Delete `perform_ocr_textract()` (~lines 570-615).

- [ ] **Step 5: Add Surya to OCR flow**

Add `SURYA_AVAILABLE` flag:
```python
try:
    from pyt.core.engines.surya_engine import SuryaEngine
    SURYA_AVAILABLE = True
except ImportError:
    SURYA_AVAILABLE = False
```

Replace the Textract fallback/routing logic (~lines 619-698) with Surya as primary:
```
Surya -> Tesseract -> EasyOCR
```

- [ ] **Step 6: Update health endpoint**

Replace Textract status in health check with Surya availability.

- [ ] **Step 7: Update API description strings**

Replace "Textract" mentions in description strings (~lines 431, 1547, 1610, 1630, 1639, 1646, 1801) with "Surya".

- [ ] **Step 8: Commit**

```bash
git add api/unified_api.py
git commit -m "feat: replace Textract with Surya in unified API"
```

---

### Task 13: Remove Textract from ocr_service.py

**Files:**
- Modify: `api/services/ocr_service.py`

- [ ] **Step 1: Read the Textract-related sections**

Read `api/services/ocr_service.py` — focus on Textract references (lines 9, 49-57, 73, 94, 110, 135-144, 207-241, 278, 301-304, 329-335, 454-469, 483-484, 489, 503, 512, 560).

- [ ] **Step 2: Remove Textract client, functions, and routing**

- Remove `TEXTRACT_AVAILABLE` check and global client (~lines 49-57)
- Remove `get_textract_client()` (~lines 135-144)
- Remove `perform_ocr_textract()` (~lines 207-241)
- Remove Textract fallback/routing logic (~lines 278, 301-304, 329-335)
- Remove Textract health check (~lines 454-469)
- Update response model — remove `textract_available` field (~line 94)
- Update description strings to mention Surya instead of Textract

- [ ] **Step 3: Add Surya as primary OCR path**

Follow same pattern as unified_api.py: Surya → Tesseract → EasyOCR.

- [ ] **Step 4: Commit**

```bash
git add api/services/ocr_service.py
git commit -m "feat: replace Textract with Surya in OCR service"
```

---

### Task 14: Remove Textract from app.py and Streamlit

**Files:**
- Modify: `app.py`
- Modify: `enabler/streamlit/streamlit_app.py`

- [ ] **Step 1: Read Textract sections in app.py**

Read `app.py` — focus on lines 78, 125-137 (get_textract_client), 140-176 (perform_ocr_textract), 185-260 (usage logic), 1468, 1722 (help strings), 1779-1784 (status check).

- [ ] **Step 2: Remove Textract from app.py**

- Remove `_textract_client` global (~line 78)
- Remove `get_textract_client()` (~lines 125-137)
- Remove `perform_ocr_textract()` (~lines 140-176)
- Remove Textract conditional usage (~lines 255-260)
- Update UI help strings (~lines 1468, 1722) — replace "Textract" with "Surya"
- Remove Textract health/status check UI (~lines 1779-1784)
- Keep boto3 imports for Bedrock (~line 95)

- [ ] **Step 3: Update streamlit_app.py UI strings**

Replace TrOCR mentions in UI strings:
- Line 218: Replace "Multi-Engine (Tesseract, EasyOCR, PaddleOCR, TrOCR)" with "Multi-Engine (Surya, Tesseract, EasyOCR)"
- Line 283: Replace "Tesseract, EasyOCR, PaddleOCR, TrOCR integration" with "Surya, Tesseract, EasyOCR integration"

- [ ] **Step 4: Commit**

```bash
git add app.py enabler/streamlit/streamlit_app.py
git commit -m "refactor: remove Textract from app and Streamlit, update UI strings for Surya"
```

---

## Chunk 5: Final Cleanup + Verification

### Task 15: Verify no stale TrOCR or Textract references remain

- [ ] **Step 1: Grep for TrOCR**

Run: `grep -ri "trocr" src/ api/ app.py enabler/ --include="*.py" -l`
Expected: No results

- [ ] **Step 2: Grep for Textract**

Run: `grep -ri "textract" src/ api/ app.py enabler/ --include="*.py" -l`
Expected: No results (or only in non-code files like comments about the project name)

- [ ] **Step 3: Grep for _textract_client**

Run: `grep -r "_textract_client" . --include="*.py"`
Expected: No results

- [ ] **Step 4: Fix any remaining references found**

If any stale references are found, update them to use Surya or remove them.

- [ ] **Step 5: Commit any fixes**

```bash
git add -A
git commit -m "refactor: clean up remaining TrOCR and Textract references"
```

---

### Task 16: Update documentation and Dockerfile

**Files:**
- Modify: `CLAUDE.md`
- Modify: `Dockerfile`

- [ ] **Step 1: Update CLAUDE.md**

Update the architecture diagram, engine descriptions, and documentation to reflect:
- Surya as primary OCR engine
- Removal of TrOCR and Textract
- New cascade: Surya → Tesseract → EasyOCR
- PaddleOCR code present but inactive

Key sections to update:
- Architecture diagram (replace Textract with Surya)
- Processing Pipeline description
- OCR Engine Selection (Auto Mode) section
- Key Technical Details
- Development Guidelines

- [ ] **Step 2: Update Dockerfile**

Read `Dockerfile`. Remove Textract comment (~line 2). Add `pip install surya-ocr torch easyocr` if not covered by requirements install step.

- [ ] **Step 3: Commit**

```bash
git add CLAUDE.md Dockerfile
git commit -m "docs: update CLAUDE.md and Dockerfile for Surya integration"
```

---

### Task 17: Run full test suite and verify

- [ ] **Step 1: Run device config tests**

Run: `python -m pytest src/pyt/test/test_device_config.py -v`
Expected: All PASS

- [ ] **Step 2: Run surya engine tests**

Run: `python -m pytest src/pyt/test/test_surya_engine.py -v`
Expected: All PASS

- [ ] **Step 3: Run existing test files**

Run: `python -m pytest src/pyt/test/ -v --timeout=60`
Expected: Tests pass (some may need updates if they reference TrOCR)

- [ ] **Step 4: Verify imports work**

Run:
```python
python -c "
from pyt.core.engines.surya_engine import SuryaEngine
from pyt.core.engines.device_config import get_device_config
from src.pyt.core.engines.engine_router import OCREngineType
print('SURYA' in [e.name for e in OCREngineType])
print('TROCR' not in [e.name for e in OCREngineType])
print('All imports OK')
"
```
Expected:
```
True
True
All imports OK
```

- [ ] **Step 5: Test health endpoint**

Run:
```bash
python -m uvicorn api.unified_api:app --host 0.0.0.0 --port 8000 &
sleep 5
curl http://localhost:8000/health
kill %1
```
Expected: Health response shows Surya available, no Textract reference.

- [ ] **Step 6: Final commit**

```bash
git add -A
git commit -m "test: verify Surya integration — all tests pass"
```

---

## Task Summary

| Task | Description | Files | Est. |
|------|------------|-------|------|
| 1 | Install dependencies | requirements.ocr.txt | 3 min |
| 2 | Create device_config.py (TDD) | device_config.py, test | 5 min |
| 3 | Create surya_engine.py (TDD) | surya_engine.py, test | 10 min |
| 4 | Add SURYA to enums | 3 enum files | 3 min |
| 5 | Update engine router | engine_router.py | 10 min |
| 6 | Update engine adapter | engine_adapter.py | 5 min |
| 7 | Update region_based_ocr | region_based_ocr.py | 3 min |
| 8 | Update orchestrator cascade | main_orchestrator.py | 5 min |
| 9 | Update engine selector | engine_selector.py | 5 min |
| 10 | Update module files (9 files) | orchestrator modules | 10 min |
| 11 | Delete trocr_engine.py | trocr_engine.py | 2 min |
| 12 | Remove Textract from unified API | unified_api.py | 10 min |
| 13 | Remove Textract from OCR service | ocr_service.py | 5 min |
| 14 | Remove Textract from app/Streamlit | app.py, streamlit_app.py | 5 min |
| 15 | Verify no stale references | grep sweep | 3 min |
| 16 | Update documentation | CLAUDE.md | 5 min |
| 17 | Full test suite verification | all tests | 5 min |
