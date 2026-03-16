# Local VLM Adapter Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace EasyOCR with a pluggable local VLM adapter (starting with LightOnOCR-2-1B) as the final OCR cascade fallback.

**Architecture:** Abstract `LocalOCRAdapter` base class with a registry pattern. Adapters are configured via YAML — swap model by changing config. Cascade: Surya → Tesseract → Local VLM. Lazy model loading (loads on first fallback hit, not at startup).

**Tech Stack:** Python 3.12, PyTorch (MPS/CUDA/CPU), HuggingFace transformers >= 5.0, LightOnOCR-2-1B, FastAPI, pytest

**Spec:** `docs/superpowers/specs/2026-03-13-local-vlm-adapter-design.md`

**Important:** NO git operations in this plan. The user controls their own version history.

---

## File Structure

| File | Action | Responsibility |
|------|--------|---------------|
| `src/ocr_service/core/engines/local_vlm/__init__.py` | CREATE | Package exports: `LocalOCRAdapter`, `get_adapter`, `register_adapter` |
| `src/ocr_service/core/engines/local_vlm/adapter.py` | CREATE | `LocalOCRAdapter` ABC with `load_model()`, `recognize_page()`, `unload()`, `is_loaded()` |
| `src/ocr_service/core/engines/local_vlm/registry.py` | CREATE | Adapter name → class mapping: `register_adapter()`, `get_adapter()` |
| `src/ocr_service/core/engines/local_vlm/lightonocr_adapter.py` | CREATE | `LightOnOCRAdapter` implementation wrapping `lightonai/LightOnOCR-2-1B` |
| `src/ocr_service/core/engines/__init__.py` | MODIFY | Add `LOCAL_VLM = "local_vlm"` to `OCREngineType` enum |
| `src/ocr_service/core/config/pipeline_config.py` | MODIFY | Add `LocalVLMConfig` dataclass, update `EnginesConfig`, `_parse()`, `_validate()`, `get_enabled_engines()` |
| `config/engine_config.yaml` | MODIFY | Add `local_vlm` section under `engines` |
| `src/ocr_service/api/services/ocr_service.py` | MODIFY | Remove EasyOCR, add local VLM as final cascade fallback |
| `pyproject.toml` | MODIFY | Add `lightonocr` optional dep group, update `all` group |
| `tests/test_local_vlm_adapter.py` | CREATE | Tests for adapter ABC, registry, LightOnOCR adapter |
| `tests/test_local_vlm_cascade.py` | CREATE | Tests for cascade integration in ocr_service.py |

---

## Chunk 1: Core Adapter Infrastructure

### Task 1: LocalOCRAdapter ABC

**Files:**
- Create: `src/ocr_service/core/engines/local_vlm/__init__.py`
- Create: `src/ocr_service/core/engines/local_vlm/adapter.py`
- Test: `tests/test_local_vlm_adapter.py`

- [ ] **Step 1: Write the failing tests for LocalOCRAdapter ABC**

Create `tests/test_local_vlm_adapter.py`:

```python
"""Tests for the local VLM adapter infrastructure."""
import sys
from pathlib import Path
import pytest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestLocalOCRAdapterABC:
    """Test the abstract base class contract."""

    def test_cannot_instantiate_abc(self):
        """LocalOCRAdapter is abstract — cannot be instantiated directly."""
        from ocr_service.core.engines.local_vlm.adapter import LocalOCRAdapter
        with pytest.raises(TypeError, match="abstract"):
            LocalOCRAdapter()

    def test_concrete_subclass_must_implement_all_methods(self):
        """A subclass that misses any method cannot be instantiated."""
        from ocr_service.core.engines.local_vlm.adapter import LocalOCRAdapter

        class PartialAdapter(LocalOCRAdapter):
            def load_model(self, device, dtype):
                pass
            # Missing: recognize_page, unload, is_loaded

        with pytest.raises(TypeError, match="abstract"):
            PartialAdapter()

    def test_concrete_subclass_can_be_instantiated(self):
        """A complete subclass can be instantiated."""
        from ocr_service.core.engines.local_vlm.adapter import LocalOCRAdapter
        import torch

        class FakeAdapter(LocalOCRAdapter):
            def load_model(self, device: str, dtype: torch.dtype) -> None:
                self._loaded = True

            def recognize_page(self, image: np.ndarray) -> tuple[str, float]:
                return "hello", 85.0

            def unload(self) -> None:
                self._loaded = False

            def is_loaded(self) -> bool:
                return getattr(self, "_loaded", False)

        adapter = FakeAdapter()
        assert not adapter.is_loaded()
        adapter.load_model("cpu", torch.float32)
        assert adapter.is_loaded()
        text, conf = adapter.recognize_page(np.zeros((100, 100, 3), dtype=np.uint8))
        assert text == "hello"
        assert conf == 85.0
        adapter.unload()
        assert not adapter.is_loaded()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestLocalOCRAdapterABC -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ocr_service.core.engines.local_vlm'`

- [ ] **Step 3: Create the adapter ABC**

Create `src/ocr_service/core/engines/local_vlm/adapter.py`:

```python
"""Abstract base class for local VLM-based OCR adapters."""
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

Create `src/ocr_service/core/engines/local_vlm/__init__.py`:

```python
"""Local VLM adapter package for pluggable OCR models."""
from .adapter import LocalOCRAdapter

__all__ = ["LocalOCRAdapter"]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestLocalOCRAdapterABC -v`
Expected: 3 passed

---

### Task 2: Adapter Registry

**Files:**
- Create: `src/ocr_service/core/engines/local_vlm/registry.py`
- Modify: `src/ocr_service/core/engines/local_vlm/__init__.py`
- Test: `tests/test_local_vlm_adapter.py`

- [ ] **Step 1: Write the failing tests for registry**

Append to `tests/test_local_vlm_adapter.py`:

```python
class TestAdapterRegistry:
    """Test the adapter registry (name → class mapping)."""

    def test_register_and_retrieve_adapter(self):
        """Register an adapter class and retrieve it by name."""
        from ocr_service.core.engines.local_vlm.registry import register_adapter, get_adapter, _ADAPTER_REGISTRY
        from ocr_service.core.engines.local_vlm.adapter import LocalOCRAdapter
        import torch

        class DummyAdapter(LocalOCRAdapter):
            def load_model(self, device: str, dtype: torch.dtype) -> None: pass
            def recognize_page(self, image: np.ndarray) -> tuple[str, float]: return "", 0.0
            def unload(self) -> None: pass
            def is_loaded(self) -> bool: return False

        register_adapter("dummy_test", DummyAdapter)
        try:
            retrieved = get_adapter("dummy_test")
            assert retrieved is DummyAdapter
        finally:
            _ADAPTER_REGISTRY.pop("dummy_test", None)

    def test_get_unknown_adapter_raises(self):
        """Requesting an unknown adapter raises KeyError."""
        from ocr_service.core.engines.local_vlm.registry import get_adapter
        with pytest.raises(KeyError, match="Unknown local VLM adapter"):
            get_adapter("nonexistent_adapter_xyz")

    def test_registry_lists_available(self):
        """KeyError message includes list of available adapters."""
        from ocr_service.core.engines.local_vlm.registry import get_adapter
        with pytest.raises(KeyError) as exc_info:
            get_adapter("nonexistent_adapter_xyz")
        assert "Available:" in str(exc_info.value)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestAdapterRegistry -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ocr_service.core.engines.local_vlm.registry'`

- [ ] **Step 3: Create the registry module**

Create `src/ocr_service/core/engines/local_vlm/registry.py`:

```python
"""Registry mapping adapter names to their classes."""
from .adapter import LocalOCRAdapter

_ADAPTER_REGISTRY: dict[str, type[LocalOCRAdapter]] = {}


def register_adapter(name: str, cls: type[LocalOCRAdapter]) -> None:
    """Register a local OCR adapter class under a name."""
    _ADAPTER_REGISTRY[name] = cls


def get_adapter(name: str) -> type[LocalOCRAdapter]:
    """Look up a registered adapter class by name."""
    if name not in _ADAPTER_REGISTRY:
        raise KeyError(f"Unknown local VLM adapter: {name!r}. Available: {list(_ADAPTER_REGISTRY.keys())}")
    return _ADAPTER_REGISTRY[name]
```

Update `src/ocr_service/core/engines/local_vlm/__init__.py`:

```python
"""Local VLM adapter package for pluggable OCR models."""
from .adapter import LocalOCRAdapter
from .registry import register_adapter, get_adapter

# Import built-in adapters to trigger auto-registration.
# This ensures `get_adapter("lightonocr")` works whenever the package is imported.
from . import lightonocr_adapter as _  # noqa: F401

__all__ = ["LocalOCRAdapter", "register_adapter", "get_adapter"]
```

**Note:** The `lightonocr_adapter` import is deferred to Task 3 (it doesn't exist yet). In Task 2, temporarily use:

```python
"""Local VLM adapter package for pluggable OCR models."""
from .adapter import LocalOCRAdapter
from .registry import register_adapter, get_adapter

__all__ = ["LocalOCRAdapter", "register_adapter", "get_adapter"]
```

Then in Task 3 Step 3, after creating `lightonocr_adapter.py`, update `__init__.py` to the final version with the import.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestAdapterRegistry -v`
Expected: 3 passed

---

### Task 3: LightOnOCR Adapter

**Files:**
- Create: `src/ocr_service/core/engines/local_vlm/lightonocr_adapter.py`
- Modify: `src/ocr_service/core/engines/local_vlm/registry.py`
- Test: `tests/test_local_vlm_adapter.py`

- [ ] **Step 1: Write the failing tests for LightOnOCRAdapter**

Append to `tests/test_local_vlm_adapter.py`:

```python
from unittest.mock import patch, MagicMock


class TestLightOnOCRAdapter:
    """Test LightOnOCRAdapter with mocked transformers."""

    def test_init_sets_attributes(self):
        """Constructor stores model name and max_tokens."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B", max_tokens=512)
        assert adapter._model_name == "lightonai/LightOnOCR-2-1B"
        assert adapter._max_tokens == 512
        assert not adapter.is_loaded()

    def test_load_model_initializes(self):
        """load_model() creates model and processor."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        import torch

        mock_model_cls = MagicMock()
        mock_model_instance = MagicMock()
        mock_model_cls.from_pretrained.return_value = mock_model_instance
        mock_model_instance.to.return_value = mock_model_instance

        mock_proc_cls = MagicMock()
        mock_proc_instance = MagicMock()
        mock_proc_cls.from_pretrained.return_value = mock_proc_instance

        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B")

        with patch.dict("sys.modules", {"transformers": MagicMock()}):
            with patch(
                "ocr_service.core.engines.local_vlm.lightonocr_adapter._import_transformers",
                return_value=(mock_model_cls, mock_proc_cls),
            ):
                adapter.load_model("cpu", torch.float32)

        assert adapter.is_loaded()
        mock_model_cls.from_pretrained.assert_called_once_with(
            "lightonai/LightOnOCR-2-1B", torch_dtype=torch.float32
        )
        mock_model_instance.to.assert_called_once_with("cpu")
        mock_proc_cls.from_pretrained.assert_called_once_with("lightonai/LightOnOCR-2-1B")

    def test_recognize_page_without_load_raises(self):
        """recognize_page() before load_model() raises RuntimeError."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B")
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with pytest.raises(RuntimeError, match="Model not loaded"):
            adapter.recognize_page(image)

    def test_recognize_page_returns_text_and_confidence(self):
        """recognize_page() returns (text, confidence) tuple."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        import torch

        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B", max_tokens=100)

        # Set up mocked internal state
        mock_processor = MagicMock()
        mock_model = MagicMock()

        # Simulate apply_chat_template returning dict with input_ids
        fake_input_ids = torch.zeros((1, 10), dtype=torch.long)
        mock_processor.apply_chat_template.return_value = {
            "input_ids": fake_input_ids,
            "attention_mask": torch.ones((1, 10), dtype=torch.long),
        }

        # Simulate model.generate returning output tensor
        mock_model.generate.return_value = torch.zeros((1, 30), dtype=torch.long)

        # Simulate processor.decode returning text
        mock_processor.decode.return_value = "Patient Name: John Doe Age: 45 Diagnosis: Hypertension Treatment: Amlodipine 5mg daily"

        adapter._model = mock_model
        adapter._processor = mock_processor
        adapter._device = "cpu"
        adapter._dtype = torch.float32

        image = np.zeros((200, 300, 3), dtype=np.uint8)
        text, confidence = adapter.recognize_page(image)

        assert "Patient Name" in text
        assert isinstance(confidence, float)
        assert 0.0 <= confidence <= 100.0

        # Verify the chat template uses "url" key (not "image") per HF convention
        call_args = mock_processor.apply_chat_template.call_args
        conversation = call_args[0][0]  # first positional arg
        content = conversation[0]["content"][0]
        assert content["type"] == "image"
        assert "url" in content, "Chat template must use 'url' key for PIL images, not 'image'"

    def test_unload_releases_resources(self):
        """unload() sets model and processor to None."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        adapter = LightOnOCRAdapter("lightonai/LightOnOCR-2-1B")

        adapter._model = MagicMock()
        adapter._processor = MagicMock()

        assert adapter.is_loaded()
        adapter.unload()
        assert not adapter.is_loaded()
        assert adapter._model is None
        assert adapter._processor is None

    def test_confidence_heuristic_low_word_count(self):
        """Short text gets low confidence score."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        import torch

        adapter = LightOnOCRAdapter("test-model")
        mock_processor = MagicMock()
        mock_model = MagicMock()

        fake_input_ids = torch.zeros((1, 5), dtype=torch.long)
        mock_processor.apply_chat_template.return_value = {
            "input_ids": fake_input_ids,
        }
        mock_model.generate.return_value = torch.zeros((1, 15), dtype=torch.long)
        mock_processor.decode.return_value = "hello world"  # 2 words — below threshold

        adapter._model = mock_model
        adapter._processor = mock_processor
        adapter._device = "cpu"
        adapter._dtype = torch.float32

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        _, confidence = adapter.recognize_page(image)
        assert confidence == 30.0  # Below 5 words → 30.0

    def test_confidence_heuristic_high_word_count(self):
        """Long text gets confidence capped at 85."""
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        import torch

        adapter = LightOnOCRAdapter("test-model")
        mock_processor = MagicMock()
        mock_model = MagicMock()

        fake_input_ids = torch.zeros((1, 5), dtype=torch.long)
        mock_processor.apply_chat_template.return_value = {
            "input_ids": fake_input_ids,
        }
        mock_model.generate.return_value = torch.zeros((1, 100), dtype=torch.long)
        # 50 words
        mock_processor.decode.return_value = " ".join(["word"] * 50)

        adapter._model = mock_model
        adapter._processor = mock_processor
        adapter._device = "cpu"
        adapter._dtype = torch.float32

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        _, confidence = adapter.recognize_page(image)
        assert confidence == 85.0  # Capped at 85.0

    def test_lightonocr_registered_in_registry(self):
        """LightOnOCR adapter is auto-registered as 'lightonocr'."""
        from ocr_service.core.engines.local_vlm.registry import get_adapter
        from ocr_service.core.engines.local_vlm.lightonocr_adapter import LightOnOCRAdapter
        cls = get_adapter("lightonocr")
        assert cls is LightOnOCRAdapter
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestLightOnOCRAdapter -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'ocr_service.core.engines.local_vlm.lightonocr_adapter'`

- [ ] **Step 3: Create the LightOnOCR adapter**

Create `src/ocr_service/core/engines/local_vlm/lightonocr_adapter.py`:

```python
"""LightOnOCR adapter — wraps lightonai/LightOnOCR-2-1B for full-page OCR."""
import cv2
import numpy as np
import torch
from PIL import Image

from .adapter import LocalOCRAdapter
from .registry import register_adapter


def _import_transformers():
    """Import transformers classes. Separated for testability."""
    from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
    return LightOnOcrForConditionalGeneration, LightOnOcrProcessor


class LightOnOCRAdapter(LocalOCRAdapter):
    """Adapter for LightOn's LightOnOCR-2-1B VLM."""

    def __init__(self, model_name: str, max_tokens: int = 1024):
        self._model_name = model_name
        self._max_tokens = max_tokens
        self._model = None
        self._processor = None
        self._device: str = "cpu"
        self._dtype: torch.dtype = torch.float32

    def load_model(self, device: str, dtype: torch.dtype) -> None:
        ModelCls, ProcessorCls = _import_transformers()
        self._device = device
        self._dtype = dtype
        self._model = ModelCls.from_pretrained(
            self._model_name, torch_dtype=dtype
        ).to(device)
        self._processor = ProcessorCls.from_pretrained(self._model_name)

    def recognize_page(self, image: np.ndarray) -> tuple[str, float]:
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Convert BGR numpy → PIL RGB
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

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


# Auto-register
register_adapter("lightonocr", LightOnOCRAdapter)
```

- [ ] **Step 4: Update `__init__.py` to import lightonocr_adapter for auto-registration**

Update `src/ocr_service/core/engines/local_vlm/__init__.py` to its final form:

```python
"""Local VLM adapter package for pluggable OCR models."""
from .adapter import LocalOCRAdapter
from .registry import register_adapter, get_adapter

# Import built-in adapters to trigger auto-registration.
# This ensures `get_adapter("lightonocr")` works whenever the package is imported.
from . import lightonocr_adapter as _  # noqa: F401

__all__ = ["LocalOCRAdapter", "register_adapter", "get_adapter"]
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestLightOnOCRAdapter -v`
Expected: 8 passed

- [ ] **Step 6: Run all adapter tests together**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py -v`
Expected: 14 passed (3 ABC + 3 registry + 8 LightOnOCR)

---

## Chunk 2: Configuration & Engine Type

### Task 4: Add LOCAL_VLM to OCREngineType Enum

**Files:**
- Modify: `src/ocr_service/core/engines/__init__.py`
- Test: `tests/test_engine_types.py` (existing — verify it still passes, no new tests needed since enum test exists)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_local_vlm_adapter.py`:

```python
class TestOCREngineTypeEnum:
    """Test LOCAL_VLM enum value."""

    def test_local_vlm_in_engine_types(self):
        from ocr_service.core.engines import OCREngineType
        assert OCREngineType.LOCAL_VLM.value == "local_vlm"

    def test_existing_types_unchanged(self):
        from ocr_service.core.engines import OCREngineType
        assert OCREngineType.SURYA.value == "surya"
        assert OCREngineType.TESSERACT.value == "tesseract"
        assert OCREngineType.EASYOCR.value == "easyocr"
        assert OCREngineType.PYMUPDF.value == "pymupdf"
        assert OCREngineType.VLM.value == "vlm"
        assert OCREngineType.PADDLE.value == "paddle"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestOCREngineTypeEnum::test_local_vlm_in_engine_types -v`
Expected: FAIL with `AttributeError: LOCAL_VLM`

- [ ] **Step 3: Add LOCAL_VLM to the enum**

In `src/ocr_service/core/engines/__init__.py`, add after line 15 (`PADDLE = "paddle"`):

```python
    LOCAL_VLM = "local_vlm"
```

The full file becomes:

```python
"""
OCR Engines module for healthcare document processing.
Provides multiple OCR engines with medical optimizations and intelligent routing.
"""

from enum import Enum


class OCREngineType(Enum):
    """Supported OCR engine types (single source of truth)."""
    SURYA = "surya"
    TESSERACT = "tesseract"
    EASYOCR = "easyocr"
    PYMUPDF = "pymupdf"
    VLM = "vlm"
    PADDLE = "paddle"
    LOCAL_VLM = "local_vlm"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestOCREngineTypeEnum -v`
Expected: 2 passed

- [ ] **Step 5: Update existing test to include local_vlm**

In `tests/test_engine_types.py`, line 21, update the expected set:

```python
    expected = {"surya", "tesseract", "easyocr", "pymupdf", "vlm", "paddle", "local_vlm"}
```

- [ ] **Step 6: Verify existing engine type tests pass**

Run: `.venv/bin/python -m pytest tests/test_engine_types.py -v`
Expected: All 4 tests pass

---

### Task 5: LocalVLMConfig in PipelineConfig

**Files:**
- Modify: `src/ocr_service/core/config/pipeline_config.py`
- Modify: `config/engine_config.yaml`
- Test: `tests/test_local_vlm_adapter.py` (append) + verify existing `tests/test_pipeline_config.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_local_vlm_adapter.py`:

```python
import tempfile


class TestLocalVLMConfig:
    """Test LocalVLMConfig dataclass and pipeline integration."""

    def test_local_vlm_config_defaults(self):
        """LocalVLMConfig has sensible defaults."""
        from ocr_service.core.config.pipeline_config import LocalVLMConfig
        cfg = LocalVLMConfig()
        assert cfg.enabled is False
        assert cfg.adapter == "lightonocr"
        assert cfg.model == "lightonai/LightOnOCR-2-1B"
        assert cfg.max_tokens == 1024
        assert cfg.device == "auto"

    def test_engines_config_has_local_vlm(self):
        """EnginesConfig includes local_vlm field."""
        from ocr_service.core.config.pipeline_config import EnginesConfig
        ec = EnginesConfig()
        assert hasattr(ec, "local_vlm")
        assert ec.local_vlm.enabled is False

    def test_parse_local_vlm_from_yaml(self, tmp_path):
        """_parse() reads local_vlm section from YAML."""
        from ocr_service.core.config.pipeline_config import PipelineConfig
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text("""
pipeline:
  confidence_threshold: 0.85
  handwriting_threshold: 0.10
  line_confidence_floor: 0.60
  max_vlm_regions: 10
  min_region_area: 500
  vlm_dry_run: false
  vlm_retry_count: 2
  handwriting_labels: ["Handwriting"]
engines:
  pymupdf: { enabled: true, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: true, device: auto }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
  local_vlm:
    enabled: true
    adapter: "lightonocr"
    model: "lightonai/LightOnOCR-2-1B"
    max_tokens: 2048
    device: mps
""")
        config = PipelineConfig.from_yaml(str(config_file))
        assert config.engines.local_vlm.enabled is True
        assert config.engines.local_vlm.adapter == "lightonocr"
        assert config.engines.local_vlm.max_tokens == 2048
        assert config.engines.local_vlm.device == "mps"

    def test_validate_includes_local_vlm_in_any_enabled(self, tmp_path):
        """If only local_vlm is enabled, validation passes."""
        from ocr_service.core.config.pipeline_config import PipelineConfig
        config_file = tmp_path / "only_local_vlm.yaml"
        config_file.write_text("""
pipeline:
  confidence_threshold: 0.85
  handwriting_threshold: 0.10
  line_confidence_floor: 0.60
  max_vlm_regions: 10
  min_region_area: 500
  vlm_dry_run: false
  vlm_retry_count: 2
  handwriting_labels: []
engines:
  pymupdf: { enabled: false, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: false, device: auto }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
  local_vlm:
    enabled: true
    adapter: lightonocr
    model: lightonai/LightOnOCR-2-1B
    max_tokens: 1024
    device: auto
""")
        # Should NOT raise — local_vlm counts toward "at least one engine"
        config = PipelineConfig.from_yaml(str(config_file))
        assert config.engines.local_vlm.enabled is True

    def test_get_enabled_engines_includes_local_vlm(self, tmp_path):
        """get_enabled_engines() returns 'local_vlm' when enabled."""
        from ocr_service.core.config.pipeline_config import PipelineConfig
        config_file = tmp_path / "with_local_vlm.yaml"
        config_file.write_text("""
pipeline:
  confidence_threshold: 0.85
  handwriting_threshold: 0.10
  line_confidence_floor: 0.60
  max_vlm_regions: 10
  min_region_area: 500
  vlm_dry_run: false
  vlm_retry_count: 2
  handwriting_labels: []
engines:
  pymupdf: { enabled: true, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: true, device: auto }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
  local_vlm:
    enabled: true
    adapter: lightonocr
    model: lightonai/LightOnOCR-2-1B
    max_tokens: 1024
    device: auto
""")
        config = PipelineConfig.from_yaml(str(config_file))
        enabled = config.get_enabled_engines()
        assert "local_vlm" in enabled
        assert "pymupdf" in enabled
        assert "surya" in enabled

    def test_missing_local_vlm_section_uses_defaults(self, tmp_path):
        """If local_vlm section is missing from YAML, defaults are used."""
        from ocr_service.core.config.pipeline_config import PipelineConfig
        config_file = tmp_path / "no_local_vlm.yaml"
        config_file.write_text("""
pipeline:
  confidence_threshold: 0.85
  handwriting_threshold: 0.10
  line_confidence_floor: 0.60
  max_vlm_regions: 10
  min_region_area: 500
  vlm_dry_run: false
  vlm_retry_count: 2
  handwriting_labels: []
engines:
  pymupdf: { enabled: true, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: true, device: auto }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
""")
        config = PipelineConfig.from_yaml(str(config_file))
        assert config.engines.local_vlm.enabled is False
        assert config.engines.local_vlm.adapter == "lightonocr"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestLocalVLMConfig -v`
Expected: FAIL with `ImportError: cannot import name 'LocalVLMConfig'`

- [ ] **Step 3: Add LocalVLMConfig and update pipeline_config.py**

In `src/ocr_service/core/config/pipeline_config.py`:

**3a.** Add `LocalVLMConfig` dataclass after `SimpleEngineConfig` (after line 73):

```python
@dataclass
class LocalVLMConfig:
    enabled: bool = False
    adapter: str = "lightonocr"
    model: str = "lightonai/LightOnOCR-2-1B"
    max_tokens: int = 1024
    device: str = "auto"
```

**3b.** Add `local_vlm` field to `EnginesConfig` (after line 83, the `easyocr` field):

```python
    local_vlm: LocalVLMConfig = field(default_factory=LocalVLMConfig)
```

**3c.** In `_parse()`, after line 143 (`easyocr = SimpleEngineConfig(...)`), add:

```python
        local_vlm = LocalVLMConfig(**engines_raw.get("local_vlm", {}))
```

**3d.** In `_parse()`, update the `EnginesConfig(...)` constructor (line 147-154) to include `local_vlm=local_vlm`.

**3e.** In `_validate()`, update the `any_enabled` list (line 173-175) to include `e.local_vlm.enabled`.

**3f.** In `get_enabled_engines()`, after the easyocr block (line 208-209), add:

```python
        if e.local_vlm.enabled:
            enabled.append("local_vlm")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py::TestLocalVLMConfig -v`
Expected: 6 passed

- [ ] **Step 5: Verify existing pipeline config tests still pass**

Run: `.venv/bin/python -m pytest tests/test_pipeline_config.py -v`
Expected: All 9 existing tests pass (they don't assert local_vlm absence, so no breakage)

---

### Task 6: Update engine_config.yaml

**Files:**
- Modify: `config/engine_config.yaml`

- [ ] **Step 1: Add local_vlm section**

In `config/engine_config.yaml`, after the `easyocr` section (line 65), add:

```yaml

  local_vlm:
    enabled: true
    adapter: "lightonocr"
    model: "lightonai/LightOnOCR-2-1B"
    max_tokens: 1024
    device: auto
```

- [ ] **Step 2: Verify the real config file loads correctly**

Run: `.venv/bin/python -c "from ocr_service.core.config.pipeline_config import PipelineConfig; c = PipelineConfig.from_yaml('config/engine_config.yaml'); print('local_vlm enabled:', c.engines.local_vlm.enabled, '| adapter:', c.engines.local_vlm.adapter); print('enabled engines:', c.get_enabled_engines())"`
Expected: `local_vlm enabled: True | adapter: lightonocr` and `local_vlm` in enabled engines list

- [ ] **Step 3: Update existing pipeline config tests for local_vlm**

In `tests/test_pipeline_config.py`:

**3a.** In `test_engine_enabled_flags` (around line 73), add after the easyocr assertion:
```python
    assert config.engines.local_vlm.enabled is True
```

**3b.** In `test_get_enabled_engines` (around line 163), add:
```python
    assert "local_vlm" in enabled
```

- [ ] **Step 4: Re-run pipeline config tests against real config**

Run: `.venv/bin/python -m pytest tests/test_pipeline_config.py -v`
Expected: All 9 tests pass, including updated assertions for local_vlm.

---

## Chunk 3: Cascade Integration

### Task 7: Remove EasyOCR, Add Local VLM Fallback in ocr_service.py

**Files:**
- Modify: `src/ocr_service/api/services/ocr_service.py`
- Test: `tests/test_local_vlm_cascade.py`

This is the largest task. It modifies the API service to:
1. Remove all EasyOCR code
2. Add local VLM lazy loading and fallback
3. Update Pydantic models and endpoints

- [ ] **Step 1: Write the failing tests**

Create `tests/test_local_vlm_cascade.py`:

```python
"""Tests for local VLM cascade integration in ocr_service.py."""
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestDeviceResolution:
    """Test _resolve_device helper."""

    def test_auto_with_cuda(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        with patch.object(torch.cuda, "is_available", return_value=True):
            device, dtype = _resolve_device("auto")
        assert device == "cuda"
        assert dtype == torch.bfloat16

    def test_auto_with_mps(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        with patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(torch.backends.mps, "is_available", return_value=True):
            device, dtype = _resolve_device("auto")
        assert device == "mps"
        assert dtype == torch.float32

    def test_auto_cpu_fallback(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        with patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(torch.backends.mps, "is_available", return_value=False):
            device, dtype = _resolve_device("auto")
        assert device == "cpu"
        assert dtype == torch.float32

    def test_explicit_mps(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        device, dtype = _resolve_device("mps")
        assert device == "mps"
        assert dtype == torch.float32

    def test_explicit_cuda(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        device, dtype = _resolve_device("cuda")
        assert device == "cuda"
        assert dtype == torch.bfloat16

    def test_explicit_cpu(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        device, dtype = _resolve_device("cpu")
        assert device == "cpu"
        assert dtype == torch.float32


class TestLocalVLMIntegration:
    """Test local VLM as cascade fallback."""

    def test_perform_ocr_local_vlm_calls_adapter(self):
        """perform_ocr_local_vlm calls adapter.recognize_page."""
        from ocr_service.api.services.ocr_service import perform_ocr_local_vlm
        mock_adapter = MagicMock()
        mock_adapter.recognize_page.return_value = ("OCR text here", 75.0)
        mock_adapter.is_loaded.return_value = True

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch("ocr_service.api.services.ocr_service._local_vlm_adapter", mock_adapter):
            text, conf = perform_ocr_local_vlm(image)
        assert text == "OCR text here"
        assert conf == 75.0
        mock_adapter.recognize_page.assert_called_once()

    def test_perform_ocr_local_vlm_lazy_loads(self):
        """perform_ocr_local_vlm loads adapter if not yet loaded."""
        from ocr_service.api.services.ocr_service import perform_ocr_local_vlm
        mock_adapter = MagicMock()
        mock_adapter.is_loaded.return_value = False
        mock_adapter.recognize_page.return_value = ("text", 70.0)

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch("ocr_service.api.services.ocr_service._local_vlm_adapter", mock_adapter), \
             patch("ocr_service.api.services.ocr_service._resolve_device", return_value=("cpu", __import__("torch").float32)):
            text, conf = perform_ocr_local_vlm(image)
        mock_adapter.load_model.assert_called_once()

    def test_perform_ocr_auto_falls_through_to_local_vlm(self):
        """Auto mode reaches local VLM when Surya and Tesseract produce poor results."""
        import ocr_service.api.services.ocr_service as svc

        image = np.zeros((100, 100, 3), dtype=np.uint8)

        # Make Surya return poor result
        with patch.object(svc, "SURYA_AVAILABLE", True), \
             patch.object(svc, "perform_ocr_surya", return_value=("bad", 20.0)), \
             patch.object(svc, "perform_ocr_tesseract", return_value=("also bad", 25.0)), \
             patch.object(svc, "LOCAL_VLM_AVAILABLE", True), \
             patch.object(svc, "perform_ocr_local_vlm", return_value=("good VLM text from the model", 80.0)):
            text, conf, engine = svc.perform_ocr(image, "auto")

        assert engine == "local_vlm"
        assert "good VLM text" in text
        assert conf == 80.0

    def test_perform_ocr_auto_stops_at_surya_if_good(self):
        """Auto mode returns Surya result when it's good quality."""
        import ocr_service.api.services.ocr_service as svc

        image = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch.object(svc, "SURYA_AVAILABLE", True), \
             patch.object(svc, "perform_ocr_surya", return_value=("Great Surya text with lots of words and high confidence", 90.0)):
            text, conf, engine = svc.perform_ocr(image, "auto")

        assert engine == "surya"
        assert conf == 90.0

    def test_perform_ocr_local_vlm_engine_direct(self):
        """Direct engine='local_vlm' routes to local VLM."""
        import ocr_service.api.services.ocr_service as svc

        image = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch.object(svc, "LOCAL_VLM_AVAILABLE", True), \
             patch.object(svc, "perform_ocr_local_vlm", return_value=("direct vlm text result here", 78.0)):
            text, conf, engine = svc.perform_ocr(image, "local_vlm")

        assert engine == "local_vlm"
        assert conf == 78.0


class TestEasyOCRRemoved:
    """Verify EasyOCR is fully removed from the service."""

    def test_no_easyocr_import(self):
        """The module should not import easyocr."""
        import ocr_service.api.services.ocr_service as svc
        assert not hasattr(svc, "EASYOCR_AVAILABLE")

    def test_no_easyocr_in_health_model(self):
        """HealthResponse should not have easyocr_available field."""
        from ocr_service.api.services.ocr_service import HealthResponse
        fields = HealthResponse.model_fields
        assert "easyocr_available" not in fields
        assert "local_vlm_available" in fields

    def test_no_easyocr_engine_option(self):
        """engine='easyocr' should not be a valid route."""
        import ocr_service.api.services.ocr_service as svc
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        # easyocr is no longer a recognized engine — falls to auto
        text, conf, engine = svc.perform_ocr(image, "easyocr")
        # Should NOT return "easyocr" as engine
        assert engine != "easyocr"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_cascade.py -v`
Expected: Multiple failures — `_resolve_device` doesn't exist, EasyOCR still present, etc.

- [ ] **Step 3: Rewrite ocr_service.py — remove EasyOCR, add local VLM**

Replace the full content of `src/ocr_service/api/services/ocr_service.py` with:

```python
"""
OCR Service API - Extract text from PDFs and images
Port: 8010
Base Path: /api/smart-ai/ocr

OCR Engines:
- Surya (primary, best quality open-source)
- Tesseract (fast, reliable)
- Local VLM (pluggable final fallback, e.g. LightOnOCR-2-1B)
"""

import base64
import logging
from pathlib import Path
from typing import Optional
from io import BytesIO

from fastapi import APIRouter, File, UploadFile, HTTPException, Form, Query
from pydantic import BaseModel
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Import OCR components
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

# PyMuPDF - only for PDF to image conversion (not text extraction)
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

# Surya OCR (0.17+ API)
try:
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    from surya.layout import LayoutPredictor
    SURYA_AVAILABLE = True
    _surya_models = None
except ImportError:
    SURYA_AVAILABLE = False
    _surya_models = None

# Local VLM adapter (pluggable final fallback)
try:
    from ocr_service.core.engines.local_vlm import get_adapter
    from ocr_service.core.config.pipeline_config import PipelineConfig
    _local_vlm_config = PipelineConfig.from_env().engines.local_vlm
    LOCAL_VLM_AVAILABLE = _local_vlm_config.enabled
except Exception:
    LOCAL_VLM_AVAILABLE = False
    _local_vlm_config = None

_local_vlm_adapter = None

try:
    from ocr_service.core.image_quality_analyzer import ImageQualityAnalyzer
    from ocr_service.core.image_preprocessor_advanced import AdvancedImagePreprocessor
    PREPROCESSOR_AVAILABLE = True
    _preprocessor = AdvancedImagePreprocessor()  # Singleton - reused across calls
except ImportError:
    PREPROCESSOR_AVAILABLE = False
    _preprocessor = None

from PIL import Image


# Pydantic models
class Base64Request(BaseModel):
    base64: str
    filename: Optional[str] = "document.pdf"
    engine: Optional[str] = "auto"  # auto, surya, tesseract, local_vlm


class OCRResponse(BaseModel):
    success: bool
    extractedText: str
    wordCount: int
    confidence: float
    filename: str
    processingTime: float
    engine: str
    pageCount: int = 1
    message: str


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    surya_available: bool
    tesseract_available: bool
    local_vlm_available: bool
    pdf_support: bool
    preprocessor_available: bool


class ServiceInfoResponse(BaseModel):
    service: str
    version: str
    description: str
    available_engines: list
    endpoints: list


router = APIRouter()


# --- Device resolution for local VLM ---

def _resolve_device(device_str: str) -> tuple:
    """Resolve device string to (device, dtype) for torch."""
    import torch
    if device_str == "auto":
        if torch.cuda.is_available():
            return "cuda", torch.bfloat16
        elif torch.backends.mps.is_available():
            return "mps", torch.float32
        else:
            return "cpu", torch.float32
    dtype = torch.float32 if device_str in ("mps", "cpu") else torch.bfloat16
    return device_str, dtype


# --- OCR Engine Functions ---

def get_surya_models():
    """Lazy initialization of Surya OCR models (0.17+ API)"""
    global _surya_models
    if _surya_models is None and SURYA_AVAILABLE:
        try:
            foundation = FoundationPredictor()
            recognition = RecognitionPredictor(foundation)
            detection = DetectionPredictor()
            _surya_models = {
                'recognition': recognition,
                'detection': detection,
            }
        except Exception:
            return None
    return _surya_models


def get_local_vlm_adapter():
    """Lazy initialization of local VLM adapter from config."""
    global _local_vlm_adapter
    if _local_vlm_adapter is None and LOCAL_VLM_AVAILABLE and _local_vlm_config is not None:
        try:
            # Import triggers auto-registration of built-in adapters
            import ocr_service.core.engines.local_vlm.lightonocr_adapter  # noqa: F401
            adapter_cls = get_adapter(_local_vlm_config.adapter)
            _local_vlm_adapter = adapter_cls(
                model_name=_local_vlm_config.model,
                max_tokens=_local_vlm_config.max_tokens,
            )
        except Exception as e:
            logger.warning(f"Failed to initialize local VLM adapter: {e}")
            return None
    return _local_vlm_adapter


def perform_ocr_tesseract(image: np.ndarray) -> tuple:
    """Perform OCR using Tesseract"""
    if not TESSERACT_AVAILABLE:
        return "", 0

    try:
        # Convert to grayscale for better OCR
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Apply threshold for better text recognition
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

        text = pytesseract.image_to_string(gray)

        try:
            data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
            confidences = [int(c) for c in data['conf'] if str(c).lstrip('-').isdigit() and int(c) >= 0]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 50
        except Exception:
            avg_confidence = 50

        return text, avg_confidence
    except Exception:
        return "", 0


def perform_ocr_surya(image: np.ndarray) -> tuple:
    """Perform OCR using Surya (0.17+ API)"""
    if not SURYA_AVAILABLE:
        return perform_ocr_tesseract(image)

    try:
        models = get_surya_models()
        if models is None:
            return perform_ocr_tesseract(image)

        from PIL import Image as PILImage
        if len(image.shape) == 3:
            pil_image = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = PILImage.fromarray(image)

        results = models['recognition'](
            [pil_image],
            det_predictor=models['detection'],
        )

        if not results or not results[0].text_lines:
            return "", 0

        texts = []
        confidences = []
        for line in results[0].text_lines:
            texts.append(line.text)
            confidences.append(line.confidence * 100)

        full_text = '\n'.join(texts)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        return full_text, avg_confidence
    except Exception:
        return perform_ocr_tesseract(image)


def perform_ocr_local_vlm(image: np.ndarray) -> tuple:
    """Perform OCR using the local VLM adapter (final fallback)."""
    adapter = _local_vlm_adapter
    if adapter is None:
        adapter = get_local_vlm_adapter()
    if adapter is None:
        return "", 0

    try:
        if not adapter.is_loaded():
            device_str = _local_vlm_config.device if _local_vlm_config else "auto"
            device, dtype = _resolve_device(device_str)
            adapter.load_model(device, dtype)

        return adapter.recognize_page(image)
    except Exception as e:
        logger.warning(f"Local VLM OCR failed: {e}")
        return "", 0


def is_ocr_result_poor(text: str, confidence: float) -> bool:
    """
    Check if OCR result is poor and needs fallback.

    Returns True if:
    - Confidence is below 60%
    - Very few words extracted (< 10)
    - Text is mostly garbage characters
    """
    if confidence < 60:
        return True

    word_count = len(text.split())
    if word_count < 10:
        return True

    # Check for garbage text (high ratio of non-alphanumeric)
    if text:
        alphanumeric = sum(c.isalnum() or c.isspace() for c in text)
        ratio = alphanumeric / len(text)
        if ratio < 0.7:  # Less than 70% readable characters
            return True

    return False


def perform_ocr(image: np.ndarray, engine: str = "auto") -> tuple:
    """
    Perform OCR with cascading fallback approach.

    Flow:
    1. Try Surya first (best quality open-source OCR)
    2. If Surya struggles -> Try Tesseract (fast, reliable)
    3. If Tesseract struggles -> Try Local VLM (heavyweight final fallback)
    4. Return the best result

    Args:
        image: Input image
        engine: "auto", "surya", "tesseract", or "local_vlm"

    Returns:
        tuple: (text, confidence, engine_used)
    """
    # If specific engine requested, use it directly
    if engine == "surya":
        if SURYA_AVAILABLE:
            text, confidence = perform_ocr_surya(image)
            return text, confidence, "surya"
        else:
            text, confidence = perform_ocr_tesseract(image)
            return text, confidence, "tesseract"

    if engine == "tesseract":
        text, confidence = perform_ocr_tesseract(image)
        return text, confidence, "tesseract"

    if engine == "local_vlm":
        if LOCAL_VLM_AVAILABLE:
            text, confidence = perform_ocr_local_vlm(image)
            return text, confidence, "local_vlm"
        else:
            text, confidence = perform_ocr_tesseract(image)
            return text, confidence, "tesseract"

    # AUTO MODE: Cascading fallback approach
    # Step 1: Try Surya first (best quality)
    best_text, best_conf = "", 0

    if SURYA_AVAILABLE:
        text_surya, conf_surya = perform_ocr_surya(image)
        if not is_ocr_result_poor(text_surya, conf_surya):
            return text_surya, conf_surya, "surya"
        best_text, best_conf = text_surya, conf_surya

    # Step 2: Try Tesseract (fast, reliable)
    text_tesseract, conf_tesseract = perform_ocr_tesseract(image)

    if not is_ocr_result_poor(text_tesseract, conf_tesseract):
        return text_tesseract, conf_tesseract, "tesseract"

    # Keep better result
    if conf_tesseract > best_conf:
        best_text, best_conf = text_tesseract, conf_tesseract

    # Step 3: Try Local VLM as last resort
    if LOCAL_VLM_AVAILABLE:
        text_vlm, conf_vlm = perform_ocr_local_vlm(image)

        if text_vlm and (conf_vlm > best_conf or is_ocr_result_poor(best_text, best_conf)):
            return text_vlm, conf_vlm, "local_vlm"

    # Return best result we have (even if poor)
    engine_name = "surya" if SURYA_AVAILABLE and best_conf > conf_tesseract else "tesseract"
    return best_text, best_conf, engine_name


def pdf_to_images(pdf_bytes: bytes) -> list:
    """
    Convert PDF to list of images using PyMuPDF.
    Only converts to images - NO text extraction.
    """
    if not PYMUPDF_AVAILABLE:
        raise HTTPException(
            status_code=500,
            detail="PDF support not available (PyMuPDF not installed). Please upload images instead."
        )

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page_count = len(doc)
        images = []

        for page_num in range(page_count):
            page = doc[page_num]
            # Higher DPI for better OCR accuracy
            pix = page.get_pixmap(dpi=300)
            img_data = pix.tobytes("ppm")

            pil_image = Image.open(BytesIO(img_data))
            img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            images.append(img)

        doc.close()
        return images

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF conversion failed: {str(e)}")


def process_pdf(pdf_bytes: bytes, engine: str = "auto") -> tuple:
    """
    Process PDF by converting to images and performing OCR.

    Returns:
        tuple: (text, confidence, engine_used, page_count)
    """
    # Convert PDF to images
    images = pdf_to_images(pdf_bytes)
    page_count = len(images)

    if page_count == 0:
        raise HTTPException(status_code=400, detail="PDF has no pages")

    # Perform OCR on each page
    all_texts = []
    all_confidences = []
    engines_used = []

    for i, image in enumerate(images):
        # Preprocess image if available
        if PREPROCESSOR_AVAILABLE and _preprocessor is not None:
            try:
                image = _preprocessor.deskew(image)
                image = _preprocessor.enhance_contrast(image)
                image = _preprocessor.denoise(image)
            except Exception:
                pass

        # Perform OCR
        text, confidence, engine_used = perform_ocr(image, engine)

        page_text = f"--- Page {i + 1} of {page_count} ---\n{text}"
        all_texts.append(page_text)
        all_confidences.append(confidence)
        engines_used.append(engine_used)

    # Combine results
    full_text = "\n\n".join(all_texts)
    avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0

    # Most common engine used
    primary_engine = max(set(engines_used), key=engines_used.count) if engines_used else "tesseract"

    return full_text, avg_confidence, primary_engine, page_count


def process_image(image_bytes: bytes, engine: str = "auto") -> tuple:
    """
    Process image bytes and perform OCR.

    Returns:
        tuple: (text, confidence, engine_used)
    """
    # Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Failed to decode image")

    # Preprocess if available
    if PREPROCESSOR_AVAILABLE:
        try:
            preprocessor = AdvancedImagePreprocessor()
            image = preprocessor.deskew(image)
            image = preprocessor.enhance_contrast(image)
            image = preprocessor.denoise(image)
        except:
            pass

    # Perform OCR
    text, confidence, engine_used = perform_ocr(image, engine)
    return text, confidence, engine_used


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check OCR service health with detailed status"""
    return HealthResponse(
        status="healthy",
        service="OCR Service",
        version="2.0.0",
        surya_available=SURYA_AVAILABLE,
        tesseract_available=TESSERACT_AVAILABLE,
        local_vlm_available=LOCAL_VLM_AVAILABLE,
        pdf_support=PYMUPDF_AVAILABLE,
        preprocessor_available=PREPROCESSOR_AVAILABLE
    )


@router.get("/", response_model=ServiceInfoResponse)
async def service_info():
    """Get OCR service information and available endpoints"""
    available_engines = []
    if SURYA_AVAILABLE:
        available_engines.append("surya")
    if TESSERACT_AVAILABLE:
        available_engines.append("tesseract")
    if LOCAL_VLM_AVAILABLE:
        available_engines.append("local_vlm")

    return ServiceInfoResponse(
        service="OCR Service",
        version="2.0.0",
        description="Extract text from PDFs and images using Surya, Tesseract, and Local VLM",
        available_engines=available_engines,
        endpoints=[
            {"method": "GET", "path": "/health", "description": "Health check"},
            {"method": "GET", "path": "/", "description": "Service info"},
            {"method": "POST", "path": "/read", "description": "Extract text from file (multipart)"},
            {"method": "POST", "path": "/read-base64", "description": "Extract text from base64 content"}
        ]
    )


@router.post("/read", response_model=OCRResponse)
async def ocr_read(
    file: UploadFile = File(...),
    engine: str = Query("auto", description="OCR engine: auto, surya, tesseract, local_vlm")
):
    """
    Extract text from a PDF or image file using OCR.

    **OCR Engines:**
    - `auto`: Automatically select best engine based on document analysis
    - `surya`: Use Surya OCR (best quality open-source)
    - `tesseract`: Use Tesseract OCR (fast, good for clean text)
    - `local_vlm`: Use local VLM adapter (e.g. LightOnOCR-2-1B)
    """
    import time
    start_time = time.time()

    filename = file.filename
    content = await file.read()

    # Determine file type
    file_ext = Path(filename).suffix.lower()

    try:
        if file_ext == '.pdf':
            text, confidence, engine_used, page_count = process_pdf(content, engine)
        elif file_ext in ['.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.webp']:
            text, confidence, engine_used = process_image(content, engine)
            page_count = 1
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_ext}")

        processing_time = time.time() - start_time
        word_count = len(text.split())

        return OCRResponse(
            success=True,
            extractedText=text,
            wordCount=word_count,
            confidence=round(confidence, 2),
            filename=filename,
            processingTime=round(processing_time, 3),
            engine=engine_used,
            pageCount=page_count,
            message=f"Successfully extracted {word_count} words from {page_count} page(s) using {engine_used}"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")


@router.post("/read-base64", response_model=OCRResponse)
async def ocr_read_base64(request: Base64Request):
    """
    Extract text using base64-encoded content.

    **Request Body:**
    - `base64`: Base64-encoded file content
    - `filename`: Original filename (to determine file type)
    - `engine`: OCR engine (auto, surya, tesseract, local_vlm)
    """
    import time
    start_time = time.time()

    try:
        content = base64.b64decode(request.base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 encoding: {str(e)}")

    file_ext = Path(request.filename).suffix.lower()
    engine = request.engine or "auto"

    try:
        if file_ext == '.pdf':
            text, confidence, engine_used, page_count = process_pdf(content, engine)
        elif file_ext in ['.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.webp']:
            text, confidence, engine_used = process_image(content, engine)
            page_count = 1
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_ext}")

        processing_time = time.time() - start_time
        word_count = len(text.split())

        return OCRResponse(
            success=True,
            extractedText=text,
            wordCount=word_count,
            confidence=round(confidence, 2),
            filename=request.filename,
            processingTime=round(processing_time, 3),
            engine=engine_used,
            pageCount=page_count,
            message=f"Successfully extracted {word_count} words from {page_count} page(s) using {engine_used}"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")
```

- [ ] **Step 4: Run cascade tests**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_cascade.py -v`
Expected: All tests pass

- [ ] **Step 5: Run ALL adapter + cascade tests together**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py tests/test_local_vlm_cascade.py -v`
Expected: All pass

---

### Task 8: Update pyproject.toml

**Files:**
- Modify: `pyproject.toml`

- [ ] **Step 1: Add lightonocr optional dependency group**

In `pyproject.toml`, in `[project.optional-dependencies]`:

Replace:
```toml
easyocr = ["easyocr>=1.7"]
```
Keep `easyocr` for backward compatibility but add lightonocr:
```toml
easyocr = ["easyocr>=1.7"]
lightonocr = ["transformers>=5.0.0", "torch>=2.0", "pypdfium2>=4.0"]
```

Replace the `all` line:
```toml
all = ["ocr-service[surya,tesseract,lightonocr,vlm,science,dev]"]
```

- [ ] **Step 2: Verify pyproject.toml is valid**

Run: `.venv/bin/python -c "import tomllib; tomllib.load(open('pyproject.toml', 'rb')); print('Valid TOML')"`
Expected: `Valid TOML`

---

## Chunk 4: Final Verification

### Task 9: Full Integration Verification

- [ ] **Step 1: Run all new tests**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py tests/test_local_vlm_cascade.py -v`
Expected: All pass

- [ ] **Step 2: Run existing pipeline config tests (regression check)**

Run: `.venv/bin/python -m pytest tests/test_pipeline_config.py -v`
Expected: All pass. If `test_get_enabled_engines` fails because `local_vlm` is now in the enabled list, update the test to include `assert "local_vlm" in enabled`.

- [ ] **Step 3: Run existing engine type tests (regression check)**

Run: `.venv/bin/python -m pytest tests/test_engine_types.py -v`
Expected: All pass

- [ ] **Step 4: Verify import chain works**

Run: `.venv/bin/python -c "from ocr_service.core.engines.local_vlm import LocalOCRAdapter, get_adapter, register_adapter; print('Adapter ABC:', LocalOCRAdapter); print('Registry OK')"`
Expected: Prints adapter class and "Registry OK"

- [ ] **Step 5: Verify config loads with local_vlm**

Run: `.venv/bin/python -c "from ocr_service.core.config.pipeline_config import PipelineConfig; c = PipelineConfig.from_yaml('config/engine_config.yaml'); print('local_vlm:', c.engines.local_vlm.enabled, c.engines.local_vlm.adapter, c.engines.local_vlm.model)"`
Expected: `local_vlm: True lightonocr lightonai/LightOnOCR-2-1B`

- [ ] **Step 6: Verify OCREngineType includes LOCAL_VLM**

Run: `.venv/bin/python -c "from ocr_service.core.engines import OCREngineType; print([e.value for e in OCREngineType])"`
Expected: List includes `"local_vlm"`

- [ ] **Step 7: Final smoke test — all new + modified test files**

Run: `.venv/bin/python -m pytest tests/test_local_vlm_adapter.py tests/test_local_vlm_cascade.py tests/test_engine_types.py tests/test_pipeline_config.py -v`
Expected: All pass
