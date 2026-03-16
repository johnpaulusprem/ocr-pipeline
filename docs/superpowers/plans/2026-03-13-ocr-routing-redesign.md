# OCR Routing Redesign & Critical Fixes — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Redesign OCR pipeline into PyMuPDF → Surya → VLM routing with region-level handwriting detection, plus fix Docker credentials and Surya memory cleanup.

**Architecture:** Pipeline Router pattern — `DocumentRouter` orchestrates linear flow, calling engine-specific APIs directly (not through uniform `process_image()`). Engines extend `OCREngine(ABC)` for type consistency but `DocumentRouter` uses `classify_document()` on PyMuPDF, `recognize_text()` on Surya, and `recognize_region()` on VLM. SuryaEngine refactoring to extend `OCREngine(ABC)` is deferred — kept standalone for backward compat. All engines controlled via YAML config.

**Tech Stack:** Python 3.11+, PyMuPDF (fitz), Surya OCR, OpenAI/Anthropic/Google SDKs, PaddleOCR v5 (stub), PyYAML, Pillow, NumPy

**Spec:** `docs/superpowers/specs/2026-03-13-ocr-routing-redesign-design.md`

---

## Chunk 1: Workstream B (Critical Fixes) + Foundation

### Task 1: Docker Credentials Cleanup

**Files:**
- Modify: `deploy/docker/docker-compose.yml`
- Create: `deploy/docker/.env.example`
- Modify: `.gitignore`

- [ ] **Step 1: Read the current docker-compose.yml to identify all hardcoded credentials**

Run: `cat deploy/docker/docker-compose.yml`
Identify: Lines with `password`, `admin`, hardcoded connection strings

- [ ] **Step 2: Create `.env.example` with placeholder values**

```bash
# deploy/docker/.env.example
POSTGRES_USER=postgres
POSTGRES_PASSWORD=changeme_postgres
DATABASE_URL=postgresql://${POSTGRES_USER}:${POSTGRES_PASSWORD}@postgres:5432/healthcare_ocr
REDIS_URL=redis://:${REDIS_PASSWORD}@redis:6379/0
REDIS_PASSWORD=changeme_redis
GF_SECURITY_ADMIN_PASSWORD=changeme_grafana
```

- [ ] **Step 3: Replace hardcoded credentials in docker-compose.yml with env var references**

The file uses dash-prefix list syntax for environment variables. Replace:
- `- DATABASE_URL=postgresql://postgres:password@postgres:5432/healthcare_ocr` → `- DATABASE_URL=${DATABASE_URL}` (lines 12, 34)
- `- POSTGRES_USER=postgres` → `- POSTGRES_USER=${POSTGRES_USER}` (line 67)
- `- POSTGRES_PASSWORD=password` → `- POSTGRES_PASSWORD=${POSTGRES_PASSWORD}` (line 68)
- `- REDIS_URL=redis://redis:6379/0` → `- REDIS_URL=${REDIS_URL}` (lines 13, 35)
- `- GF_SECURITY_ADMIN_PASSWORD=admin` → `- GF_SECURITY_ADMIN_PASSWORD=${GF_SECURITY_ADMIN_PASSWORD}` (line 102)

Also add Redis password to the redis service (line 77, after `restart: unless-stopped`):
```yaml
    command: redis-server --requirepass ${REDIS_PASSWORD}
```

- [ ] **Step 4: Create `.gitignore` at project root (does not exist yet)**

Create `.gitignore`:
```
# Docker environment
deploy/docker/.env
.env

# Python
__pycache__/
*.pyc
.pytest_cache/
```

- [ ] **Step 5: Verify docker-compose syntax is valid**

Run: `cd deploy/docker && docker-compose config --quiet 2>&1 || echo "Syntax check (may warn about unset vars, that's expected)"`

- [ ] **Step 6: Commit**

```bash
git add deploy/docker/docker-compose.yml deploy/docker/.env.example .gitignore
git commit -m "fix: remove hardcoded credentials from docker-compose, use env vars"
```

---

### Task 2: Surya Engine Memory Cleanup

**Files:**
- Modify: `src/ocr_service/core/engines/surya_engine.py`
- Test: `tests/test_surya_engine.py`

- [ ] **Step 1: Write failing test for memory cleanup**

Add to `tests/test_surya_engine.py`:

```python
def test_cleanup_clears_device_cache(mock_surya_predictors):
    """Test that cleanup calls device-specific cache clearing."""
    from ocr_service.core.engines.surya_engine import SuryaEngine
    import ocr_service.core.engines.surya_engine as surya_module

    engine = SuryaEngine()
    engine.initialize()

    # Patch torch at the module level where surya_engine imports it
    mock_torch = MagicMock()
    mock_torch.backends.mps.is_available.return_value = True
    mock_torch.cuda.is_available.return_value = False

    with patch.object(surya_module, "torch", mock_torch):
        engine.cleanup()
        mock_torch.mps.empty_cache.assert_called_once()

    assert engine.is_initialized is False


def test_cleanup_clears_cuda_cache(mock_surya_predictors):
    """Test that cleanup calls CUDA cache clearing when on CUDA."""
    from ocr_service.core.engines.surya_engine import SuryaEngine
    import ocr_service.core.engines.surya_engine as surya_module

    engine = SuryaEngine()
    engine.initialize()

    mock_torch = MagicMock()
    mock_torch.backends.mps.is_available.return_value = False
    mock_torch.cuda.is_available.return_value = True

    with patch.object(surya_module, "torch", mock_torch):
        engine.cleanup()
        mock_torch.cuda.empty_cache.assert_called_once()

    assert engine.is_initialized is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_surya_engine.py::test_cleanup_clears_device_cache tests/test_surya_engine.py::test_cleanup_clears_cuda_cache -v`
Expected: FAIL (cleanup doesn't call cache clearing yet)

- [ ] **Step 3: Implement device-aware cache clearing in SuryaEngine.cleanup()**

In `src/ocr_service/core/engines/surya_engine.py`, modify the `cleanup()` method (around line 194):

Note: `torch` is already imported at the module level via Surya's dependencies. Add `import torch` to the top of `surya_engine.py` (after existing imports, guarded):

```python
try:
    import torch
except ImportError:
    torch = None
```

Then modify `cleanup()` (around line 194):

```python
def cleanup(self):
    """Clean up Surya engine resources and clear device cache."""
    self._recognition_predictor = None
    self._detection_predictor = None
    self._layout_predictor = None
    self.is_initialized = False

    # Device-aware cache clearing
    if torch is not None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.info("Cleared CUDA cache")
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()
                logger.info("Cleared MPS cache")
        except Exception as e:
            logger.warning(f"Failed to clear device cache: {e}")

    logger.info("Surya engine cleaned up")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_surya_engine.py -v`
Expected: ALL PASS (including existing tests + new cache clearing tests)

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/core/engines/surya_engine.py tests/test_surya_engine.py
git commit -m "fix: add device-aware cache clearing to Surya engine cleanup"
```

---

### Task 3: Add New OCREngineType Enum Members

**Files:**
- Modify: `src/ocr_service/core/engines/__init__.py`
- Test: `tests/test_engine_types.py` (create)

- [ ] **Step 1: Write failing test for new enum members**

Create `tests/test_engine_types.py`:

```python
"""Tests for OCREngineType enum."""


def test_engine_type_has_pymupdf():
    from ocr_service.core.engines import OCREngineType
    assert OCREngineType.PYMUPDF.value == "pymupdf"


def test_engine_type_has_vlm():
    from ocr_service.core.engines import OCREngineType
    assert OCREngineType.VLM.value == "vlm"


def test_engine_type_has_paddle():
    from ocr_service.core.engines import OCREngineType
    assert OCREngineType.PADDLE.value == "paddle"


def test_all_engine_types_present():
    from ocr_service.core.engines import OCREngineType
    expected = {"surya", "tesseract", "easyocr", "pymupdf", "vlm", "paddle"}
    actual = {e.value for e in OCREngineType}
    assert expected == actual
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_engine_types.py -v`
Expected: FAIL (PYMUPDF, VLM, PADDLE don't exist yet)

- [ ] **Step 3: Add new enum members**

Modify `src/ocr_service/core/engines/__init__.py`:

```python
class OCREngineType(Enum):
    """Supported OCR engine types (single source of truth)."""
    SURYA = "surya"
    TESSERACT = "tesseract"
    EASYOCR = "easyocr"
    PYMUPDF = "pymupdf"
    VLM = "vlm"
    PADDLE = "paddle"
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_engine_types.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/core/engines/__init__.py tests/test_engine_types.py
git commit -m "feat: add PYMUPDF, VLM, PADDLE to OCREngineType enum"
```

---

### Task 4: Broaden OCREngine.process_image() Signature

**Files:**
- Modify: `src/ocr_service/core/engines/engine_manager.py:56`

- [ ] **Step 1: Update process_image signature to accept np.ndarray**

In `src/ocr_service/core/engines/engine_manager.py`, line 56, change:

```python
# Before
@abstractmethod
def process_image(self, image: Union[str, Path, Image.Image]) -> OCRResult:
    """Process image and extract text"""
    pass
```

```python
# After
@abstractmethod
def process_image(self, image: Union[str, Path, 'Image.Image', 'np.ndarray']) -> 'OCRResult':
    """Process image and extract text.

    Args:
        image: Input image as file path, PIL Image, or numpy array.
    """
    pass
```

Also add `import numpy as np` at the top of the file (guarded):

```python
try:
    import numpy as np
except ImportError:
    np = None
```

- [ ] **Step 2: Run existing tests to verify nothing breaks**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_surya_engine.py tests/test_engine_types.py -v`
Expected: ALL PASS

- [ ] **Step 3: Commit**

```bash
git add src/ocr_service/core/engines/engine_manager.py
git commit -m "feat: broaden OCREngine.process_image to accept np.ndarray"
```

---

### Task 5: YAML Pipeline Configuration

**Files:**
- Create: `config/engine_config.yaml`
- Create: `src/ocr_service/core/config/pipeline_config.py`
- Create: `tests/test_pipeline_config.py`

- [ ] **Step 1: Create the YAML configuration file**

Create `config/engine_config.yaml`:

```yaml
pipeline:
  confidence_threshold: 0.85
  handwriting_threshold: 0.10
  line_confidence_floor: 0.60
  max_vlm_regions: 10
  min_region_area: 500
  vlm_dry_run: false
  vlm_retry_count: 2
  handwriting_labels:
    - "Handwriting"
    - "Handwritten"

engines:
  pymupdf:
    enabled: true
    digital_text_min_length: 50
    image_coverage_max: 0.30
    render_dpi: 300

  surya:
    enabled: true
    device: auto
    det_batch_size: null
    rec_batch_size: null

  paddle:
    enabled: false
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
    enabled: false
  easyocr:
    enabled: false
```

- [ ] **Step 2: Write failing tests for PipelineConfig**

Create `tests/test_pipeline_config.py`:

```python
"""Tests for YAML pipeline configuration loading and validation."""
import pytest
import tempfile
import os
from pathlib import Path


@pytest.fixture
def valid_config_path():
    """Path to the actual engine_config.yaml."""
    return str(Path(__file__).parent.parent / "config" / "engine_config.yaml")


@pytest.fixture
def minimal_config_file(tmp_path):
    """Create a minimal valid config file."""
    config_content = """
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
  pymupdf:
    enabled: true
    digital_text_min_length: 50
    image_coverage_max: 0.30
    render_dpi: 300
  surya:
    enabled: true
    device: auto
    det_batch_size: null
    rec_batch_size: null
  paddle:
    enabled: false
    version: "v5"
  vlm:
    enabled: false
  tesseract:
    enabled: false
  easyocr:
    enabled: false
"""
    config_file = tmp_path / "engine_config.yaml"
    config_file.write_text(config_content)
    return str(config_file)


def test_load_config_from_file(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    assert config.pipeline.confidence_threshold == 0.85
    assert config.pipeline.handwriting_threshold == 0.10


def test_engine_enabled_flags(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    assert config.engines.pymupdf.enabled is True
    assert config.engines.surya.enabled is True
    assert config.engines.paddle.enabled is False
    assert config.engines.vlm.enabled is True
    assert config.engines.tesseract.enabled is False
    assert config.engines.easyocr.enabled is False


def test_vlm_providers_loaded(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    providers = config.engines.vlm.providers
    assert "gpt-4o" in providers
    assert "claude" in providers
    assert "gemini" in providers
    assert providers["claude"].model == "claude-sonnet-4-20250514"


def test_vlm_routing_rules_with_fallback(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    rules = config.engines.vlm.routing_rules
    assert rules["medical_handwriting"].primary == "claude"
    assert "gpt-4o" in rules["medical_handwriting"].fallback
    assert rules["default"].primary == "gpt-4o"


def test_invalid_threshold_raises(tmp_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    bad_config = tmp_path / "bad.yaml"
    bad_config.write_text("""
pipeline:
  confidence_threshold: 1.5
  handwriting_threshold: 0.10
  line_confidence_floor: 0.60
  max_vlm_regions: 10
  min_region_area: 500
  vlm_dry_run: false
  vlm_retry_count: 2
  handwriting_labels: []
engines:
  pymupdf: { enabled: true, digital_text_min_length: 50, image_coverage_max: 0.30, render_dpi: 300 }
  surya: { enabled: true, device: auto, det_batch_size: null, rec_batch_size: null }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
""")
    with pytest.raises(ValueError, match="confidence_threshold"):
        PipelineConfig.from_yaml(str(bad_config))


def test_no_engines_enabled_raises(tmp_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    bad_config = tmp_path / "none.yaml"
    bad_config.write_text("""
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
  surya: { enabled: false, device: auto, det_batch_size: null, rec_batch_size: null }
  paddle: { enabled: false, version: "v5" }
  vlm: { enabled: false }
  tesseract: { enabled: false }
  easyocr: { enabled: false }
""")
    with pytest.raises(ValueError, match="At least one engine"):
        PipelineConfig.from_yaml(str(bad_config))


def test_config_from_env_var(minimal_config_file):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    os.environ["ENGINE_CONFIG_PATH"] = minimal_config_file
    try:
        config = PipelineConfig.from_env()
        assert config.pipeline.confidence_threshold == 0.85
    finally:
        del os.environ["ENGINE_CONFIG_PATH"]


def test_get_enabled_engines(valid_config_path):
    from ocr_service.core.config.pipeline_config import PipelineConfig
    config = PipelineConfig.from_yaml(valid_config_path)
    enabled = config.get_enabled_engines()
    assert "pymupdf" in enabled
    assert "surya" in enabled
    assert "vlm" in enabled
    assert "paddle" not in enabled
    assert "tesseract" not in enabled
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_pipeline_config.py -v`
Expected: FAIL (PipelineConfig doesn't exist yet)

- [ ] **Step 4: Create the config directory init file**

Create `src/ocr_service/core/config/__init__.py`:

```python
"""Pipeline configuration module."""
```

- [ ] **Step 5: Implement PipelineConfig**

Create `src/ocr_service/core/config/pipeline_config.py`:

```python
"""YAML-based pipeline configuration for OCR routing."""
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

logger = logging.getLogger(__name__)

# pipeline_config.py → config/ → core/ → ocr_service/ → src/ → project root
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent.parent / "config" / "engine_config.yaml"


@dataclass
class PipelineSettings:
    confidence_threshold: float = 0.85
    handwriting_threshold: float = 0.10
    line_confidence_floor: float = 0.60
    max_vlm_regions: int = 10
    min_region_area: int = 500
    vlm_dry_run: bool = False
    vlm_retry_count: int = 2
    handwriting_labels: list[str] = field(default_factory=lambda: ["Handwriting", "Handwritten"])


@dataclass
class PyMuPDFConfig:
    enabled: bool = True
    digital_text_min_length: int = 50
    image_coverage_max: float = 0.30
    render_dpi: int = 300


@dataclass
class SuryaConfig:
    enabled: bool = True
    device: str = "auto"
    det_batch_size: Optional[int] = None
    rec_batch_size: Optional[int] = None


@dataclass
class PaddleConfig:
    enabled: bool = False
    version: str = "v5"


@dataclass
class VLMProviderConfig:
    api_key_env: str = ""
    model: str = ""
    max_tokens: int = 4096
    timeout: int = 30


@dataclass
class VLMRoutingRule:
    primary: str = ""
    fallback: list[str] = field(default_factory=list)


@dataclass
class VLMConfig:
    enabled: bool = True
    providers: dict[str, VLMProviderConfig] = field(default_factory=dict)
    routing_rules: dict[str, VLMRoutingRule] = field(default_factory=dict)


@dataclass
class SimpleEngineConfig:
    enabled: bool = False


@dataclass
class EnginesConfig:
    pymupdf: PyMuPDFConfig = field(default_factory=PyMuPDFConfig)
    surya: SuryaConfig = field(default_factory=SuryaConfig)
    paddle: PaddleConfig = field(default_factory=PaddleConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    tesseract: SimpleEngineConfig = field(default_factory=SimpleEngineConfig)
    easyocr: SimpleEngineConfig = field(default_factory=SimpleEngineConfig)


@dataclass
class PipelineConfig:
    pipeline: PipelineSettings = field(default_factory=PipelineSettings)
    engines: EnginesConfig = field(default_factory=EnginesConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "PipelineConfig":
        """Load config from YAML file and validate."""
        with open(path, "r") as f:
            raw = yaml.safe_load(f)

        config = cls._parse(raw)
        config._validate()
        return config

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        """Load config from ENGINE_CONFIG_PATH env var or default location."""
        path = os.environ.get("ENGINE_CONFIG_PATH", str(DEFAULT_CONFIG_PATH))
        return cls.from_yaml(path)

    @classmethod
    def _parse(cls, raw: dict[str, Any]) -> "PipelineConfig":
        """Parse raw YAML dict into typed config."""
        pipeline_raw = raw.get("pipeline", {})
        engines_raw = raw.get("engines", {})

        pipeline = PipelineSettings(**{
            k: v for k, v in pipeline_raw.items()
            if k in PipelineSettings.__dataclass_fields__
        })

        pymupdf = PyMuPDFConfig(**engines_raw.get("pymupdf", {}))
        surya_raw = engines_raw.get("surya", {})
        surya = SuryaConfig(**{k: v for k, v in surya_raw.items() if k in SuryaConfig.__dataclass_fields__})
        paddle = PaddleConfig(**engines_raw.get("paddle", {}))

        # Parse VLM config with nested providers and routing rules
        vlm_raw = engines_raw.get("vlm", {})
        vlm_providers = {}
        for name, prov_raw in vlm_raw.get("providers", {}).items():
            vlm_providers[name] = VLMProviderConfig(**prov_raw)

        vlm_routing = {}
        for name, rule_raw in vlm_raw.get("routing_rules", {}).items():
            if isinstance(rule_raw, dict):
                vlm_routing[name] = VLMRoutingRule(**rule_raw)
            else:
                vlm_routing[name] = VLMRoutingRule(primary=str(rule_raw))

        vlm = VLMConfig(
            enabled=vlm_raw.get("enabled", True),
            providers=vlm_providers,
            routing_rules=vlm_routing,
        )

        tesseract = SimpleEngineConfig(**engines_raw.get("tesseract", {}))
        easyocr = SimpleEngineConfig(**engines_raw.get("easyocr", {}))

        return cls(
            pipeline=pipeline,
            engines=EnginesConfig(
                pymupdf=pymupdf,
                surya=surya,
                paddle=paddle,
                vlm=vlm,
                tesseract=tesseract,
                easyocr=easyocr,
            ),
        )

    def _validate(self) -> None:
        """Validate config values."""
        p = self.pipeline
        for name in ("confidence_threshold", "handwriting_threshold", "line_confidence_floor"):
            val = getattr(p, name)
            if not 0.0 <= val <= 1.0:
                raise ValueError(f"{name} must be between 0.0 and 1.0, got {val}")

        if p.max_vlm_regions < 0:
            raise ValueError(f"max_vlm_regions must be >= 0, got {p.max_vlm_regions}")

        if p.min_region_area < 0:
            raise ValueError(f"min_region_area must be >= 0, got {p.min_region_area}")

        # Check at least one engine is enabled
        e = self.engines
        any_enabled = any([
            e.pymupdf.enabled, e.surya.enabled, e.paddle.enabled,
            e.vlm.enabled, e.tesseract.enabled, e.easyocr.enabled,
        ])
        if not any_enabled:
            raise ValueError("At least one engine must be enabled")

        # Warn about VLM providers missing API keys
        if e.vlm.enabled:
            for prov_name, prov in e.vlm.providers.items():
                if prov.api_key_env and not os.environ.get(prov.api_key_env):
                    logger.warning(f"VLM provider '{prov_name}' API key env '{prov.api_key_env}' not set")

            # Validate routing rule providers exist
            for rule_name, rule in e.vlm.routing_rules.items():
                if rule.primary and rule.primary not in e.vlm.providers:
                    logger.warning(f"Routing rule '{rule_name}' references unknown provider '{rule.primary}'")
                for fb in rule.fallback:
                    if fb not in e.vlm.providers:
                        logger.warning(f"Routing rule '{rule_name}' fallback references unknown provider '{fb}'")

    def get_enabled_engines(self) -> list[str]:
        """Return list of enabled engine names."""
        enabled = []
        e = self.engines
        if e.pymupdf.enabled:
            enabled.append("pymupdf")
        if e.surya.enabled:
            enabled.append("surya")
        if e.paddle.enabled:
            enabled.append("paddle")
        if e.vlm.enabled:
            enabled.append("vlm")
        if e.tesseract.enabled:
            enabled.append("tesseract")
        if e.easyocr.enabled:
            enabled.append("easyocr")
        return enabled
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_pipeline_config.py -v`
Expected: ALL PASS

- [ ] **Step 7: Commit**

```bash
git add config/engine_config.yaml src/ocr_service/core/config/__init__.py src/ocr_service/core/config/pipeline_config.py tests/test_pipeline_config.py
git commit -m "feat: add YAML pipeline configuration with validation"
```

---

### Task 6: Data Flow Types

**Files:**
- Create: `src/ocr_service/core/orchestrator/data_types.py`
- Create: `tests/test_data_types.py`

- [ ] **Step 1: Write test for data types**

Create `tests/test_data_types.py`:

```python
"""Tests for pipeline data flow types."""
import numpy as np


def test_page_classification_digital():
    from ocr_service.core.orchestrator.data_types import PageClassification
    page = PageClassification(page_number=1, is_digital=True, text="Hello", image=None)
    assert page.is_digital
    assert page.text == "Hello"
    assert page.image is None


def test_page_classification_scanned():
    from ocr_service.core.orchestrator.data_types import PageClassification
    img = np.zeros((100, 100, 3), dtype=np.uint8)
    page = PageClassification(page_number=2, is_digital=False, text=None, image=img)
    assert not page.is_digital
    assert page.image is not None


def test_region_result():
    from ocr_service.core.orchestrator.data_types import RegionResult
    region = RegionResult(
        bbox=(10, 20, 200, 40),
        text="Patient Name",
        source="surya",
        confidence=0.95,
        region_type="printed",
        low_confidence_warning=False,
    )
    assert region.source == "surya"
    assert region.confidence == 0.95


def test_page_result_full_text():
    from ocr_service.core.orchestrator.data_types import PageResult, RegionResult
    regions = [
        RegionResult(bbox=(10, 10, 200, 30), text="Line 1", source="surya",
                     confidence=0.95, region_type="printed", low_confidence_warning=False),
        RegionResult(bbox=(10, 40, 200, 60), text="Line 2", source="vlm",
                     confidence=0.88, region_type="handwriting", low_confidence_warning=False),
    ]
    page = PageResult(
        page_number=1, regions=regions, full_text="Line 1\nLine 2",
        handwriting_percentage=0.15, processing_sources=["surya", "vlm"],
    )
    assert len(page.regions) == 2
    assert page.handwriting_percentage == 0.15


def test_document_result():
    from ocr_service.core.orchestrator.data_types import DocumentResult, PageResult
    doc = DocumentResult(
        pages=[PageResult(page_number=1, regions=[], full_text="test",
                          handwriting_percentage=0.0, processing_sources=["surya"])],
        full_text="test",
        total_confidence=0.92,
        engine_stats={"surya": {"pages": 1, "avg_time": 0.5}},
    )
    assert len(doc.pages) == 1
    assert doc.total_confidence == 0.92
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_data_types.py -v`
Expected: FAIL (module doesn't exist)

- [ ] **Step 3: Implement data types**

Create `src/ocr_service/core/orchestrator/data_types.py`:

```python
"""Data flow types for the OCR routing pipeline."""
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class PageClassification:
    """Result of PyMuPDF per-page classification."""
    page_number: int
    is_digital: bool
    text: Optional[str] = None
    image: Optional[np.ndarray] = None


@dataclass
class RegionResult:
    """OCR result for a single region on a page."""
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    text: str
    source: str  # "surya", "vlm", "pymupdf", "paddle"
    confidence: float
    region_type: str  # "printed", "handwriting", "table", etc.
    low_confidence_warning: bool = False


@dataclass
class PageResult:
    """Combined OCR result for a single page."""
    page_number: int
    regions: list[RegionResult]
    full_text: str
    handwriting_percentage: float
    processing_sources: list[str]


@dataclass
class DocumentResult:
    """Final OCR result for an entire document."""
    pages: list[PageResult]
    full_text: str
    total_confidence: float
    engine_stats: dict[str, Any] = field(default_factory=dict)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_data_types.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/core/orchestrator/data_types.py tests/test_data_types.py
git commit -m "feat: add pipeline data flow types (PageClassification, RegionResult, etc.)"
```

---

## Chunk 2: Workstream A — Engine Implementations

### Task 7: PyMuPDF Engine

**Files:**
- Create: `src/ocr_service/core/engines/pymupdf_engine.py`
- Create: `tests/test_pymupdf_engine.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_pymupdf_engine.py`:

```python
"""Tests for PyMuPDF engine — digital PDF extraction + page classification."""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock, PropertyMock
from pathlib import Path


@pytest.fixture
def pymupdf_config():
    return {
        "digital_text_min_length": 50,
        "image_coverage_max": 0.30,
        "render_dpi": 300,
    }


def _make_mock_page(text="", image_coverage=0.0, width=612, height=792):
    """Create a mock fitz page."""
    page = MagicMock()
    page.get_text.return_value = text
    page.rect = MagicMock()
    page.rect.width = width
    page.rect.height = height

    # Mock images on page
    if image_coverage > 0:
        img_area = width * height * image_coverage
        img_w = width * (image_coverage ** 0.5)
        img_h = height * (image_coverage ** 0.5)
        page.get_images.return_value = [("img1", 0, 0, 0, 0, 0, 0)]
        page.get_image_rects.return_value = [MagicMock(
            width=img_w, height=img_h,
            get_area=MagicMock(return_value=img_area)
        )]
    else:
        page.get_images.return_value = []
        page.get_image_rects.return_value = []

    # Mock pixmap for scanned page rendering
    mock_pixmap = MagicMock()
    mock_pixmap.samples = bytes(3 * 100 * 100)
    mock_pixmap.width = 100
    mock_pixmap.height = 100
    mock_pixmap.n = 3
    page.get_pixmap.return_value = mock_pixmap

    return page


def _make_mock_doc(pages):
    """Create a mock fitz Document."""
    doc = MagicMock()
    doc.__len__ = MagicMock(return_value=len(pages))
    doc.__iter__ = MagicMock(return_value=iter(pages))
    doc.__getitem__ = MagicMock(side_effect=lambda i: pages[i])
    doc.page_count = len(pages)
    return doc


def test_classify_digital_page(pymupdf_config):
    with patch("ocr_service.core.engines.pymupdf_engine.HAS_PYMUPDF", True):
        from ocr_service.core.engines.pymupdf_engine import PyMuPDFEngine
        engine = PyMuPDFEngine(config=pymupdf_config)
        engine.initialize()

        long_text = "A" * 100  # > 50 chars
        page = _make_mock_page(text=long_text, image_coverage=0.1)
        classification = engine.classify_page(page, page_number=0)

        assert classification.is_digital is True
        assert classification.text == long_text


def test_classify_scanned_page(pymupdf_config):
    with patch("ocr_service.core.engines.pymupdf_engine.HAS_PYMUPDF", True):
        from ocr_service.core.engines.pymupdf_engine import PyMuPDFEngine
        engine = PyMuPDFEngine(config=pymupdf_config)
        engine.initialize()

        page = _make_mock_page(text="short", image_coverage=0.5)
        classification = engine.classify_page(page, page_number=0)

        assert classification.is_digital is False
        assert classification.image is not None


def test_classify_empty_page(pymupdf_config):
    with patch("ocr_service.core.engines.pymupdf_engine.HAS_PYMUPDF", True):
        from ocr_service.core.engines.pymupdf_engine import PyMuPDFEngine
        engine = PyMuPDFEngine(config=pymupdf_config)
        engine.initialize()

        page = _make_mock_page(text="", image_coverage=0.0)
        classification = engine.classify_page(page, page_number=0)

        assert classification.is_digital is False


def test_process_pdf_mixed_pages(pymupdf_config):
    with patch("ocr_service.core.engines.pymupdf_engine.HAS_PYMUPDF", True), \
         patch("ocr_service.core.engines.pymupdf_engine.fitz") as mock_fitz:
        from ocr_service.core.engines.pymupdf_engine import PyMuPDFEngine

        digital_page = _make_mock_page(text="A" * 100, image_coverage=0.1)
        scanned_page = _make_mock_page(text="tiny", image_coverage=0.6)
        mock_doc = _make_mock_doc([digital_page, scanned_page])
        mock_fitz.open.return_value = mock_doc

        engine = PyMuPDFEngine(config=pymupdf_config)
        engine.initialize()

        results = engine.classify_document("/fake/doc.pdf")
        assert len(results) == 2
        assert results[0].is_digital is True
        assert results[1].is_digital is False


def test_engine_initialization(pymupdf_config):
    with patch("ocr_service.core.engines.pymupdf_engine.HAS_PYMUPDF", True):
        from ocr_service.core.engines.pymupdf_engine import PyMuPDFEngine
        engine = PyMuPDFEngine(config=pymupdf_config)
        assert engine.initialize() is True
        assert engine.is_available() is True


def test_engine_not_available_without_pymupdf():
    with patch("ocr_service.core.engines.pymupdf_engine.HAS_PYMUPDF", False):
        from ocr_service.core.engines.pymupdf_engine import PyMuPDFEngine
        engine = PyMuPDFEngine()
        assert engine.initialize() is False
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_pymupdf_engine.py -v`
Expected: FAIL (module doesn't exist)

- [ ] **Step 3: Implement PyMuPDFEngine**

Create `src/ocr_service/core/engines/pymupdf_engine.py`:

```python
"""PyMuPDF engine for digital PDF extraction and per-page classification."""
import logging
import time
from typing import Any, Optional, Union
from pathlib import Path

import numpy as np

try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    fitz = None
    HAS_PYMUPDF = False

from . import OCREngineType
from .engine_manager import OCREngine
from ..orchestrator.data_types import PageClassification

logger = logging.getLogger(__name__)


class PyMuPDFEngine(OCREngine):
    """Extract text from digital PDFs and classify pages as digital vs scanned."""

    def __init__(self, config: dict[str, Any] = None):
        super().__init__(engine_type=OCREngineType.PYMUPDF, config=config or {})
        self._text_min_length = self.config.get("digital_text_min_length", 50)
        self._image_coverage_max = self.config.get("image_coverage_max", 0.30)
        self._render_dpi = self.config.get("render_dpi", 300)

    def initialize(self) -> bool:
        if not HAS_PYMUPDF:
            logger.warning("PyMuPDF (fitz) not installed — engine unavailable")
            return False
        self.is_initialized = True
        logger.info("PyMuPDF engine initialized")
        return True

    def process_image(self, image: Any) -> Any:
        """Not used directly — use classify_document() or classify_page() instead."""
        raise NotImplementedError("PyMuPDFEngine operates on PDF files, not images. Use classify_document().")

    def classify_document(self, pdf_path: str) -> list[PageClassification]:
        """Classify each page of a PDF as digital or scanned."""
        if not self.is_initialized:
            raise RuntimeError("PyMuPDF engine not initialized")

        doc = fitz.open(pdf_path)
        results = []
        for i in range(doc.page_count):
            page = doc[i]
            results.append(self.classify_page(page, page_number=i))
        doc.close()
        return results

    def classify_page(self, page: Any, page_number: int) -> PageClassification:
        """Classify a single page as digital or scanned.

        Digital: text_length > threshold AND image_coverage < max
        Otherwise: scanned (render to image for OCR)
        """
        text = page.get_text()
        text_length = len(text.strip())

        # Calculate image coverage
        image_coverage = self._compute_image_coverage(page)

        is_digital = (
            text_length >= self._text_min_length
            and image_coverage < self._image_coverage_max
        )

        if is_digital:
            return PageClassification(
                page_number=page_number,
                is_digital=True,
                text=text,
                image=None,
            )
        else:
            # Render page to image for OCR
            image = self._render_page_to_image(page)
            return PageClassification(
                page_number=page_number,
                is_digital=False,
                text=None,
                image=image,
            )

    def _compute_image_coverage(self, page: Any) -> float:
        """Compute fraction of page area covered by images."""
        page_area = page.rect.width * page.rect.height
        if page_area <= 0:
            return 0.0

        images = page.get_images()
        if not images:
            return 0.0

        total_image_area = 0.0
        for img_info in images:
            try:
                rects = page.get_image_rects(img_info[0])
                for rect in rects:
                    total_image_area += rect.get_area()
            except Exception:
                continue

        return min(total_image_area / page_area, 1.0)

    def _render_page_to_image(self, page: Any) -> np.ndarray:
        """Render a PDF page to numpy array at configured DPI."""
        pixmap = page.get_pixmap(dpi=self._render_dpi)
        img = np.frombuffer(pixmap.samples, dtype=np.uint8)
        if pixmap.n == 4:  # RGBA
            img = img.reshape(pixmap.height, pixmap.width, 4)[:, :, :3]
        elif pixmap.n == 3:  # RGB
            img = img.reshape(pixmap.height, pixmap.width, 3)
        else:  # Grayscale
            img = img.reshape(pixmap.height, pixmap.width)
        return img

    def cleanup(self):
        self.is_initialized = False
        logger.info("PyMuPDF engine cleaned up")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_pymupdf_engine.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/core/engines/pymupdf_engine.py tests/test_pymupdf_engine.py
git commit -m "feat: add PyMuPDF engine for digital PDF extraction and page classification"
```

---

### Task 8: Handwriting Detector

**Files:**
- Create: `src/ocr_service/core/engines/handwriting_detector.py`
- Create: `tests/test_handwriting_detector.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_handwriting_detector.py`:

```python
"""Tests for handwriting detection using confidence heuristic + layout labels."""
import pytest


def test_no_handwriting_high_confidence():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting"],
    )
    lines = [
        {"confidence": 0.95, "bbox": [0, 0, 200, 30]},
        {"confidence": 0.92, "bbox": [0, 40, 200, 70]},
    ]
    layout_regions = [
        {"label": "Text", "bbox": [0, 0, 200, 70]},
    ]
    result = detector.detect(lines, layout_regions)
    assert result.handwriting_percentage < 0.10
    assert len(result.handwriting_regions) == 0


def test_handwriting_detected_by_low_confidence():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting"],
    )
    lines = [
        {"confidence": 0.95, "bbox": [0, 0, 200, 30]},  # printed
        {"confidence": 0.35, "bbox": [0, 40, 200, 70]},  # low confidence → handwriting
        {"confidence": 0.40, "bbox": [0, 80, 200, 110]},  # low confidence → handwriting
    ]
    layout_regions = []
    result = detector.detect(lines, layout_regions)
    assert result.handwriting_percentage > 0.0
    assert len(result.handwriting_regions) >= 1


def test_handwriting_detected_by_layout_label():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting", "Handwritten"],
    )
    lines = [
        {"confidence": 0.95, "bbox": [0, 0, 200, 30]},
    ]
    layout_regions = [
        {"label": "Text", "bbox": [0, 0, 200, 30]},
        {"label": "Handwriting", "bbox": [0, 40, 200, 100]},
    ]
    result = detector.detect(lines, layout_regions)
    assert result.handwriting_percentage > 0.0
    assert len(result.handwriting_regions) >= 1


def test_combined_signals_take_max():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting"],
    )
    # All lines high confidence but layout says handwriting
    lines = [
        {"confidence": 0.95, "bbox": [0, 0, 200, 30]},
        {"confidence": 0.90, "bbox": [0, 40, 200, 70]},
    ]
    layout_regions = [
        {"label": "Handwriting", "bbox": [0, 40, 300, 200]},
    ]
    result = detector.detect(lines, layout_regions)
    # Layout signal should dominate even though confidence is high
    assert result.handwriting_percentage > 0.0


def test_empty_inputs():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector()
    result = detector.detect([], [])
    assert result.handwriting_percentage == 0.0
    assert result.handwriting_regions == []


def test_region_areas_below_min_skipped():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting"],
        min_region_area=1000,
    )
    # Tiny handwriting region — should be skipped
    lines = [
        {"confidence": 0.30, "bbox": [0, 0, 10, 10]},  # area=100, below min
    ]
    result = detector.detect(lines, [])
    assert len(result.handwriting_regions) == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_handwriting_detector.py -v`
Expected: FAIL

- [ ] **Step 3: Implement HandwritingDetector**

Create `src/ocr_service/core/engines/handwriting_detector.py`:

```python
"""Dual-signal handwriting detection: confidence heuristic + layout label matching."""
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class HandwritingRegion:
    """A detected handwriting region."""
    bbox: tuple[int, int, int, int]
    signal: str  # "confidence" or "layout"
    area: float


@dataclass
class HandwritingResult:
    """Result of handwriting detection for a page."""
    handwriting_percentage: float
    handwriting_regions: list[HandwritingRegion]
    confidence_signal: float  # percentage from confidence heuristic
    layout_signal: float  # percentage from layout labels


class HandwritingDetector:
    """Detect handwriting regions using dual signals."""

    def __init__(
        self,
        line_confidence_floor: float = 0.60,
        handwriting_labels: list[str] = None,
        min_region_area: int = 500,
    ):
        self._confidence_floor = line_confidence_floor
        self._handwriting_labels = set(handwriting_labels or ["Handwriting", "Handwritten"])
        self._min_area = min_region_area

    def detect(
        self,
        lines: list[dict[str, Any]],
        layout_regions: list[dict[str, Any]],
    ) -> HandwritingResult:
        """Detect handwriting from OCR lines and layout regions.

        Args:
            lines: List of dicts with 'confidence' and 'bbox' [x1, y1, x2, y2] keys.
            layout_regions: List of dicts with 'label' and 'bbox' keys from layout detection.

        Returns:
            HandwritingResult with percentage and flagged regions.
        """
        if not lines and not layout_regions:
            return HandwritingResult(
                handwriting_percentage=0.0,
                handwriting_regions=[],
                confidence_signal=0.0,
                layout_signal=0.0,
            )

        # Signal 1: Confidence heuristic
        confidence_regions, confidence_signal, total_line_area = self._confidence_signal(lines)

        # Signal 2: Layout label matching
        layout_regions_found, layout_signal = self._layout_signal(layout_regions, total_line_area)

        # Combine: take max of both signals
        handwriting_pct = max(confidence_signal, layout_signal)

        # Merge all detected regions, filter by min area
        all_regions = []
        seen_bboxes = set()
        for r in confidence_regions + layout_regions_found:
            bbox_key = r.bbox
            if bbox_key not in seen_bboxes and r.area >= self._min_area:
                all_regions.append(r)
                seen_bboxes.add(bbox_key)

        return HandwritingResult(
            handwriting_percentage=handwriting_pct,
            handwriting_regions=all_regions,
            confidence_signal=confidence_signal,
            layout_signal=layout_signal,
        )

    def _confidence_signal(
        self, lines: list[dict[str, Any]]
    ) -> tuple[list[HandwritingRegion], float, float]:
        """Signal 1: Flag lines with confidence below floor."""
        if not lines:
            return [], 0.0, 0.0

        total_area = 0.0
        low_conf_area = 0.0
        regions = []

        for line in lines:
            bbox = line.get("bbox", [0, 0, 0, 0])
            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
            area = abs((x2 - x1) * (y2 - y1))
            total_area += area

            if line.get("confidence", 1.0) < self._confidence_floor:
                low_conf_area += area
                regions.append(HandwritingRegion(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    signal="confidence",
                    area=area,
                ))

        signal = low_conf_area / total_area if total_area > 0 else 0.0
        return regions, signal, total_area

    def _layout_signal(
        self, layout_regions: list[dict[str, Any]], total_line_area: float
    ) -> tuple[list[HandwritingRegion], float]:
        """Signal 2: Match layout labels against handwriting label set."""
        if not layout_regions:
            return [], 0.0

        hw_area = 0.0
        regions = []

        # Calculate total layout area for normalization if no line area available
        total_layout_area = 0.0
        for region in layout_regions:
            bbox = region.get("bbox", [0, 0, 0, 0])
            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
            area = abs((x2 - x1) * (y2 - y1))
            total_layout_area += area

            if region.get("label", "") in self._handwriting_labels:
                hw_area += area
                regions.append(HandwritingRegion(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    signal="layout",
                    area=area,
                ))

        # Normalize against line area (preferred) or layout area
        ref_area = total_line_area if total_line_area > 0 else total_layout_area
        signal = hw_area / ref_area if ref_area > 0 else 0.0
        return regions, signal
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_handwriting_detector.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/core/engines/handwriting_detector.py tests/test_handwriting_detector.py
git commit -m "feat: add dual-signal handwriting detector (confidence + layout labels)"
```

---

### Task 9: VLM Provider Base + Implementations

**Files:**
- Create: `src/ocr_service/core/engines/vlm_providers/__init__.py`
- Create: `src/ocr_service/core/engines/vlm_providers/base.py`
- Create: `src/ocr_service/core/engines/vlm_providers/gpt4o.py`
- Create: `src/ocr_service/core/engines/vlm_providers/claude_provider.py`
- Create: `src/ocr_service/core/engines/vlm_providers/gemini.py`
- Create: `tests/test_vlm_providers.py`

- [ ] **Step 1: Write failing tests for VLM providers**

Create `tests/test_vlm_providers.py`:

```python
"""Tests for VLM provider implementations."""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock


@pytest.fixture
def sample_image():
    return np.zeros((100, 200, 3), dtype=np.uint8)


def test_provider_base_interface():
    from ocr_service.core.engines.vlm_providers.base import VLMProviderBase, VLMResult
    # Verify abstract methods exist
    assert hasattr(VLMProviderBase, "recognize_region")
    assert hasattr(VLMProviderBase, "is_available")


def test_vlm_result_dataclass():
    from ocr_service.core.engines.vlm_providers.base import VLMResult
    result = VLMResult(text="Hello", confidence=0.9, provider="gpt-4o", processing_time=0.5)
    assert result.text == "Hello"
    assert result.provider == "gpt-4o"


@pytest.mark.asyncio
async def test_gpt4o_provider_recognize(sample_image):
    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
        from ocr_service.core.engines.vlm_providers.gpt4o import GPT4oProvider
        provider = GPT4oProvider(model="gpt-4o", max_tokens=4096, timeout=30)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Extracted text"

        with patch.object(provider, "_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            result = await provider.recognize_region(sample_image, "Extract text")
            assert result.text == "Extracted text"
            assert result.provider == "gpt-4o"


def test_gpt4o_not_available_without_key():
    with patch.dict("os.environ", {}, clear=True):
        from ocr_service.core.engines.vlm_providers.gpt4o import GPT4oProvider
        provider = GPT4oProvider(model="gpt-4o")
        # Remove key from env if present
        import os
        os.environ.pop("OPENAI_API_KEY", None)
        assert provider.is_available() is False


@pytest.mark.asyncio
async def test_claude_provider_recognize(sample_image):
    with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
        from ocr_service.core.engines.vlm_providers.claude_provider import ClaudeProvider
        provider = ClaudeProvider(model="claude-sonnet-4-20250514", max_tokens=4096, timeout=30)

        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Claude extracted")]

        with patch.object(provider, "_client") as mock_client:
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            result = await provider.recognize_region(sample_image, "Extract text")
            assert result.text == "Claude extracted"
            assert result.provider == "claude"


@pytest.mark.asyncio
async def test_gemini_provider_recognize(sample_image):
    with patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}):
        from ocr_service.core.engines.vlm_providers.gemini import GeminiProvider
        provider = GeminiProvider(model="gemini-2.0-flash", max_tokens=4096, timeout=30)

        mock_response = MagicMock()
        mock_response.text = "Gemini extracted"

        with patch.object(provider, "_model") as mock_model:
            mock_model.generate_content_async = AsyncMock(return_value=mock_response)
            result = await provider.recognize_region(sample_image, "Extract text")
            assert result.text == "Gemini extracted"
            assert result.provider == "gemini"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_vlm_providers.py -v`
Expected: FAIL

- [ ] **Step 3: Create VLM provider base**

Create `src/ocr_service/core/engines/vlm_providers/__init__.py`:

```python
"""VLM (Vision Language Model) providers for handwriting OCR."""
from .base import VLMProviderBase, VLMResult

__all__ = ["VLMProviderBase", "VLMResult"]
```

Create `src/ocr_service/core/engines/vlm_providers/base.py`:

```python
"""Base class for VLM providers."""
import base64
import io
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class VLMResult:
    """Result from a VLM provider."""
    text: str
    confidence: float
    provider: str
    processing_time: float


class VLMProviderBase(ABC):
    """Abstract base for VLM providers (GPT-4o, Claude, Gemini)."""

    def __init__(self, model: str = "", max_tokens: int = 4096, timeout: int = 30):
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout

    @abstractmethod
    async def recognize_region(self, image: np.ndarray, prompt: str) -> VLMResult:
        """Send a cropped region image to the VLM and extract text."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is configured and ready."""
        ...

    @staticmethod
    def _image_to_base64(image: np.ndarray) -> str:
        """Convert numpy array to base64-encoded PNG string."""
        pil_image = Image.fromarray(image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
```

- [ ] **Step 4: Implement GPT-4o provider**

Create `src/ocr_service/core/engines/vlm_providers/gpt4o.py`:

```python
"""GPT-4o VLM provider for handwriting OCR."""
import logging
import os
import time

import numpy as np

from .base import VLMProviderBase, VLMResult

logger = logging.getLogger(__name__)


class GPT4oProvider(VLMProviderBase):
    """GPT-4o vision provider."""

    def __init__(self, model: str = "gpt-4o", max_tokens: int = 4096, timeout: int = 30):
        super().__init__(model=model, max_tokens=max_tokens, timeout=timeout)
        self._client = None
        if self.is_available():
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(timeout=self.timeout)
            except ImportError:
                logger.warning("openai package not installed")

    def is_available(self) -> bool:
        return bool(os.environ.get("OPENAI_API_KEY"))

    async def recognize_region(self, image: np.ndarray, prompt: str) -> VLMResult:
        start = time.time()
        b64_image = self._image_to_base64(image)

        response = await self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}"}},
                ],
            }],
        )

        text = response.choices[0].message.content or ""
        return VLMResult(
            text=text.strip(),
            confidence=0.85,  # VLM providers don't return confidence; use default
            provider="gpt-4o",
            processing_time=time.time() - start,
        )
```

- [ ] **Step 5: Implement Claude provider**

Create `src/ocr_service/core/engines/vlm_providers/claude_provider.py`:

```python
"""Claude VLM provider for handwriting OCR."""
import logging
import os
import time

import numpy as np

from .base import VLMProviderBase, VLMResult

logger = logging.getLogger(__name__)


class ClaudeProvider(VLMProviderBase):
    """Anthropic Claude vision provider."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", max_tokens: int = 4096, timeout: int = 30):
        super().__init__(model=model, max_tokens=max_tokens, timeout=timeout)
        self._client = None
        if self.is_available():
            try:
                from anthropic import AsyncAnthropic
                self._client = AsyncAnthropic(timeout=self.timeout)
            except ImportError:
                logger.warning("anthropic package not installed")

    def is_available(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    async def recognize_region(self, image: np.ndarray, prompt: str) -> VLMResult:
        start = time.time()
        b64_image = self._image_to_base64(image)

        response = await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_image}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )

        text = response.content[0].text if response.content else ""
        return VLMResult(
            text=text.strip(),
            confidence=0.85,
            provider="claude",
            processing_time=time.time() - start,
        )
```

- [ ] **Step 6: Implement Gemini provider**

Create `src/ocr_service/core/engines/vlm_providers/gemini.py`:

```python
"""Google Gemini VLM provider for handwriting OCR."""
import logging
import os
import time

import numpy as np
from PIL import Image

from .base import VLMProviderBase, VLMResult

logger = logging.getLogger(__name__)


class GeminiProvider(VLMProviderBase):
    """Google Gemini vision provider."""

    def __init__(self, model: str = "gemini-2.0-flash", max_tokens: int = 4096, timeout: int = 30):
        super().__init__(model=model, max_tokens=max_tokens, timeout=timeout)
        self._model = None
        if self.is_available():
            try:
                import google.generativeai as genai
                genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
                self._model = genai.GenerativeModel(self.model)
            except ImportError:
                logger.warning("google-generativeai package not installed")

    def is_available(self) -> bool:
        return bool(os.environ.get("GOOGLE_API_KEY"))

    async def recognize_region(self, image: np.ndarray, prompt: str) -> VLMResult:
        start = time.time()
        pil_image = Image.fromarray(image)

        response = await self._model.generate_content_async(
            [prompt, pil_image],
            generation_config={"max_output_tokens": self.max_tokens},
        )

        text = response.text or ""
        return VLMResult(
            text=text.strip(),
            confidence=0.85,
            provider="gemini",
            processing_time=time.time() - start,
        )
```

- [ ] **Step 7: Run tests to verify they pass**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_vlm_providers.py -v`
Expected: ALL PASS

- [ ] **Step 8: Commit**

```bash
git add src/ocr_service/core/engines/vlm_providers/ tests/test_vlm_providers.py
git commit -m "feat: add VLM provider implementations (GPT-4o, Claude, Gemini)"
```

---

### Task 10: VLM Router + VLM Engine

**Files:**
- Create: `src/ocr_service/core/engines/vlm_router.py`
- Create: `src/ocr_service/core/engines/vlm_engine.py`
- Create: `tests/test_vlm_router.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_vlm_router.py`:

```python
"""Tests for VLM routing and VLM engine wrapper."""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock


def test_router_selects_primary_provider():
    from ocr_service.core.engines.vlm_router import VLMRouter
    from ocr_service.core.config.pipeline_config import VLMRoutingRule, VLMProviderConfig

    providers = {
        "gpt-4o": VLMProviderConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o"),
        "claude": VLMProviderConfig(api_key_env="ANTHROPIC_API_KEY", model="claude-sonnet-4-20250514"),
    }
    rules = {
        "prescription": VLMRoutingRule(primary="claude", fallback=["gpt-4o"]),
        "default": VLMRoutingRule(primary="gpt-4o", fallback=["claude"]),
    }
    router = VLMRouter(providers_config=providers, routing_rules=rules)

    selected = router.select_provider("prescription")
    assert selected == "claude"


def test_router_uses_default_for_unknown_type():
    from ocr_service.core.engines.vlm_router import VLMRouter
    from ocr_service.core.config.pipeline_config import VLMRoutingRule, VLMProviderConfig

    providers = {
        "gpt-4o": VLMProviderConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o"),
    }
    rules = {
        "default": VLMRoutingRule(primary="gpt-4o", fallback=[]),
    }
    router = VLMRouter(providers_config=providers, routing_rules=rules)

    selected = router.select_provider("unknown_doc_type")
    assert selected == "gpt-4o"


def test_router_returns_fallback_chain():
    from ocr_service.core.engines.vlm_router import VLMRouter
    from ocr_service.core.config.pipeline_config import VLMRoutingRule, VLMProviderConfig

    providers = {
        "gpt-4o": VLMProviderConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o"),
        "claude": VLMProviderConfig(api_key_env="ANTHROPIC_API_KEY", model="claude-sonnet-4-20250514"),
        "gemini": VLMProviderConfig(api_key_env="GOOGLE_API_KEY", model="gemini-2.0-flash"),
    }
    rules = {
        "medical_handwriting": VLMRoutingRule(primary="claude", fallback=["gpt-4o", "gemini"]),
        "default": VLMRoutingRule(primary="gpt-4o", fallback=[]),
    }
    router = VLMRouter(providers_config=providers, routing_rules=rules)

    chain = router.get_provider_chain("medical_handwriting")
    assert chain == ["claude", "gpt-4o", "gemini"]


def test_vlm_engine_initialization():
    from ocr_service.core.engines.vlm_engine import VLMEngine
    from ocr_service.core.config.pipeline_config import VLMConfig

    vlm_config = VLMConfig(enabled=True, providers={}, routing_rules={})
    engine = VLMEngine(vlm_config=vlm_config)
    assert engine.initialize() is True
    assert engine.is_available() is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_vlm_router.py -v`
Expected: FAIL

- [ ] **Step 3: Implement VLMRouter**

Create `src/ocr_service/core/engines/vlm_router.py`:

```python
"""Best-for-task VLM provider routing based on YAML rules."""
import logging
from typing import Optional

from ..config.pipeline_config import VLMProviderConfig, VLMRoutingRule

logger = logging.getLogger(__name__)


class VLMRouter:
    """Select VLM provider based on document type and routing rules."""

    def __init__(
        self,
        providers_config: dict[str, VLMProviderConfig],
        routing_rules: dict[str, VLMRoutingRule],
    ):
        self._providers_config = providers_config
        self._routing_rules = routing_rules

    def select_provider(self, document_type: str) -> str:
        """Select primary provider for a document type."""
        rule = self._routing_rules.get(document_type)
        if not rule:
            rule = self._routing_rules.get("default")
        if not rule:
            # Fallback to first available provider
            return next(iter(self._providers_config), "")
        return rule.primary

    def get_provider_chain(self, document_type: str) -> list[str]:
        """Get ordered list of providers to try (primary + fallbacks)."""
        rule = self._routing_rules.get(document_type)
        if not rule:
            rule = self._routing_rules.get("default")
        if not rule:
            return list(self._providers_config.keys())
        chain = [rule.primary] + list(rule.fallback)
        return chain

    def get_provider_config(self, provider_name: str) -> Optional[VLMProviderConfig]:
        """Get configuration for a specific provider."""
        return self._providers_config.get(provider_name)
```

- [ ] **Step 4: Implement VLMEngine**

Create `src/ocr_service/core/engines/vlm_engine.py`:

```python
"""VLM Engine — OCREngine adapter wrapping VLM providers."""
import asyncio
import logging
import time
from typing import Any, Optional, Union
from pathlib import Path

import numpy as np

from . import OCREngineType
from .engine_manager import OCREngine
from .vlm_router import VLMRouter
from .vlm_providers.base import VLMProviderBase, VLMResult
from ..config.pipeline_config import VLMConfig

logger = logging.getLogger(__name__)


class VLMEngine(OCREngine):
    """OCREngine adapter for VLM providers.

    Delegates to VLMProviderBase implementations via VLMRouter.
    """

    def __init__(self, vlm_config: VLMConfig = None):
        super().__init__(engine_type=OCREngineType.VLM, config={})
        self._vlm_config = vlm_config or VLMConfig()
        self._router: Optional[VLMRouter] = None
        self._providers: dict[str, VLMProviderBase] = {}

    def initialize(self) -> bool:
        if not self._vlm_config.enabled:
            logger.info("VLM engine disabled in config")
            return False

        self._router = VLMRouter(
            providers_config=self._vlm_config.providers,
            routing_rules=self._vlm_config.routing_rules,
        )

        # Lazy-initialize providers only when first used
        self.is_initialized = True
        logger.info("VLM engine initialized with router")
        return True

    def process_image(self, image: Any) -> Any:
        """Not used directly — use recognize_region() for individual regions."""
        raise NotImplementedError("VLMEngine processes regions, not full images. Use recognize_region().")

    async def recognize_region(
        self,
        image: np.ndarray,
        prompt: str,
        document_type: str = "default",
        retry_count: int = 2,
    ) -> VLMResult:
        """Send a cropped region to the best VLM provider with fallback.

        Args:
            image: Cropped region as numpy array.
            prompt: Text extraction prompt.
            document_type: Document type for routing rule matching.
            retry_count: Number of retries per provider before trying next.

        Returns:
            VLMResult from the first successful provider.
        """
        if not self.is_initialized or not self._router:
            raise RuntimeError("VLM engine not initialized")

        chain = self._router.get_provider_chain(document_type)

        for provider_name in chain:
            provider = self._get_or_create_provider(provider_name)
            if not provider or not provider.is_available():
                logger.warning(f"VLM provider '{provider_name}' not available, trying next")
                continue

            for attempt in range(retry_count + 1):
                try:
                    result = await provider.recognize_region(image, prompt)
                    return result
                except Exception as e:
                    logger.warning(f"VLM provider '{provider_name}' attempt {attempt+1} failed: {e}")
                    if attempt < retry_count:
                        continue
                    break

        # All providers failed
        raise RuntimeError(f"All VLM providers failed for document_type='{document_type}'")

    def _get_or_create_provider(self, provider_name: str) -> Optional[VLMProviderBase]:
        """Lazy-load a VLM provider instance."""
        if provider_name in self._providers:
            return self._providers[provider_name]

        config = self._router.get_provider_config(provider_name)
        if not config:
            return None

        provider = self._create_provider(provider_name, config)
        if provider:
            self._providers[provider_name] = provider
        return provider

    def _create_provider(self, name: str, config: Any) -> Optional[VLMProviderBase]:
        """Create a provider instance by name."""
        try:
            if "gpt" in name.lower() or "openai" in name.lower():
                from .vlm_providers.gpt4o import GPT4oProvider
                return GPT4oProvider(model=config.model, max_tokens=config.max_tokens, timeout=config.timeout)
            elif "claude" in name.lower() or "anthropic" in name.lower():
                from .vlm_providers.claude_provider import ClaudeProvider
                return ClaudeProvider(model=config.model, max_tokens=config.max_tokens, timeout=config.timeout)
            elif "gemini" in name.lower() or "google" in name.lower():
                from .vlm_providers.gemini import GeminiProvider
                return GeminiProvider(model=config.model, max_tokens=config.max_tokens, timeout=config.timeout)
            else:
                logger.warning(f"Unknown VLM provider: {name}")
                return None
        except Exception as e:
            logger.warning(f"Failed to create VLM provider '{name}': {e}")
            return None

    def cleanup(self):
        self._providers.clear()
        self._router = None
        self.is_initialized = False
        logger.info("VLM engine cleaned up")
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_vlm_router.py -v`
Expected: ALL PASS

- [ ] **Step 6: Commit**

```bash
git add src/ocr_service/core/engines/vlm_router.py src/ocr_service/core/engines/vlm_engine.py tests/test_vlm_router.py
git commit -m "feat: add VLM router (best-for-task routing) and VLM engine adapter"
```

---

### Task 11: Region Stitcher

**Files:**
- Create: `src/ocr_service/core/orchestrator/region_stitcher.py`
- Create: `tests/test_region_stitcher.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_region_stitcher.py`:

```python
"""Tests for region stitcher — merge multi-source results in reading order."""
import pytest
from ocr_service.core.orchestrator.data_types import RegionResult


def _region(bbox, text, source="surya", confidence=0.9):
    return RegionResult(bbox=bbox, text=text, source=source, confidence=confidence,
                        region_type="printed", low_confidence_warning=False)


def test_single_column_reading_order():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    regions = [
        _region((10, 50, 200, 70), "Second line"),
        _region((10, 10, 200, 30), "First line"),
        _region((10, 90, 200, 110), "Third line"),
    ]
    result = stitcher.stitch(regions)
    assert result == "First line\nSecond line\nThird line"


def test_two_column_layout():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    regions = [
        _region((10, 10, 200, 30), "Col1 Row1"),
        _region((300, 10, 500, 30), "Col2 Row1"),
        _region((10, 50, 200, 70), "Col1 Row2"),
        _region((300, 50, 500, 70), "Col2 Row2"),
    ]
    result = stitcher.stitch(regions)
    lines = result.split("\n")
    # Same row: left before right
    assert lines[0] == "Col1 Row1"
    assert lines[1] == "Col2 Row1"
    assert lines[2] == "Col1 Row2"
    assert lines[3] == "Col2 Row2"


def test_overlapping_regions_higher_confidence_wins():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    regions = [
        _region((10, 10, 200, 30), "Surya text", source="surya", confidence=0.70),
        _region((10, 10, 200, 30), "VLM text", source="vlm", confidence=0.90),
    ]
    result = stitcher.stitch(regions)
    assert "VLM text" in result
    assert "Surya text" not in result


def test_empty_regions():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    result = stitcher.stitch([])
    assert result == ""


def test_mixed_sources():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    regions = [
        _region((10, 10, 200, 30), "Printed text", source="surya"),
        _region((10, 50, 200, 70), "Handwritten", source="vlm"),
    ]
    result = stitcher.stitch(regions)
    assert "Printed text" in result
    assert "Handwritten" in result
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_region_stitcher.py -v`
Expected: FAIL

- [ ] **Step 3: Implement RegionStitcher**

Create `src/ocr_service/core/orchestrator/region_stitcher.py`:

```python
"""Region stitcher — merge multi-source OCR results in reading order."""
import logging
from typing import Optional

from .data_types import RegionResult

logger = logging.getLogger(__name__)


class RegionStitcher:
    """Merge region results from multiple engines into reading-order text.

    Reading order: group regions into rows by y-coordinate clustering,
    then sort left-to-right within each row.
    """

    def stitch(self, regions: list[RegionResult]) -> str:
        """Stitch regions into reading-order text.

        Args:
            regions: List of RegionResult from various engines.

        Returns:
            Full text in reading order, newline-separated.
        """
        if not regions:
            return ""

        # Deduplicate overlapping regions — higher confidence wins
        deduped = self._deduplicate(regions)

        # Sort into reading order
        sorted_regions = self._sort_reading_order(deduped)

        return "\n".join(r.text for r in sorted_regions if r.text.strip())

    def _deduplicate(self, regions: list[RegionResult]) -> list[RegionResult]:
        """Remove overlapping regions, keeping the higher-confidence one."""
        if len(regions) <= 1:
            return list(regions)

        # Sort by confidence descending so higher confidence is kept
        sorted_by_conf = sorted(regions, key=lambda r: r.confidence, reverse=True)
        kept: list[RegionResult] = []

        for region in sorted_by_conf:
            if not any(self._overlaps(region.bbox, k.bbox) for k in kept):
                kept.append(region)

        return kept

    def _overlaps(self, bbox1: tuple, bbox2: tuple, threshold: float = 0.7) -> bool:
        """Check if two bboxes overlap significantly (IoU-like)."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        if x2 <= x1 or y2 <= y1:
            return False

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        smaller_area = min(area1, area2)

        if smaller_area <= 0:
            return False

        return (intersection / smaller_area) >= threshold

    def _sort_reading_order(self, regions: list[RegionResult]) -> list[RegionResult]:
        """Sort regions top-to-bottom, left-to-right with row clustering."""
        if not regions:
            return []

        # Compute median line height for row clustering tolerance
        heights = [(r.bbox[3] - r.bbox[1]) for r in regions]
        median_height = sorted(heights)[len(heights) // 2] if heights else 20

        # Group into rows: regions with similar y-center (within median_height/2)
        rows: list[list[RegionResult]] = []
        sorted_by_y = sorted(regions, key=lambda r: (r.bbox[1] + r.bbox[3]) / 2)

        for region in sorted_by_y:
            y_center = (region.bbox[1] + region.bbox[3]) / 2
            placed = False
            for row in rows:
                row_y_center = sum((r.bbox[1] + r.bbox[3]) / 2 for r in row) / len(row)
                if abs(y_center - row_y_center) <= median_height / 2:
                    row.append(region)
                    placed = True
                    break
            if not placed:
                rows.append([region])

        # Sort rows by average y, then sort within each row by x
        rows.sort(key=lambda row: sum((r.bbox[1] + r.bbox[3]) / 2 for r in row) / len(row))
        result = []
        for row in rows:
            row.sort(key=lambda r: r.bbox[0])
            result.extend(row)

        return result
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_region_stitcher.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/core/orchestrator/region_stitcher.py tests/test_region_stitcher.py
git commit -m "feat: add region stitcher for reading-order text merging"
```

---

### Task 12: PaddleOCR Stub Engine

**Files:**
- Modify: `src/ocr_service/core/engines/paddleocr_engine.py` (or create if restructured)
- Create: `tests/test_paddle_stub.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_paddle_stub.py`:

```python
"""Tests for PaddleOCR stub engine."""
import pytest


def test_paddle_stub_initialize_returns_false():
    from ocr_service.core.engines.paddle_engine import PaddleOCRStubEngine
    engine = PaddleOCRStubEngine()
    assert engine.initialize() is False


def test_paddle_stub_process_image_raises():
    from ocr_service.core.engines.paddle_engine import PaddleOCRStubEngine
    engine = PaddleOCRStubEngine()
    with pytest.raises(NotImplementedError, match="PaddleOCR v5 integration pending"):
        engine.process_image(None)


def test_paddle_stub_cleanup_no_error():
    from ocr_service.core.engines.paddle_engine import PaddleOCRStubEngine
    engine = PaddleOCRStubEngine()
    engine.cleanup()  # Should not raise
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_paddle_stub.py -v`
Expected: FAIL

- [ ] **Step 3: Create PaddleOCR stub**

Create `src/ocr_service/core/engines/paddle_engine.py`:

```python
"""PaddleOCR stub engine — disabled by default, full implementation pending."""
import logging
from typing import Any

from . import OCREngineType
from .engine_manager import OCREngine

logger = logging.getLogger(__name__)


class PaddleOCRStubEngine(OCREngine):
    """Stub for PaddleOCR v5 — slot between Surya and VLM in pipeline."""

    def __init__(self, config: dict[str, Any] = None):
        super().__init__(engine_type=OCREngineType.PADDLE, config=config or {})

    def initialize(self) -> bool:
        logger.info("PaddleOCR v5 integration pending — stub engine, not initializing")
        return False

    def process_image(self, image: Any) -> Any:
        raise NotImplementedError("PaddleOCR v5 integration pending")

    def cleanup(self):
        self.is_initialized = False
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_paddle_stub.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/core/engines/paddle_engine.py tests/test_paddle_stub.py
git commit -m "feat: add PaddleOCR v5 stub engine (disabled, NotImplementedError)"
```

---

## Chunk 3: Surya Per-Line Text + DocumentRouter + Integration

### Task 13: Expose Per-Line Text from SuryaEngine

**Files:**
- Modify: `src/ocr_service/core/engines/surya_engine.py`
- Test: `tests/test_surya_engine.py`

The current `SuryaOCRResult` only stores concatenated text and average confidence. The `DocumentRouter` needs per-line text and confidence to build `RegionResult` objects for the stitcher. Add `line_texts` and `line_confidences` fields.

- [ ] **Step 1: Write failing test**

Add to `tests/test_surya_engine.py`:

```python
def test_recognize_text_returns_per_line_data(mock_surya_predictors):
    """Test that SuryaOCRResult includes per-line text and confidence."""
    from ocr_service.core.engines.surya_engine import SuryaEngine, SuryaOCRResult

    mock_pred = _make_mock_prediction([
        _make_mock_text_line("Line One", 0.95, (10, 20, 300, 40)),
        _make_mock_text_line("Line Two", 0.88, (10, 50, 250, 70)),
    ])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    result = engine.recognize_text(image)

    assert result.line_texts == ["Line One", "Line Two"]
    assert result.line_confidences == [0.95, 0.88]
    assert len(result.line_texts) == len(result.line_bboxes)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_surya_engine.py::test_recognize_text_returns_per_line_data -v`
Expected: FAIL (SuryaOCRResult has no `line_texts` or `line_confidences` attribute)

- [ ] **Step 3: Add per-line fields to SuryaOCRResult and populate them**

In `src/ocr_service/core/engines/surya_engine.py`:

Add to `SuryaOCRResult` dataclass (around line 30):
```python
@dataclass
class SuryaOCRResult:
    """Result from Surya OCR processing."""
    text: str
    confidence: float
    processing_time: float
    line_bboxes: List[List[int]] = field(default_factory=list)
    line_texts: List[str] = field(default_factory=list)
    line_confidences: List[float] = field(default_factory=list)
    layout_info: Optional[Dict[str, Any]] = None
    reading_order: Optional[List[int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

In `recognize_text()`, after line 156 (`line_bboxes = [line.bbox for line in lines]`), add:
```python
line_texts = [line.text for line in lines]
line_confidences = [line.confidence for line in lines]
```

In the `return SuryaOCRResult(...)` at line 179, add:
```python
line_texts=line_texts,
line_confidences=line_confidences,
```

Also update the empty result return (line 146) to include:
```python
line_texts=[],
line_confidences=[],
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_surya_engine.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/core/engines/surya_engine.py tests/test_surya_engine.py
git commit -m "feat: expose per-line text and confidence from SuryaEngine"
```

---

### Task 14: DocumentRouter — Main Pipeline Orchestrator

**Files:**
- Create: `src/ocr_service/core/orchestrator/document_router.py`
- Create: `tests/test_document_router.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_document_router.py`:

```python
"""Tests for DocumentRouter — main pipeline orchestrator."""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock
from pathlib import Path


@pytest.fixture
def pipeline_config():
    """Create a PipelineConfig for testing."""
    from ocr_service.core.config.pipeline_config import (
        PipelineConfig, PipelineSettings, EnginesConfig,
        PyMuPDFConfig, SuryaConfig, PaddleConfig, VLMConfig,
        SimpleEngineConfig, VLMProviderConfig, VLMRoutingRule,
    )
    return PipelineConfig(
        pipeline=PipelineSettings(
            confidence_threshold=0.85,
            handwriting_threshold=0.10,
            line_confidence_floor=0.60,
            max_vlm_regions=10,
            min_region_area=500,
            vlm_dry_run=False,
            vlm_retry_count=2,
        ),
        engines=EnginesConfig(
            pymupdf=PyMuPDFConfig(enabled=True),
            surya=SuryaConfig(enabled=True),
            paddle=PaddleConfig(enabled=False),
            vlm=VLMConfig(
                enabled=True,
                providers={"gpt-4o": VLMProviderConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o")},
                routing_rules={"default": VLMRoutingRule(primary="gpt-4o", fallback=[])},
            ),
            tesseract=SimpleEngineConfig(enabled=False),
            easyocr=SimpleEngineConfig(enabled=False),
        ),
    )


def test_router_initializes(pipeline_config):
    from ocr_service.core.orchestrator.document_router import DocumentRouter

    with patch("ocr_service.core.orchestrator.document_router.PyMuPDFEngine") as MockPyMuPDF, \
         patch("ocr_service.core.orchestrator.document_router.SuryaEngine") as MockSurya, \
         patch("ocr_service.core.orchestrator.document_router.VLMEngine") as MockVLM:
        MockPyMuPDF.return_value.initialize.return_value = True
        MockSurya.return_value.initialize.return_value = True
        MockVLM.return_value.initialize.return_value = True

        router = DocumentRouter(pipeline_config)
        assert router.initialize() is True


def test_router_processes_digital_pdf(pipeline_config):
    from ocr_service.core.orchestrator.document_router import DocumentRouter
    from ocr_service.core.orchestrator.data_types import PageClassification

    with patch("ocr_service.core.orchestrator.document_router.PyMuPDFEngine") as MockPyMuPDF, \
         patch("ocr_service.core.orchestrator.document_router.SuryaEngine") as MockSurya, \
         patch("ocr_service.core.orchestrator.document_router.VLMEngine") as MockVLM:

        # PyMuPDF returns all digital pages
        MockPyMuPDF.return_value.initialize.return_value = True
        MockPyMuPDF.return_value.classify_document.return_value = [
            PageClassification(page_number=0, is_digital=True, text="Digital content here" * 5, image=None),
        ]
        MockSurya.return_value.initialize.return_value = True
        MockVLM.return_value.initialize.return_value = True

        router = DocumentRouter(pipeline_config)
        router.initialize()
        result = router.process_document("/fake/doc.pdf")

        assert len(result.pages) == 1
        assert "Digital content" in result.pages[0].full_text
        assert "pymupdf" in result.pages[0].processing_sources


def test_router_routes_scanned_to_surya(pipeline_config):
    from ocr_service.core.orchestrator.document_router import DocumentRouter
    from ocr_service.core.orchestrator.data_types import PageClassification

    fake_image = np.zeros((600, 800, 3), dtype=np.uint8)

    with patch("ocr_service.core.orchestrator.document_router.PyMuPDFEngine") as MockPyMuPDF, \
         patch("ocr_service.core.orchestrator.document_router.SuryaEngine") as MockSurya, \
         patch("ocr_service.core.orchestrator.document_router.VLMEngine") as MockVLM, \
         patch("ocr_service.core.orchestrator.document_router.HandwritingDetector") as MockHW:

        MockPyMuPDF.return_value.initialize.return_value = True
        MockPyMuPDF.return_value.classify_document.return_value = [
            PageClassification(page_number=0, is_digital=False, text=None, image=fake_image),
        ]

        # Surya returns high confidence (no handwriting) with per-line data
        mock_surya_result = MagicMock()
        mock_surya_result.text = "Printed text from scan"
        mock_surya_result.confidence = 0.95
        mock_surya_result.line_bboxes = [[10, 10, 200, 30]]
        mock_surya_result.line_texts = ["Printed text from scan"]
        mock_surya_result.line_confidences = [0.95]
        mock_surya_result.layout_info = {"regions": [{"label": "Text", "bbox": [10, 10, 200, 30]}]}
        mock_surya_result.processing_time = 0.5
        MockSurya.return_value.initialize.return_value = True
        MockSurya.return_value.recognize_text.return_value = mock_surya_result

        # No handwriting detected
        from ocr_service.core.engines.handwriting_detector import HandwritingResult
        MockHW.return_value.detect.return_value = HandwritingResult(
            handwriting_percentage=0.0, handwriting_regions=[],
            confidence_signal=0.0, layout_signal=0.0,
        )

        MockVLM.return_value.initialize.return_value = True

        router = DocumentRouter(pipeline_config)
        router.initialize()
        result = router.process_document("/fake/scan.pdf")

        assert len(result.pages) == 1
        assert "Printed text from scan" in result.pages[0].full_text
        assert "surya" in result.pages[0].processing_sources


def test_router_dry_run_skips_vlm(pipeline_config):
    """When vlm_dry_run=True, log but don't call VLM."""
    pipeline_config.pipeline.vlm_dry_run = True

    from ocr_service.core.orchestrator.document_router import DocumentRouter
    from ocr_service.core.orchestrator.data_types import PageClassification

    fake_image = np.zeros((600, 800, 3), dtype=np.uint8)

    with patch("ocr_service.core.orchestrator.document_router.PyMuPDFEngine") as MockPyMuPDF, \
         patch("ocr_service.core.orchestrator.document_router.SuryaEngine") as MockSurya, \
         patch("ocr_service.core.orchestrator.document_router.VLMEngine") as MockVLM, \
         patch("ocr_service.core.orchestrator.document_router.HandwritingDetector") as MockHW:

        MockPyMuPDF.return_value.initialize.return_value = True
        MockPyMuPDF.return_value.classify_document.return_value = [
            PageClassification(page_number=0, is_digital=False, text=None, image=fake_image),
        ]

        mock_surya_result = MagicMock()
        mock_surya_result.text = "Handwritten text"
        mock_surya_result.confidence = 0.50
        mock_surya_result.line_bboxes = [[10, 10, 200, 30]]
        mock_surya_result.line_texts = ["Handwritten text"]
        mock_surya_result.line_confidences = [0.50]
        mock_surya_result.layout_info = {"regions": []}
        mock_surya_result.processing_time = 0.5
        MockSurya.return_value.initialize.return_value = True
        MockSurya.return_value.recognize_text.return_value = mock_surya_result

        from ocr_service.core.engines.handwriting_detector import HandwritingResult, HandwritingRegion
        MockHW.return_value.detect.return_value = HandwritingResult(
            handwriting_percentage=0.50,
            handwriting_regions=[HandwritingRegion(bbox=(10, 10, 200, 30), signal="confidence", area=5700)],
            confidence_signal=0.50, layout_signal=0.0,
        )

        MockVLM.return_value.initialize.return_value = True

        router = DocumentRouter(pipeline_config)
        router.initialize()
        result = router.process_document("/fake/handwritten.pdf")

        # VLM should NOT have been called (dry run)
        MockVLM.return_value.recognize_region.assert_not_called()
        # Should still have result from Surya
        assert len(result.pages) == 1
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_document_router.py -v`
Expected: FAIL

- [ ] **Step 3: Implement DocumentRouter**

Create `src/ocr_service/core/orchestrator/document_router.py`:

```python
"""DocumentRouter — main pipeline orchestrator for OCR routing.

Flow: PyMuPDF (classify) → Surya (scanned pages) → VLM (handwriting regions) → Stitch
"""
import asyncio
import logging
import time
from typing import Any, Optional

import numpy as np

from ..config.pipeline_config import PipelineConfig
from ..engines.pymupdf_engine import PyMuPDFEngine
from ..engines.surya_engine import SuryaEngine
from ..engines.vlm_engine import VLMEngine
from ..engines.handwriting_detector import HandwritingDetector, HandwritingResult
from .data_types import PageClassification, RegionResult, PageResult, DocumentResult
from .region_stitcher import RegionStitcher

logger = logging.getLogger(__name__)


class DocumentRouter:
    """Orchestrate the full OCR pipeline with routing decisions."""

    def __init__(self, config: PipelineConfig):
        self._config = config
        self._pymupdf: Optional[PyMuPDFEngine] = None
        self._surya: Optional[SuryaEngine] = None
        self._vlm: Optional[VLMEngine] = None
        self._hw_detector: Optional[HandwritingDetector] = None
        self._stitcher = RegionStitcher()
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize all enabled engines."""
        cfg = self._config

        # PyMuPDF
        if cfg.engines.pymupdf.enabled:
            self._pymupdf = PyMuPDFEngine(config={
                "digital_text_min_length": cfg.engines.pymupdf.digital_text_min_length,
                "image_coverage_max": cfg.engines.pymupdf.image_coverage_max,
                "render_dpi": cfg.engines.pymupdf.render_dpi,
            })
            if not self._pymupdf.initialize():
                logger.warning("PyMuPDF engine failed to initialize")
                self._pymupdf = None

        # Surya
        if cfg.engines.surya.enabled:
            self._surya = SuryaEngine()
            if not self._surya.initialize():
                logger.warning("Surya engine failed to initialize")
                self._surya = None

        # VLM
        if cfg.engines.vlm.enabled:
            self._vlm = VLMEngine(vlm_config=cfg.engines.vlm)
            if not self._vlm.initialize():
                logger.warning("VLM engine failed to initialize")
                self._vlm = None

        # Handwriting detector
        self._hw_detector = HandwritingDetector(
            line_confidence_floor=cfg.pipeline.line_confidence_floor,
            handwriting_labels=cfg.pipeline.handwriting_labels,
            min_region_area=cfg.pipeline.min_region_area,
        )

        self._initialized = True
        logger.info(f"DocumentRouter initialized. Engines: pymupdf={self._pymupdf is not None}, "
                     f"surya={self._surya is not None}, vlm={self._vlm is not None}")
        return True

    def process_document(self, pdf_path: str, document_type: str = "default") -> DocumentResult:
        """Process a document through the full pipeline.

        Args:
            pdf_path: Path to the PDF file.
            document_type: Document type for VLM routing rules.

        Returns:
            DocumentResult with all pages processed.
        """
        if not self._initialized:
            raise RuntimeError("DocumentRouter not initialized")

        start_time = time.time()
        engine_stats: dict[str, Any] = {}

        # Stage 1: PyMuPDF classification
        page_classifications = self._classify_pages(pdf_path)

        # Process each page
        page_results: list[PageResult] = []
        for page_cls in page_classifications:
            if page_cls.is_digital:
                # Digital page — text already extracted by PyMuPDF
                page_result = PageResult(
                    page_number=page_cls.page_number,
                    regions=[RegionResult(
                        bbox=(0, 0, 0, 0), text=page_cls.text or "",
                        source="pymupdf", confidence=1.0,
                        region_type="digital", low_confidence_warning=False,
                    )],
                    full_text=page_cls.text or "",
                    handwriting_percentage=0.0,
                    processing_sources=["pymupdf"],
                )
            else:
                # Scanned page — run through Surya + handwriting detection + VLM
                page_result = self._process_scanned_page(
                    page_cls, document_type=document_type,
                )
            page_results.append(page_result)

        # Merge into document result
        full_text = "\n\n".join(p.full_text for p in page_results if p.full_text)
        total_conf = (
            sum(r.confidence for p in page_results for r in p.regions)
            / max(sum(len(p.regions) for p in page_results), 1)
        )

        return DocumentResult(
            pages=page_results,
            full_text=full_text,
            total_confidence=total_conf,
            engine_stats={"total_time": time.time() - start_time},
        )

    def _classify_pages(self, pdf_path: str) -> list[PageClassification]:
        """Stage 1: Classify pages using PyMuPDF."""
        if self._pymupdf:
            try:
                return self._pymupdf.classify_document(pdf_path)
            except Exception as e:
                logger.error(f"PyMuPDF classification failed: {e}. Treating all pages as scanned.")

        # Fallback: treat entire file as single scanned image
        # (image loading handled elsewhere)
        return [PageClassification(page_number=0, is_digital=False, text=None, image=None)]

    def _process_scanned_page(
        self,
        page_cls: PageClassification,
        document_type: str = "default",
    ) -> PageResult:
        """Process a scanned page through Surya + handwriting detection + VLM."""
        sources: list[str] = []
        regions: list[RegionResult] = []
        hw_pct = 0.0

        if page_cls.image is None:
            return PageResult(
                page_number=page_cls.page_number, regions=[], full_text="",
                handwriting_percentage=0.0, processing_sources=[],
            )

        # Stage 2: Surya OCR
        if not self._surya:
            logger.warning("Surya not available for scanned page")
            return PageResult(
                page_number=page_cls.page_number, regions=[], full_text="",
                handwriting_percentage=0.0, processing_sources=[],
            )

        surya_result = self._surya.recognize_text(
            page_cls.image, detect_layout=True,
        )
        sources.append("surya")

        # Build line info for handwriting detection (uses per-line data)
        lines = []
        for i, bbox in enumerate(surya_result.line_bboxes):
            lines.append({
                "confidence": surya_result.line_confidences[i] if i < len(surya_result.line_confidences) else surya_result.confidence,
                "bbox": bbox,
            })

        layout_regions = []
        if surya_result.layout_info and "regions" in surya_result.layout_info:
            layout_regions = surya_result.layout_info["regions"]

        # Stage 2b: Handwriting detection
        hw_result = self._hw_detector.detect(lines, layout_regions)
        hw_pct = hw_result.handwriting_percentage

        cfg = self._config.pipeline

        # Decide routing
        should_route_vlm = (
            hw_pct >= cfg.handwriting_threshold
            and surya_result.confidence < cfg.confidence_threshold
            and self._vlm is not None
            and not cfg.vlm_dry_run
        )

        if cfg.vlm_dry_run and hw_pct >= cfg.handwriting_threshold:
            logger.info(
                f"[DRY RUN] Page {page_cls.page_number}: would route {len(hw_result.handwriting_regions)} "
                f"regions to VLM (hw={hw_pct:.1%}, conf={surya_result.confidence:.2f})"
            )

        if should_route_vlm and hw_result.handwriting_regions:
            # Stage 3: Route handwriting regions to VLM
            vlm_regions = self._route_to_vlm(
                page_cls.image, hw_result, document_type, surya_result,
            )
            regions.extend(vlm_regions)
            sources.append("vlm")

            # Add non-handwriting regions from Surya (with per-line text)
            for i, bbox in enumerate(surya_result.line_bboxes):
                bbox_tuple = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                is_hw_region = any(
                    self._bbox_in_region(bbox_tuple, hr.bbox)
                    for hr in hw_result.handwriting_regions
                )
                if not is_hw_region:
                    line_text = surya_result.line_texts[i] if i < len(surya_result.line_texts) else ""
                    line_conf = surya_result.line_confidences[i] if i < len(surya_result.line_confidences) else surya_result.confidence
                    regions.append(RegionResult(
                        bbox=bbox_tuple,
                        text=line_text,
                        source="surya",
                        confidence=line_conf,
                        region_type="printed",
                        low_confidence_warning=False,
                    ))
        else:
            # All from Surya — no VLM routing (with per-line text)
            for i, bbox in enumerate(surya_result.line_bboxes):
                bbox_tuple = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                line_text = surya_result.line_texts[i] if i < len(surya_result.line_texts) else ""
                line_conf = surya_result.line_confidences[i] if i < len(surya_result.line_confidences) else surya_result.confidence
                regions.append(RegionResult(
                    bbox=bbox_tuple,
                    text=line_text,
                    source="surya",
                    confidence=line_conf,
                    region_type="printed",
                    low_confidence_warning=False,
                ))

        # Stitch regions into reading order
        full_text = self._stitcher.stitch(regions)

        return PageResult(
            page_number=page_cls.page_number,
            regions=regions,
            full_text=full_text,
            handwriting_percentage=hw_pct,
            processing_sources=sources,
        )

    def _route_to_vlm(
        self,
        page_image: np.ndarray,
        hw_result: HandwritingResult,
        document_type: str,
        surya_result: Any,
    ) -> list[RegionResult]:
        """Crop handwriting regions and send to VLM."""
        cfg = self._config.pipeline
        vlm_regions: list[RegionResult] = []

        # Sort by area (largest first), cap at max_vlm_regions
        sorted_hw = sorted(
            hw_result.handwriting_regions, key=lambda r: r.area, reverse=True,
        )
        regions_to_process = sorted_hw[:cfg.max_vlm_regions]
        capped_regions = sorted_hw[cfg.max_vlm_regions:]

        # Process VLM regions
        for hw_region in regions_to_process:
            x1, y1, x2, y2 = hw_region.bbox
            # Clamp to image bounds
            h, w = page_image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            cropped = page_image[y1:y2, x1:x2]

            try:
                vlm_result = asyncio.run(
                    self._vlm.recognize_region(
                        cropped,
                        prompt="Extract all handwritten text from this image accurately.",
                        document_type=document_type,
                        retry_count=cfg.vlm_retry_count,
                    )
                )

                vlm_regions.append(RegionResult(
                    bbox=hw_region.bbox,
                    text=vlm_result.text,
                    source="vlm",
                    confidence=vlm_result.confidence,
                    region_type="handwriting",
                    low_confidence_warning=False,
                ))
            except Exception as e:
                logger.error(f"VLM failed for region {hw_region.bbox}: {e}. Using Surya fallback.")
                vlm_regions.append(RegionResult(
                    bbox=hw_region.bbox,
                    text="",
                    source="surya",
                    confidence=surya_result.confidence,
                    region_type="handwriting",
                    low_confidence_warning=True,
                ))

        # Capped regions get Surya result with warning
        for hw_region in capped_regions:
            vlm_regions.append(RegionResult(
                bbox=hw_region.bbox,
                text="",
                source="surya",
                confidence=surya_result.confidence,
                region_type="handwriting",
                low_confidence_warning=True,
            ))

        return vlm_regions

    def _bbox_in_region(self, line_bbox: tuple, region_bbox: tuple, threshold: float = 0.5) -> bool:
        """Check if a line bbox is within a handwriting region."""
        x1 = max(line_bbox[0], region_bbox[0])
        y1 = max(line_bbox[1], region_bbox[1])
        x2 = min(line_bbox[2], region_bbox[2])
        y2 = min(line_bbox[3], region_bbox[3])

        if x2 <= x1 or y2 <= y1:
            return False

        intersection = (x2 - x1) * (y2 - y1)
        line_area = (line_bbox[2] - line_bbox[0]) * (line_bbox[3] - line_bbox[1])
        return (intersection / max(line_area, 1)) >= threshold

    def cleanup(self):
        """Clean up all engines."""
        if self._pymupdf:
            self._pymupdf.cleanup()
        if self._surya:
            self._surya.cleanup()
        if self._vlm:
            self._vlm.cleanup()
        self._initialized = False
        logger.info("DocumentRouter cleaned up")
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_document_router.py -v`
Expected: ALL PASS

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/core/orchestrator/document_router.py tests/test_document_router.py
git commit -m "feat: add DocumentRouter — main pipeline orchestrator with routing"
```

---

### Task 15: Run Full Test Suite

**Files:** None (verification only)

- [ ] **Step 1: Run all new tests together**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_surya_engine.py tests/test_engine_types.py tests/test_pipeline_config.py tests/test_data_types.py tests/test_pymupdf_engine.py tests/test_handwriting_detector.py tests/test_vlm_providers.py tests/test_vlm_router.py tests/test_region_stitcher.py tests/test_paddle_stub.py tests/test_document_router.py -v`
Expected: ALL PASS

- [ ] **Step 2: Run the original test suite to check for regressions**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -m pytest tests/test_surya_engine.py -v`
Expected: ALL tests PASS including new per-line text + cache clearing tests (no regressions)

- [ ] **Step 3: Verify key imports work**

Run: `cd /Users/srinivaasant/OCR/ocr-aws-textract && python -c "
from ocr_service.core.engines import OCREngineType
from ocr_service.core.config.pipeline_config import PipelineConfig
from ocr_service.core.orchestrator.data_types import DocumentResult, PageResult, RegionResult
from ocr_service.core.orchestrator.region_stitcher import RegionStitcher
from ocr_service.core.engines.handwriting_detector import HandwritingDetector
from ocr_service.core.engines.vlm_router import VLMRouter
from ocr_service.core.engines.paddle_engine import PaddleOCRStubEngine
print('All imports successful')
print('Engine types:', [e.value for e in OCREngineType])
"`
Expected: "All imports successful" with all 6 engine types listed

- [ ] **Step 4: Final commit with all tests green**

```bash
git add tests/ src/ocr_service/ config/
git commit -m "feat: complete OCR routing redesign — all tests passing"
```
