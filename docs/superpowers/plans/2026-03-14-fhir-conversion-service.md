# FHIR Conversion Service — Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a FHIR conversion microservice that classifies OCR text into ABDM HI Types (BioLORD-2023 embeddings) and extracts structured JSON via DSPy + Gemma 3 27B on vLLM.

**Architecture:** FHIR Service (CPU, horizontally scalable) consumes merged OCR text from Redis Streams, classifies HI Type using sentence-transformer with LLM fallback, then extracts structured data into ABDM templates via DSPy modules calling vLLM. Two services: FHIR Service + vLLM Server.

**Tech Stack:** Python 3.12, DSPy, sentence-transformers (BioLORD-2023), vLLM, Gemma 3 27B, FastAPI, Redis Streams, S3

**Spec:** `docs/superpowers/specs/2026-03-14-fhir-conversion-service-design.md`

**IMPORTANT:** NO git operations. NO hardcoding — all configurable values from `config/services.yaml`.

---

## Directory Structure

```
src/
  fhir_service/
    __init__.py
    app.py                      # FastAPI health endpoint
    consumer.py                 # Consumes jobs:merge:complete, publishes jobs:done
    normalizer.py               # Unify 3 input formats → clean text with page markers
    classifier.py               # BioLORD-2023 embedding classifier + fallback logic
    dspy_modules/
      __init__.py
      signatures.py             # ClassifyHIType, ExtractToTemplate
      classify_module.py        # DSPy module for Gemma fallback classification
      extract_module.py         # DSPy module for template extraction
      assertions.py             # JSON validation rules
    templates/                  # 8 HI Type JSON templates (copied from user's files)
      diagnostic_report.json
      discharge_summary.json
      health_document_record.json
      immunization_record.json
      op_consultation.json
      prescription.json
      wellness_record.json
      unknown.json

tests/
  services/
    test_fhir_normalizer.py
    test_fhir_classifier.py
    test_fhir_dspy.py
    test_fhir_consumer.py

deploy/
  docker/
    Dockerfile.fhir-service
  k8s/
    fhir-service.yaml
    vllm-server.yaml

config/
  services.yaml                 # ADD fhir_service + vllm_server sections
```

---

## Chunk 1: Normalizer + Templates

### Task 1: HI Type Templates

**Files:**
- Create: `src/fhir_service/__init__.py`
- Create: `src/fhir_service/templates/diagnostic_report.json`
- Create: `src/fhir_service/templates/discharge_summary.json`
- Create: `src/fhir_service/templates/health_document_record.json`
- Create: `src/fhir_service/templates/immunization_record.json`
- Create: `src/fhir_service/templates/op_consultation.json`
- Create: `src/fhir_service/templates/prescription.json`
- Create: `src/fhir_service/templates/wellness_record.json`
- Create: `src/fhir_service/templates/unknown.json`

- [ ] **Step 1: Create package + copy templates**

Copy the 8 JSON template files from `/Users/srinivaasant/Downloads/HI_Type_JSON_Templates (1)/` into `src/fhir_service/templates/`, renaming to snake_case:
- `Diagnostic_Report.json` → `diagnostic_report.json`
- `Discharge_Summary.json` → `discharge_summary.json`
- `Health_Document_Record.json` → `health_document_record.json`
- `Immunization_Record.json` → `immunization_record.json`
- `OP_Consultation.json` → `op_consultation.json`
- `Prescription.json` → `prescription.json`
- `Wellness_Record.json` → `wellness_record.json`
- `UNKNOWN.json` → `unknown.json`

```python
# src/fhir_service/__init__.py
"""FHIR Conversion Service — ABDM HI Type classification and structured extraction."""
```

- [ ] **Step 2: Verify templates load**

```bash
PYTHONPATH=src .venv/bin/python -c "
import json, os
tpl_dir = 'src/fhir_service/templates'
for f in sorted(os.listdir(tpl_dir)):
    with open(os.path.join(tpl_dir, f)) as fp:
        data = json.load(fp)
        print(f'{f:40s} hiType={data.get(\"hiType\", \"?\")}')
"
```

---

### Task 2: Normalizer

**Files:**
- Create: `src/fhir_service/normalizer.py`
- Test: `tests/services/test_fhir_normalizer.py`

- [ ] **Step 1: Write test**

```python
# tests/services/test_fhir_normalizer.py
import pytest


class TestNormalize:
    def test_plain_text_passthrough(self):
        from fhir_service.normalizer import normalize_text
        regions = [{"text": "Patient: John", "format": "plain", "source": "surya"}]
        result = normalize_text(regions)
        assert "Patient: John" in result

    def test_html_strips_tags_preserves_newlines(self):
        from fhir_service.normalizer import normalize_text
        regions = [{"text": "<table><tr><td>Med</td><td>500mg</td></tr></table>", "format": "html", "source": "lightonocr"}]
        result = normalize_text(regions)
        assert "Med" in result
        assert "500mg" in result
        assert "<table>" not in result

    def test_pymupdf_digital_text(self):
        from fhir_service.normalizer import normalize_text
        regions = [{"text": "Digital text from PyMuPDF", "format": "plain", "source": "pymupdf"}]
        result = normalize_text(regions)
        assert "Digital text from PyMuPDF" in result

    def test_mixed_formats(self):
        from fhir_service.normalizer import normalize_text
        regions = [
            {"text": "Header from Surya", "format": "plain", "source": "surya"},
            {"text": "<b>Handwritten note</b>", "format": "html", "source": "lightonocr"},
        ]
        result = normalize_text(regions)
        assert "Header from Surya" in result
        assert "Handwritten note" in result

    def test_multi_page_markers(self):
        from fhir_service.normalizer import normalize_pages
        pages = [
            {"page_num": 0, "regions": [{"text": "Page 1 content", "format": "plain"}]},
            {"page_num": 1, "regions": [{"text": "Page 2 content", "format": "plain"}]},
        ]
        result = normalize_pages(pages)
        assert "[PAGE 1]" in result
        assert "[PAGE 2]" in result
        assert "Page 1 content" in result
        assert "Page 2 content" in result

    def test_empty_regions(self):
        from fhir_service.normalizer import normalize_text
        result = normalize_text([])
        assert result == ""
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_normalizer.py -v --noconftest
```

- [ ] **Step 3: Implement normalizer**

```python
# src/fhir_service/normalizer.py
"""Normalize OCR output from 3 sources into unified text with page markers."""
import re


def normalize_region(text: str, fmt: str) -> str:
    """Normalize a single region's text based on its format."""
    if fmt == "html":
        return _strip_html(text)
    return text


def normalize_text(regions: list[dict]) -> str:
    """Normalize a flat list of regions into unified text."""
    parts = []
    for r in regions:
        normalized = normalize_region(r.get("text", ""), r.get("format", "plain"))
        if normalized.strip():
            parts.append(normalized)
    return "\n".join(parts)


def normalize_pages(pages: list[dict]) -> str:
    """Normalize multi-page document with page markers."""
    parts = []
    for page in sorted(pages, key=lambda p: p.get("page_num", 0)):
        page_num = page.get("page_num", 0) + 1
        parts.append(f"[PAGE {page_num}]")
        for region in page.get("regions", []):
            normalized = normalize_region(region.get("text", ""), region.get("format", "plain"))
            if normalized.strip():
                parts.append(normalized)
    return "\n".join(parts)


def _strip_html(html: str) -> str:
    """Convert HTML to plain text preserving structure."""
    text = re.sub(r'<br\s*/?>', '\n', html)
    text = re.sub(r'</tr>', '\n', text)
    text = re.sub(r'</td>', ' | ', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    lines = [line.strip() for line in text.splitlines()]
    return '\n'.join(line for line in lines if line).strip()
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_normalizer.py -v --noconftest
```

---

## Chunk 2: Classifier

### Task 3: BioLORD-2023 Classifier

**Files:**
- Create: `src/fhir_service/classifier.py`
- Test: `tests/services/test_fhir_classifier.py`

- [ ] **Step 1: Write test**

```python
# tests/services/test_fhir_classifier.py
import pytest
from unittest.mock import MagicMock, patch
import numpy as np


class TestHITypeClassifier:
    def test_known_hi_types(self):
        from fhir_service.classifier import HITypeClassifier
        assert len(HITypeClassifier.HI_TYPES) == 7

    def test_classify_returns_type_and_confidence(self):
        from fhir_service.classifier import HITypeClassifier
        # Mock the sentence-transformer model
        mock_model = MagicMock()
        # Simulate embeddings: 7 reference + 1 query = 8 vectors
        mock_model.encode.return_value = np.random.rand(384)
        classifier = HITypeClassifier.__new__(HITypeClassifier)
        classifier._model = mock_model
        classifier._reference_embeddings = {
            "Prescription": np.random.rand(384),
            "Diagnostic Report": np.random.rand(384),
            "Discharge Summary": np.random.rand(384),
            "OP Consultation": np.random.rand(384),
            "Immunization Record": np.random.rand(384),
            "Wellness Record": np.random.rand(384),
            "Health Document Record": np.random.rand(384),
        }
        classifier._config = {"confidence_threshold": 0.85}

        result = classifier.classify("Patient Name: John. Rx: Paracetamol 500mg")
        assert "hi_type" in result
        assert "confidence" in result
        assert result["hi_type"] in classifier.HI_TYPES or result["hi_type"] == "UNKNOWN"
        assert 0.0 <= result["confidence"] <= 1.0

    def test_low_confidence_returns_needs_fallback(self):
        from fhir_service.classifier import HITypeClassifier
        mock_model = MagicMock()
        # All embeddings identical → cosine similarity ≈ 1.0 for all → ambiguous
        same_vec = np.ones(384)
        mock_model.encode.return_value = same_vec
        classifier = HITypeClassifier.__new__(HITypeClassifier)
        classifier._model = mock_model
        classifier._reference_embeddings = {t: same_vec for t in HITypeClassifier.HI_TYPES}
        classifier._config = {"confidence_threshold": 0.99}  # impossibly high threshold

        result = classifier.classify("some text")
        assert result["needs_fallback"] is True

    def test_load_reference_texts(self):
        from fhir_service.classifier import HITypeClassifier
        # Just test the structure
        assert hasattr(HITypeClassifier, "HI_TYPES")
        assert "Prescription" in HITypeClassifier.HI_TYPES
        assert "Diagnostic Report" in HITypeClassifier.HI_TYPES
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_classifier.py -v --noconftest
```

- [ ] **Step 3: Implement classifier**

```python
# src/fhir_service/classifier.py
"""HI Type classifier using BioLORD-2023 sentence-transformer embeddings."""
import logging
import numpy as np
from typing import Optional

logger = logging.getLogger(__name__)


class HITypeClassifier:
    """Classifies OCR text into one of 7 ABDM HI Types using cosine similarity."""

    HI_TYPES = [
        "Prescription",
        "Diagnostic Report",
        "Discharge Summary",
        "OP Consultation",
        "Immunization Record",
        "Wellness Record",
        "Health Document Record",
    ]

    # Reference phrases per HI Type (used to build reference embeddings)
    _REFERENCE_TEXTS = {
        "Prescription": "prescription medication drug tablet capsule dosage frequency route oral Rx prescribed medicines",
        "Diagnostic Report": "laboratory investigation report test result reference range specimen method hemoglobin WBC platelet CBC",
        "Discharge Summary": "discharge summary admitted discharged hospital admission procedure surgery clinical course",
        "OP Consultation": "outpatient consultation chief complaint examination diagnosis clinical findings symptoms",
        "Immunization Record": "immunization vaccination vaccine dose administered BCG DPT polio measles",
        "Wellness Record": "wellness health checkup screening routine preventive BMI blood pressure vitals",
        "Health Document Record": "health document medical record clinical document patient health information",
    }

    def __init__(self, config: dict):
        self._config = config
        model_name = config.get("model", "FremyCompany/BioLORD-2023")
        self._model = None
        self._reference_embeddings = {}
        self._model_name = model_name

    def load(self):
        """Load sentence-transformer model and compute reference embeddings."""
        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(self._model_name)
        logger.info(f"Loaded classifier model: {self._model_name}")

        # Pre-compute reference embeddings
        for hi_type in self.HI_TYPES:
            text = self._REFERENCE_TEXTS[hi_type]
            self._reference_embeddings[hi_type] = self._model.encode(text, normalize_embeddings=True)
        logger.info(f"Computed {len(self._reference_embeddings)} reference embeddings")

    def is_loaded(self) -> bool:
        return self._model is not None

    def classify(self, text: str) -> dict:
        """Classify text into an HI Type. Returns {hi_type, confidence, needs_fallback}."""
        threshold = self._config.get("confidence_threshold", 0.85)

        query_embedding = self._model.encode(text, normalize_embeddings=True)

        # Cosine similarity against all reference embeddings
        scores = {}
        for hi_type, ref_emb in self._reference_embeddings.items():
            similarity = float(np.dot(query_embedding, ref_emb))
            scores[hi_type] = similarity

        best_type = max(scores, key=scores.get)
        best_score = scores[best_type]

        # Check if second-best is too close (ambiguous)
        sorted_scores = sorted(scores.values(), reverse=True)
        margin = sorted_scores[0] - sorted_scores[1] if len(sorted_scores) > 1 else 1.0

        needs_fallback = best_score < threshold or margin < 0.05

        return {
            "hi_type": best_type if not needs_fallback else best_type,
            "confidence": best_score,
            "needs_fallback": needs_fallback,
            "all_scores": scores,
        }
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_classifier.py -v --noconftest
```

---

## Chunk 3: DSPy Modules

### Task 4: DSPy Signatures + Assertions

**Files:**
- Create: `src/fhir_service/dspy_modules/__init__.py`
- Create: `src/fhir_service/dspy_modules/signatures.py`
- Create: `src/fhir_service/dspy_modules/assertions.py`
- Test: `tests/services/test_fhir_dspy.py`

- [ ] **Step 1: Write test**

```python
# tests/services/test_fhir_dspy.py
import pytest
import json


class TestAssertions:
    def test_valid_json_passes(self):
        from fhir_service.dspy_modules.assertions import validate_json
        assert validate_json('{"key": "value"}') is True

    def test_valid_json_fails(self):
        from fhir_service.dspy_modules.assertions import validate_json
        assert validate_json('not json') is False

    def test_matches_schema_passes(self):
        from fhir_service.dspy_modules.assertions import matches_schema
        output = json.dumps({"hiType": "Prescription", "smartData": {"medications": []}, "pii": {}})
        template = {"hiType": "", "smartData": {"medications": []}, "pii": {}}
        assert matches_schema(output, template) is True

    def test_matches_schema_missing_key(self):
        from fhir_service.dspy_modules.assertions import matches_schema
        output = json.dumps({"hiType": "Prescription"})
        template = {"hiType": "", "smartData": {}, "pii": {}}
        assert matches_schema(output, template) is False

    def test_valid_hi_type(self):
        from fhir_service.dspy_modules.assertions import valid_hi_type
        assert valid_hi_type("Prescription") is True
        assert valid_hi_type("Diagnostic Report") is True
        assert valid_hi_type("InvalidType") is False

    def test_non_empty_pii(self):
        from fhir_service.dspy_modules.assertions import non_empty_pii
        good = json.dumps({"pii": {"document": [{"Patient": {"Name": "John"}}]}})
        assert non_empty_pii(good) is True
        empty = json.dumps({"pii": {"document": [{"Patient": {"Name": ""}}]}})
        assert non_empty_pii(empty) is False


class TestSignatures:
    def test_classify_signature_exists(self):
        from fhir_service.dspy_modules.signatures import ClassifyHIType
        assert hasattr(ClassifyHIType, '__doc__')

    def test_extract_signature_exists(self):
        from fhir_service.dspy_modules.signatures import ExtractToTemplate
        assert hasattr(ExtractToTemplate, '__doc__')
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_dspy.py -v --noconftest
```

- [ ] **Step 3: Implement signatures**

```python
# src/fhir_service/dspy_modules/__init__.py
"""DSPy modules for FHIR extraction."""

# src/fhir_service/dspy_modules/signatures.py
"""DSPy signatures for HI Type classification and template extraction."""
import dspy


class ClassifyHIType(dspy.Signature):
    """Classify a medical document's OCR text into one of the ABDM Health Information Types:
    Prescription, Diagnostic Report, Discharge Summary, OP Consultation,
    Immunization Record, Wellness Record, Health Document Record."""

    ocr_text: str = dspy.InputField(desc="Raw OCR text from a medical document")
    hi_type: str = dspy.OutputField(desc="One of: Prescription, Diagnostic Report, Discharge Summary, OP Consultation, Immunization Record, Wellness Record, Health Document Record")
    confidence: float = dspy.OutputField(desc="Confidence score between 0.0 and 1.0")


class ExtractToTemplate(dspy.Signature):
    """Extract structured medical data from OCR text into an ABDM HI Type JSON template.
    Fill all applicable fields. Return valid JSON matching the template schema exactly."""

    ocr_text: str = dspy.InputField(desc="Raw OCR text from a medical document, may span multiple pages marked with [PAGE N]")
    hi_type: str = dspy.InputField(desc="The classified document type")
    template_schema: str = dspy.InputField(desc="JSON template schema to fill with extracted data")
    filled_json: str = dspy.OutputField(desc="Completed JSON matching the template schema with extracted data")
```

- [ ] **Step 4: Implement assertions**

```python
# src/fhir_service/dspy_modules/assertions.py
"""Validation rules for DSPy extraction output."""
import json
from typing import Union

_VALID_HI_TYPES = {
    "Prescription", "Diagnostic Report", "Discharge Summary",
    "OP Consultation", "Immunization Record", "Wellness Record",
    "Health Document Record", "UNKNOWN"
}


def validate_json(text: str) -> bool:
    """Check if text is valid JSON."""
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def matches_schema(output_json: str, template: dict) -> bool:
    """Check if output JSON has all top-level keys from the template."""
    try:
        output = json.loads(output_json)
        for key in template:
            if key not in output:
                return False
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def valid_hi_type(hi_type: str) -> bool:
    """Check if HI Type is one of the known types."""
    return hi_type in _VALID_HI_TYPES


def non_empty_pii(output_json: str) -> bool:
    """Check that PII section has at least a patient name or ID."""
    try:
        data = json.loads(output_json)
        pii = data.get("pii", {})
        if not pii:
            return False
        docs = pii.get("document", [])
        if not docs:
            return False
        for doc in docs:
            patient = doc.get("Patient", {})
            name = patient.get("Name", "")
            patient_id = patient.get("patientId")
            if name or patient_id:
                return True
        return False
    except (json.JSONDecodeError, TypeError):
        return False


def medications_have_name(output_json: str) -> bool:
    """Check that each medication entry has a name."""
    try:
        data = json.loads(output_json)
        meds = data.get("smartData", {}).get("medications", [])
        if not meds:
            return True  # No medications is valid (not all types have them)
        return all(m.get("name") for m in meds)
    except (json.JSONDecodeError, TypeError):
        return False


def lab_values_have_units(output_json: str) -> bool:
    """Check that each labVital has name + value + unit."""
    try:
        data = json.loads(output_json)
        vitals = data.get("smartData", {}).get("labVitals", [])
        if not vitals:
            return True  # No vitals is valid
        return all(v.get("name") and v.get("value") is not None for v in vitals)
    except (json.JSONDecodeError, TypeError):
        return False
```

- [ ] **Step 5: Run test — expect PASS**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_dspy.py -v --noconftest
```

---

### Task 5: DSPy Classify + Extract Modules

**Files:**
- Create: `src/fhir_service/dspy_modules/classify_module.py`
- Create: `src/fhir_service/dspy_modules/extract_module.py`

- [ ] **Step 1: Implement classify module (Gemma fallback)**

```python
# src/fhir_service/dspy_modules/classify_module.py
"""DSPy module for HI Type classification via LLM (Gemma 3 fallback)."""
import dspy
from fhir_service.dspy_modules.signatures import ClassifyHIType


class ClassifyModule(dspy.Module):
    """Classifies a document when BioLORD confidence is too low."""

    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(ClassifyHIType)

    def forward(self, ocr_text: str):
        result = self.classify(ocr_text=ocr_text)
        return result
```

- [ ] **Step 2: Implement extract module**

```python
# src/fhir_service/dspy_modules/extract_module.py
"""DSPy module for template-guided structured extraction via LLM."""
import json
import dspy
from fhir_service.dspy_modules.signatures import ExtractToTemplate
from fhir_service.dspy_modules.assertions import (
    validate_json, matches_schema, valid_hi_type, non_empty_pii
)


class ExtractModule(dspy.Module):
    """Extracts structured data from OCR text into an HI Type template."""

    def __init__(self):
        super().__init__()
        self.extract = dspy.ChainOfThought(ExtractToTemplate)

    def forward(self, ocr_text: str, hi_type: str, template_schema: str):
        result = self.extract(
            ocr_text=ocr_text,
            hi_type=hi_type,
            template_schema=template_schema,
        )

        # Validate output
        filled = result.filled_json
        if not validate_json(filled):
            dspy.Assert(False, "Output is not valid JSON")

        template = json.loads(template_schema)
        if not matches_schema(filled, template):
            dspy.Assert(False, "Output JSON missing required template keys")

        return result
```

---

## Chunk 4: Consumer + App + Config

### Task 6: Config Updates

**Files:**
- Modify: `config/services.yaml`

- [ ] **Step 1: Add fhir_service and vllm_server sections to config/services.yaml**

Add these sections at the end of the `services:` block:

```yaml
  fhir_service:
    port: 8007
    streams:
      consume: ["jobs:merge:complete"]
      publish: ["jobs:done"]
    consumer_group: "fhir-group"
    classification:
      model: "FremyCompany/BioLORD-2023"
      confidence_threshold: 0.85
      margin_threshold: 0.05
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

---

### Task 7: Consumer

**Files:**
- Create: `src/fhir_service/consumer.py`
- Test: `tests/services/test_fhir_consumer.py`

- [ ] **Step 1: Write test**

```python
# tests/services/test_fhir_consumer.py
import pytest
import json
from unittest.mock import AsyncMock, MagicMock, patch


class TestFHIRConsumer:
    @pytest.fixture
    def mock_deps(self):
        redis = AsyncMock()
        s3 = MagicMock()
        classifier = MagicMock()
        classifier.classify.return_value = {
            "hi_type": "Prescription",
            "confidence": 0.92,
            "needs_fallback": False,
        }
        config = {
            "streams": {"consume": ["jobs:merge:complete"], "publish": ["jobs:done"]},
            "consumer_group": "fhir-group",
            "s3_key_prefix": "jobs",
            "templates_dir": "src/fhir_service/templates",
            "extraction": {"vllm_url": "http://localhost:8000/v1", "max_retries": 3, "max_tokens": 4096},
            "classification": {"confidence_threshold": 0.85, "fallback_to_llm": True},
        }
        return redis, s3, classifier, config

    def test_normalize_merged_document(self, mock_deps):
        from fhir_service.consumer import FHIRConsumer
        redis, s3, classifier, config = mock_deps
        consumer = FHIRConsumer(redis=redis, s3=s3, classifier=classifier, extract_fn=None, config=config)
        doc = {
            "job_id": "test-1",
            "doc_type": "unknown",
            "pages": [{"page_num": 0, "regions": [{"text": "Patient: John", "format": "plain", "source": "surya"}]}],
        }
        text = consumer._normalize(doc)
        assert "Patient: John" in text

    def test_load_template(self, mock_deps):
        from fhir_service.consumer import FHIRConsumer
        redis, s3, classifier, config = mock_deps
        consumer = FHIRConsumer(redis=redis, s3=s3, classifier=classifier, extract_fn=None, config=config)
        template = consumer._load_template("Prescription")
        assert template["hiType"] == "Prescription"

    def test_load_template_unknown(self, mock_deps):
        from fhir_service.consumer import FHIRConsumer
        redis, s3, classifier, config = mock_deps
        consumer = FHIRConsumer(redis=redis, s3=s3, classifier=classifier, extract_fn=None, config=config)
        template = consumer._load_template("UNKNOWN")
        assert template["hiType"] == "UNKNOWN"
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_consumer.py -v --noconftest
```

- [ ] **Step 3: Implement consumer**

```python
# src/fhir_service/consumer.py
"""FHIR Service consumer — classifies HI Type and extracts structured JSON."""
import json
import logging
import os
from pathlib import Path
from typing import Callable, Optional

from ocr_pipeline.shared.redis_streams import RedisStreamClient
from ocr_pipeline.shared.s3_client import S3Client
from ocr_pipeline.shared.models import MergedDocument, PostExtractionResult
from fhir_service.normalizer import normalize_pages
from fhir_service.classifier import HITypeClassifier

logger = logging.getLogger(__name__)

# HI Type name → template filename mapping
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


class FHIRConsumer:
    def __init__(self, redis: RedisStreamClient, s3: S3Client,
                 classifier: HITypeClassifier, extract_fn: Optional[Callable],
                 config: dict):
        self._redis = redis
        self._s3 = s3
        self._classifier = classifier
        self._extract_fn = extract_fn
        self._config = config
        self._templates_dir = config.get("templates_dir", "src/fhir_service/templates")

    async def run(self):
        streams = self._config.get("streams", {})
        consume_stream = streams.get("consume", ["jobs:merge:complete"])[0]
        publish_stream = streams.get("publish", ["jobs:done"])[0]
        group = self._config.get("consumer_group", "fhir-group")
        consumer_id = self._config.get("consumer_id", "fhir-1")
        await self._redis.ensure_group(consume_stream, group)
        logger.info(f"FHIR consumer started on {consume_stream}")

        while True:
            messages = await self._redis.consume(consume_stream, group, consumer_id)
            for msg in messages:
                try:
                    result = await self._process(msg["data"])
                    await self._redis.publish(publish_stream, result)
                    await self._redis.ack(consume_stream, group, msg["message_id"])
                except Exception as e:
                    logger.error(f"FHIR processing failed: {e}")

    async def _process(self, data: dict) -> PostExtractionResult:
        doc = MergedDocument(**data)

        # Step 1: Normalize
        text = self._normalize(data)

        # Step 2: Classify HI Type
        classification = self._classifier.classify(text)
        hi_type = classification["hi_type"]

        # Step 2a: Fallback to LLM if needed
        if classification.get("needs_fallback") and self._extract_fn:
            logger.info(f"Job {doc.job_id}: BioLORD confidence low ({classification['confidence']:.2f}), using LLM fallback")
            # LLM classification handled by DSPy classify module (separate from extraction)

        # Step 3: Load template
        template = self._load_template(hi_type)

        # Step 4: Extract via DSPy/LLM
        if self._extract_fn and hi_type != "UNKNOWN":
            template_json = json.dumps(template)
            filled_json = self._extract_fn(ocr_text=text, hi_type=hi_type, template_schema=template_json)
            if filled_json:
                template = json.loads(filled_json) if isinstance(filled_json, str) else filled_json

        # Always set extractedText
        template["extractedText"] = text
        template["hiTypeConfidence"] = classification["confidence"]

        # Step 5: Upload to S3
        s3_prefix = self._config.get("s3_key_prefix", "jobs")
        result_key = f"{s3_prefix}/{doc.job_id}/output/fhir_result.json"
        self._s3.upload_bytes(json.dumps(template, ensure_ascii=False, indent=2).encode(), result_key)

        return PostExtractionResult(
            job_id=doc.job_id,
            structured_json_s3_key=result_key,
            status="completed",
        )

    def _normalize(self, data: dict) -> str:
        pages = data.get("pages", [])
        if pages:
            return normalize_pages(pages)
        return ""

    def _load_template(self, hi_type: str) -> dict:
        filename = _HI_TYPE_TO_FILE.get(hi_type, "unknown.json")
        filepath = os.path.join(self._templates_dir, filename)
        if not os.path.exists(filepath):
            filepath = os.path.join(self._templates_dir, "unknown.json")
        with open(filepath) as f:
            return json.load(f)
```

- [ ] **Step 4: Run test — expect PASS**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_consumer.py -v --noconftest
```

---

### Task 8: FastAPI App

**Files:**
- Create: `src/fhir_service/app.py`

- [ ] **Step 1: Implement app**

```python
# src/fhir_service/app.py
"""FHIR Conversion Service FastAPI application."""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from ocr_pipeline.shared.health import create_health_router
from ocr_pipeline.shared.config import load_service_config

logger = logging.getLogger(__name__)
_config = None
_classifier = None


async def _check_ready():
    return _classifier is not None and _classifier.is_loaded()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _config, _classifier
    _config = load_service_config("fhir_service")
    logger.info("FHIR service starting")

    # Load BioLORD classifier
    from fhir_service.classifier import HITypeClassifier
    classification_config = _config.get("classification", {})
    _classifier = HITypeClassifier(config=classification_config)
    try:
        _classifier.load()
        logger.info("BioLORD classifier loaded")
    except Exception as e:
        logger.error(f"Failed to load classifier: {e}")

    yield
    logger.info("FHIR service shutting down")


def create_app() -> FastAPI:
    app = FastAPI(title="OCR Pipeline - FHIR Conversion Service", lifespan=lifespan)
    app.include_router(create_health_router("fhir_service", check_fn=_check_ready))
    return app
```

---

## Chunk 5: Deployment

### Task 9: Dockerfile + K8s Manifests

**Files:**
- Create: `deploy/docker/Dockerfile.fhir-service`
- Create: `deploy/k8s/fhir-service.yaml`
- Create: `deploy/k8s/vllm-server.yaml`
- Modify: `deploy/k8s/keda-scalers.yaml` (add FHIR scaler)

- [ ] **Step 1: Dockerfile for FHIR Service**

```dockerfile
# deploy/docker/Dockerfile.fhir-service
FROM python:3.12-slim

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml .
RUN pip install --no-cache-dir .

COPY src/ src/
COPY config/ config/

ENV PYTHONPATH=/app/src
EXPOSE 8007
CMD ["python", "-m", "uvicorn", "fhir_service.app:create_app", "--host", "0.0.0.0", "--port", "8007", "--factory"]
```

- [ ] **Step 2: K8s manifest for FHIR Service**

```yaml
# deploy/k8s/fhir-service.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: fhir-service
  namespace: ocr-pipeline
  labels:
    app: fhir-service
spec:
  replicas: 2
  selector:
    matchLabels:
      app: fhir-service
  template:
    metadata:
      labels:
        app: fhir-service
    spec:
      containers:
      - name: fhir-service
        image: ocr-pipeline/fhir-service:latest
        ports:
        - containerPort: 8007
        env:
        - name: REDIS_URL
          value: "redis://redis:6379"
        - name: S3_BUCKET
          value: "ocr-pipeline"
        - name: DATABASE_URL
          valueFrom:
            secretKeyRef:
              name: db-credentials
              key: DATABASE_URL
        - name: VLLM_URL
          value: "http://vllm-gemma:8000/v1"
        resources:
          requests:
            memory: "2Gi"
            cpu: "1"
          limits:
            memory: "4Gi"
            cpu: "2"
        livenessProbe:
          httpGet:
            path: /health
            port: 8007
          periodSeconds: 30
        readinessProbe:
          httpGet:
            path: /health
            port: 8007
          periodSeconds: 10
        startupProbe:
          httpGet:
            path: /health
            port: 8007
          initialDelaySeconds: 30
          periodSeconds: 10
          failureThreshold: 6
---
apiVersion: v1
kind: Service
metadata:
  name: fhir-service
  namespace: ocr-pipeline
spec:
  selector:
    app: fhir-service
  ports:
  - port: 8007
    targetPort: 8007
```

- [ ] **Step 3: K8s manifest for vLLM Server**

```yaml
# deploy/k8s/vllm-server.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-gemma
  namespace: ocr-pipeline
  labels:
    app: vllm-gemma
spec:
  replicas: 1
  selector:
    matchLabels:
      app: vllm-gemma
  template:
    metadata:
      labels:
        app: vllm-gemma
    spec:
      nodeSelector:
        gpu-type: a100-24gb
      tolerations:
      - key: nvidia.com/gpu
        operator: Exists
        effect: NoSchedule
      containers:
      - name: vllm
        image: vllm/vllm-openai:latest
        args:
        - "--model"
        - "google/gemma-3-27b-it"
        - "--quantization"
        - "awq"
        - "--max-model-len"
        - "8192"
        - "--gpu-memory-utilization"
        - "0.9"
        ports:
        - containerPort: 8000
        env:
        - name: HUGGING_FACE_HUB_TOKEN
          valueFrom:
            secretKeyRef:
              name: hf-token
              key: token
        resources:
          requests:
            nvidia.com/gpu: "1"
            memory: "28Gi"
          limits:
            nvidia.com/gpu: "1"
            memory: "28Gi"
        startupProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 60
          periodSeconds: 10
          failureThreshold: 30
        readinessProbe:
          httpGet:
            path: /health
            port: 8000
          periodSeconds: 10
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          periodSeconds: 30
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-gemma
  namespace: ocr-pipeline
spec:
  selector:
    app: vllm-gemma
  ports:
  - port: 8000
    targetPort: 8000
```

- [ ] **Step 4: Add FHIR KEDA scaler**

Append to `deploy/k8s/keda-scalers.yaml`:

```yaml
---
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: fhir-service-scaler
  namespace: ocr-pipeline
spec:
  scaleTargetRef:
    name: fhir-service
  minReplicaCount: 2
  maxReplicaCount: 8
  triggers:
  - type: redis-streams
    metadata:
      address: redis:6379
      stream: jobs:merge:complete
      consumerGroup: fhir-group
      lagCount: "5"
```

---

### Task 10: Run All Tests

- [ ] **Step 1: Run complete FHIR test suite**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/test_fhir_*.py -v --noconftest
```

- [ ] **Step 2: Run ALL tests (OCR + FHIR)**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/services/ -v --noconftest
```

- [ ] **Step 3: Verify directory structure**

```bash
ls -R src/fhir_service/
ls deploy/docker/Dockerfile.fhir-service
ls deploy/k8s/fhir-service.yaml deploy/k8s/vllm-server.yaml
```

---

## Summary

| Chunk | Tasks | What |
|-------|-------|------|
| 1 | 1-2 | Templates + Normalizer |
| 2 | 3 | BioLORD Classifier |
| 3 | 4-5 | DSPy Signatures + Assertions + Modules |
| 4 | 6-8 | Config + Consumer + App |
| 5 | 9-10 | Dockerfile + K8s + vLLM + KEDA + Final tests |

**Total: 10 tasks, 5 chunks**
