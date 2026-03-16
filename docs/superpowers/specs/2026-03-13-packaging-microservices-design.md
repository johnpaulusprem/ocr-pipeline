# Packaging, Entry Points & Microservices Design

**Date:** 2026-03-13
**Status:** Approved
**Approach:** Minimal Fix (Approach A)

## Problem Statement

The OCR service has production-grade core architecture but lacks industry-standard packaging:
1. No `pyproject.toml` — no build configuration at all
2. `api/` lives outside `src/`, uses `sys.path` hacks for imports
3. No single entry point — split between monolithic `unified_api.py` and multi-process `run_services.py`
4. No `compiled/` directory for build artifacts
5. DocumentRouter not wired into any API endpoint

## Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Build backend | Hatchling | Lightest touch, works natively with `uv` |
| Entry mode (production) | `python -m ocr_service` | No CLI wrapper, FastAPI + uvicorn under the hood |
| Entry mode (testing) | `from ocr_service.workflow import process_document` | Direct function call from Claude Code or scripts |
| API pattern | App factory with routers | `create_app()` mounts service routers, replaces monolithic unified_api.py |
| Package structure | `api/` moves inside `src/ocr_service/` | Eliminates sys.path hacks, everything is one installable package |
| Build artifacts | `src/compiled/` with `bytecode/` and `dist/` | Matches dhurunthur project pattern |

## Package Structure

```
ocr-aws-textract/
├── pyproject.toml
├── config/
│   └── engine_config.yaml
├── src/
│   ├── ocr_service/
│   │   ├── __init__.py          # version = "1.0.0"
│   │   ├── __main__.py          # NEW — starts FastAPI server
│   │   ├── workflow.py          # NEW — process_document() for direct testing
│   │   ├── api/                 # MOVED from root api/
│   │   │   ├── __init__.py
│   │   │   ├── app.py           # NEW — create_app() factory
│   │   │   └── services/
│   │   │       ├── __init__.py
│   │   │       ├── ocr_service.py
│   │   │       ├── fhir_service.py
│   │   │       ├── embedding_service.py
│   │   │       └── search_service.py
│   │   ├── healthcare_ocr.py    # untouched
│   │   ├── core/                # untouched
│   │   ├── module/              # untouched
│   │   └── shared/              # untouched
│   └── compiled/                # NEW — build artifacts
│       ├── bytecode/            # .pyc cache (via PYTHONPYCACHEPREFIX)
│       └── dist/                # wheel + tarball output
├── tests/                       # untouched
├── deploy/                      # untouched
└── docs/
```

## pyproject.toml

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "ocr-service"
version = "1.0.0"
description = "Healthcare OCR Service with multi-engine orchestration and ABDM-compliant FHIR R4"
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.104",
    "uvicorn[standard]>=0.24",
    "numpy>=1.24",
    "opencv-python-headless>=4.8",
    "Pillow>=10.0",
    "PyMuPDF>=1.23",
    "pyyaml>=6.0",
    "pydantic>=2.0",
    "python-multipart>=0.0.6",
]

[project.optional-dependencies]
surya = ["surya-ocr>=0.6"]
tesseract = ["pytesseract>=0.3"]
easyocr = ["easyocr>=1.7"]
vlm = ["openai>=1.0", "anthropic>=0.30", "google-generativeai>=0.5"]
science = ["scipy>=1.11", "scikit-learn>=1.3", "scikit-image>=0.21"]
dev = ["pytest>=8.0", "pytest-asyncio>=1.0", "ruff>=0.4"]
all = ["ocr-service[surya,tesseract,easyocr,vlm,science,dev]"]

[tool.hatch.build.targets.wheel]
packages = ["src/ocr_service"]

[tool.hatch.build]
directory = "src/compiled/dist"

[tool.pytest.ini_options]
testpaths = ["tests"]
pythonpath = ["src"]

[tool.ruff]
src = ["src"]
line-length = 120
```

## Entry Points

### Production: `__main__.py`

```python
"""Start OCR service."""
import uvicorn
from ocr_service.api.app import create_app

app = create_app()
uvicorn.run(app, host="0.0.0.0", port=8000)
```

Usage: `python -m ocr_service`

### Testing: `workflow.py`

```python
"""Direct document processing without API server."""
from pathlib import Path
from ocr_service.core.orchestrator.document_router import DocumentRouter
from ocr_service.core.orchestrator.data_types import DocumentResult
from ocr_service.core.config.pipeline_config import PipelineConfig

def process_document(file_path: str, config: PipelineConfig | None = None) -> DocumentResult:
    """Process a document file directly.

    Usage from Claude Code or any script:
        from ocr_service.workflow import process_document
        result = process_document("/path/to/file.pdf")
    """
    config = config or PipelineConfig.from_env()
    router = DocumentRouter(config)
    router.initialize()
    try:
        return router.process_document(file_path)
    finally:
        router.cleanup()
```

### App Factory: `api/app.py`

```python
"""FastAPI application factory."""
from fastapi import FastAPI

def create_app() -> FastAPI:
    app = FastAPI(title="Healthcare OCR Service", version="1.0.0")

    from ocr_service.api.services.ocr_service import router as ocr_router
    from ocr_service.api.services.fhir_service import router as fhir_router
    from ocr_service.api.services.embedding_service import router as embed_router
    from ocr_service.api.services.search_service import router as search_router

    app.include_router(ocr_router, prefix="/api/smart-ai/ocr")
    app.include_router(fhir_router, prefix="/api/smart-ai/fhir")
    app.include_router(embed_router, prefix="/api/smart-ai/embed")
    app.include_router(search_router, prefix="/api/smart-ai/search")

    @app.get("/health")
    async def health():
        return {"status": "healthy"}

    return app
```

## Service File Migration

Each service file changes from standalone `FastAPI()` app to `APIRouter()`:

**Before:**
```python
app = FastAPI(title="OCR Service")

@app.post("/api/smart-ai/ocr/read")
async def read_document(...):
```

**After:**
```python
from fastapi import APIRouter
router = APIRouter()

@router.post("/read")
async def read_document(...):
```

Per-file changes:
- `FastAPI()` → `APIRouter()`
- Remove prefix from routes (prefix added by `app.py` when mounting)
- Remove `sys.path` hacks
- Change imports from `from config.xxx` → `from ocr_service.core.config.xxx`

### File Mapping

| From | To |
|------|-----|
| `api/services/ocr_service.py` | `src/ocr_service/api/services/ocr_service.py` |
| `api/services/fhir_service.py` | `src/ocr_service/api/services/fhir_service.py` |
| `api/services/embedding_service.py` | `src/ocr_service/api/services/embedding_service.py` |
| `api/services/search_service.py` | `src/ocr_service/api/services/search_service.py` |

### Handling `unified_api.py` Business Logic

`unified_api.py` (2534 lines) contains business logic NOT present in the 4 service files:

1. **LLM prompt functions** — `create_lab_report_prompt()`, `create_prescription_prompt()`, `create_medical_certificate_prompt()` (~200 lines)
2. **Vision LLM processing** — Ministral handwriting prompt loading, vision config calls (~400 lines)
3. **LLM config integration** — imports from `config/llm_config.py` (`get_text_llm_config`, `get_vision_llm_config`, `get_validation_llm_config`)
4. **Config endpoint** — `GET /config` returning LLM config state

**Strategy:** `unified_api.py` is NOT simply deleted. It is decomposed:

| Logic | Destination |
|-------|-------------|
| LLM prompt functions | `src/ocr_service/module/medical/llm_prompts.py` (new module) |
| Vision processing | Stays in `ocr_service.api.services.ocr_service` (OCR service absorbs vision endpoints) |
| LLM config endpoint | `ocr_service.api.app.py` as a `/config` route on the root app |
| `config/llm_config.py` imports | Change to `from ocr_service.core.config.llm_config` or keep as runtime config path |

The `config/` and `prompt/` directories at project root remain as runtime configuration (not part of the installed package). They are loaded by file path, not by import.

### Files Deleted

- `api/unified_api.py` — decomposed into service routers + `llm_prompts.py` module
- `api/run_services.py` — no longer needed

### Files Untouched

- `app.py` (Streamlit UI at root)
- All of `core/`, `module/`, `shared/`
- `config/engine_config.yaml`
- All existing tests

## Dockerfile Updates

```dockerfile
# Before
COPY requirements.ocr.txt .
RUN pip install -r requirements.ocr.txt
COPY src/ /app/src/
COPY api/ /app/api/
ENV PYTHONPATH="/app/src"

# After
COPY pyproject.toml .
COPY src/ /app/src/
COPY config/ /app/config/
COPY prompt/ /app/prompt/
RUN pip install ".[surya,science]"
ENV PYTHONPYCACHEPREFIX="/app/src/compiled/bytecode"
EXPOSE 8000
HEALTHCHECK CMD curl -f http://localhost:8000/health || exit 1
CMD ["python", "-m", "ocr_service"]
```

- Install via `pyproject.toml` instead of `requirements.ocr.txt`
- Non-editable install for production (`pip install` not `pip install -e`)
- No `PYTHONPATH` hack — package is properly installed
- `PYTHONPYCACHEPREFIX` routes `.pyc` files to `src/compiled/bytecode/`
- `config/` and `prompt/` copied (needed by PipelineConfig and LLM prompts)
- Port 8000 exposed with healthcheck
- Entry point is `python -m ocr_service`

## .gitignore Additions

```
src/compiled/bytecode/
src/compiled/dist/
*.egg-info/
__pycache__/
```

## requirements.ocr.txt

Kept for backward compatibility with a deprecation comment:
```
# Legacy - use pyproject.toml: pip install -e ".[all]"
```

## Scope

**In scope:**
- Create `pyproject.toml`
- Create `src/compiled/` directory structure
- Create `__main__.py`, `workflow.py`, `api/app.py`
- Move and refactor `api/services/*.py` into package
- Update Dockerfile
- Update .gitignore
- Wire DocumentRouter into OCR endpoint

**Out of scope (deferred):**
- Circular dependency in `module/processors/__init__.py`
- Duplicate handwriting detectors
- Inconsistent `__init__.py` exports
- Type checking config (mypy/pyright)
- Linting enforcement
- Integration tests
