# Packaging, Entry Points & Microservices Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add industry-standard Python packaging (pyproject.toml), move API into the installable package, create production and testing entry points, and wire DocumentRouter into the OCR endpoint.

**Architecture:** App factory pattern with FastAPI routers. The `api/` directory moves inside `src/ocr_service/api/`. Two entry modes: `python -m ocr_service` for production, `from ocr_service.workflow import process_document` for testing. Build artifacts go to `src/compiled/`.

**Tech Stack:** Python 3.11+, Hatchling (build backend), FastAPI, uvicorn, pytest

**Spec:** `docs/superpowers/specs/2026-03-13-packaging-microservices-design.md`

---

## Chunk 1: Foundation (pyproject.toml, compiled dir, gitignore)

### Task 1: Create `pyproject.toml`

**Files:**
- Create: `pyproject.toml`

- [ ] **Step 1: Write the test — verify pyproject.toml is valid**

Create `tests/test_packaging.py`:

```python
"""Tests for Python packaging configuration."""
import tomllib
from pathlib import Path


def test_pyproject_toml_exists():
    """pyproject.toml must exist at project root."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    assert toml_path.exists(), "pyproject.toml not found at project root"


def test_pyproject_toml_valid():
    """pyproject.toml must be valid TOML with required sections."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    assert "build-system" in data
    assert data["build-system"]["build-backend"] == "hatchling.build"
    assert "project" in data
    assert data["project"]["name"] == "ocr-service"
    assert data["project"]["requires-python"] == ">=3.11"
    assert "dependencies" in data["project"]
    assert "fastapi>=0.104" in data["project"]["dependencies"]
    assert "python-multipart>=0.0.6" in data["project"]["dependencies"]


def test_pyproject_optional_dependencies():
    """Optional dependency groups must be defined."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    optional = data["project"]["optional-dependencies"]
    assert "surya" in optional
    assert "tesseract" in optional
    assert "easyocr" in optional
    assert "vlm" in optional
    assert "science" in optional
    assert "dev" in optional
    assert "all" in optional


def test_pytest_config_in_pyproject():
    """pytest configuration must be in pyproject.toml."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    pytest_config = data["tool"]["pytest"]["ini_options"]
    assert pytest_config["testpaths"] == ["tests"]
    assert pytest_config["pythonpath"] == ["src"]


def test_hatch_build_config():
    """Hatch build config must output to src/compiled/dist."""
    toml_path = Path(__file__).parent.parent / "pyproject.toml"
    with open(toml_path, "rb") as f:
        data = tomllib.load(f)

    assert data["tool"]["hatch"]["build"]["directory"] == "src/compiled/dist"
    assert data["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["src/ocr_service"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_packaging.py -v`
Expected: FAIL — `pyproject.toml` does not exist

- [ ] **Step 3: Create pyproject.toml**

Create `pyproject.toml` at project root:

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

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_packaging.py -v`
Expected: PASS — all 5 tests

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml tests/test_packaging.py
git commit -m "feat: add pyproject.toml with hatchling build config"
```

---

### Task 2: Create `src/compiled/` directory and `.gitignore`

**Files:**
- Create: `src/compiled/bytecode/.gitkeep`
- Create: `src/compiled/dist/.gitkeep`
- Create: `.gitignore`

- [ ] **Step 1: Write the test**

Append to `tests/test_packaging.py`:

```python
def test_compiled_directory_exists():
    """src/compiled/ directory structure must exist."""
    root = Path(__file__).parent.parent
    assert (root / "src" / "compiled" / "bytecode").is_dir()
    assert (root / "src" / "compiled" / "dist").is_dir()


def test_gitignore_exists():
    """.gitignore must exist at project root."""
    root = Path(__file__).parent.parent
    gitignore = root / ".gitignore"
    assert gitignore.exists()
    content = gitignore.read_text()
    assert "src/compiled/bytecode/" in content
    assert "src/compiled/dist/" in content
    assert "*.egg-info/" in content
    assert "__pycache__/" in content
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_packaging.py::test_compiled_directory_exists tests/test_packaging.py::test_gitignore_exists -v`
Expected: FAIL

- [ ] **Step 3: Create directories and .gitignore**

Create `src/compiled/bytecode/.gitkeep` (empty file).
Create `src/compiled/dist/.gitkeep` (empty file).

Create `.gitignore`:

```
# Python
__pycache__/
*.py[cod]
*.egg-info/
*.egg

# Build artifacts
src/compiled/bytecode/
src/compiled/dist/
dist/
build/

# Virtual environment
.venv/
venv/

# IDE
.idea/
.vscode/
*.swp

# OS
.DS_Store

# Environment
.env
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_packaging.py -v`
Expected: PASS — all 7 tests

- [ ] **Step 5: Commit**

```bash
git add src/compiled/ .gitignore
git commit -m "feat: add compiled directory structure and .gitignore"
```

---

### Task 3: Remove sys.path hack from conftest.py

**Files:**
- Modify: `tests/conftest.py:14-17`

- [ ] **Step 1: Run existing tests to establish baseline**

Run: `.venv/bin/python -m pytest tests/ -v --tb=short 2>&1 | tail -20`
Expected: All existing tests pass

- [ ] **Step 2: Remove sys.path hack from conftest.py**

In `tests/conftest.py`, remove these lines (lines 14-17):

```python
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))  # tests/ → project root → src/
```

The `[tool.pytest.ini_options] pythonpath = ["src"]` in `pyproject.toml` now handles this.

Also remove the `import sys` if it's only used for that path hack.

- [ ] **Step 3: Run tests to verify nothing broke**

Run: `.venv/bin/python -m pytest tests/ -v --tb=short 2>&1 | tail -20`
Expected: All tests still pass — `pythonpath = ["src"]` in pyproject.toml handles imports

- [ ] **Step 4: Commit**

```bash
git add tests/conftest.py
git commit -m "refactor: remove sys.path hack from conftest, use pyproject.toml pythonpath"
```

---

## Chunk 2: Migrate Service Files (must happen before app factory)

Service files are migrated FIRST so that the app factory (Task 8) can import them without broken intermediate states.

### Task 4: Create API package structure

**Files:**
- Create: `src/ocr_service/api/__init__.py`
- Create: `src/ocr_service/api/services/__init__.py`

- [ ] **Step 1: Create the directories and init files**

Create `src/ocr_service/api/__init__.py`:

```python
"""Healthcare OCR Service API package."""
```

Create `src/ocr_service/api/services/__init__.py`:

```python
"""API service routers."""
```

- [ ] **Step 2: Verify importable**

Run: `.venv/bin/python -c "import ocr_service.api; print('OK')"`
Expected: `OK`

- [ ] **Step 3: Commit**

```bash
git add src/ocr_service/api/
git commit -m "feat: create API package structure inside ocr_service"
```

---

### Task 5: Migrate OCR service

**Files:**
- Copy + Modify: `api/services/ocr_service.py` → `src/ocr_service/api/services/ocr_service.py`

- [ ] **Step 1: Copy the file**

Copy `api/services/ocr_service.py` to `src/ocr_service/api/services/ocr_service.py`.

- [ ] **Step 2: Apply transformations**

In the copied file, make these changes:

1. **Remove `import sys`** (line 12)
2. **Remove sys.path hack** (lines 24-25): `sys.path.insert(0, ...)`
3. **Remove standalone app and CORS** (lines 112-128): the `app = FastAPI(...)`, `import os as _os`, `_cors_origins`, `app.add_middleware(...)` block
4. **Remove prefix from router** (line 131): `APIRouter(prefix="/api/smart-ai/ocr")` → `APIRouter()`
5. **Remove tail block** (lines 603-609): `app.include_router(router)` and `if __name__` block
6. **Remove `FastAPI` from import**: `from fastapi import FastAPI, APIRouter, ...` → `from fastapi import APIRouter, ...`

- [ ] **Step 3: Verify importable**

Run: `.venv/bin/python -c "from ocr_service.api.services.ocr_service import router; print('OK:', type(router))"`
Expected: `OK: <class 'fastapi.routing.APIRouter'>`

- [ ] **Step 4: Commit**

```bash
git add src/ocr_service/api/services/ocr_service.py
git commit -m "feat: migrate OCR service into package as APIRouter"
```

---

### Task 6: Migrate FHIR, Embedding, and Search services

**Files:**
- Copy + Modify: `api/services/fhir_service.py` → `src/ocr_service/api/services/fhir_service.py`
- Copy + Modify: `api/services/embedding_service.py` → `src/ocr_service/api/services/embedding_service.py`
- Copy + Modify: `api/services/search_service.py` → `src/ocr_service/api/services/search_service.py`

- [ ] **Step 1: Copy all three files**

- [ ] **Step 2: Apply same transformations to each (same 6 changes as Task 5)**

For each file:
1. Remove `import sys` and `sys.path.insert(...)`
2. Remove standalone `app = FastAPI(...)` and CORS middleware block
3. Change `router = APIRouter(prefix="...")` → `router = APIRouter()`
4. Remove `app.include_router(router)` and `if __name__` block
5. Remove `FastAPI` from the fastapi import line
6. Remove unused `import os as _os` and `_cors_origins`

- [ ] **Step 3: Verify all importable**

Run: `.venv/bin/python -c "
from ocr_service.api.services.fhir_service import router as r1
from ocr_service.api.services.embedding_service import router as r2
from ocr_service.api.services.search_service import router as r3
print('All OK:', type(r1), type(r2), type(r3))
"`
Expected: `All OK: <class 'fastapi.routing.APIRouter'> ...`

- [ ] **Step 4: Commit**

```bash
git add src/ocr_service/api/services/fhir_service.py src/ocr_service/api/services/embedding_service.py src/ocr_service/api/services/search_service.py
git commit -m "feat: migrate FHIR, Embedding, Search services into package as APIRouters"
```

---

## Chunk 3: Entry Points (app factory, __main__, workflow)

### Task 7: Create app factory with tests

**Files:**
- Create: `src/ocr_service/api/app.py`
- Create: `tests/test_app_factory.py`

- [ ] **Step 1: Write the test**

Create `tests/test_app_factory.py`:

```python
"""Tests for the FastAPI app factory."""
from pathlib import Path


def test_app_factory_module_exists():
    """api/app.py must exist inside ocr_service package."""
    path = Path(__file__).parent.parent / "src" / "ocr_service" / "api" / "app.py"
    assert path.exists()


def test_create_app_importable():
    """create_app must be importable."""
    from ocr_service.api.app import create_app
    assert callable(create_app)


def test_create_app_returns_fastapi():
    """create_app must return a FastAPI instance."""
    from fastapi import FastAPI
    from ocr_service.api.app import create_app

    app = create_app()
    assert isinstance(app, FastAPI)


def test_app_has_health_endpoint():
    """App must have a /health endpoint."""
    from fastapi.testclient import TestClient
    from ocr_service.api.app import create_app

    app = create_app()
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_app_mounts_ocr_router():
    """App must have routes under /api/smart-ai/ocr."""
    from ocr_service.api.app import create_app

    app = create_app()
    paths = [route.path for route in app.routes]
    assert any("/api/smart-ai/ocr" in p for p in paths)


def test_all_service_routers_mounted():
    """All four service routers must be mounted."""
    from fastapi.testclient import TestClient
    from ocr_service.api.app import create_app

    app = create_app()
    client = TestClient(app)

    # OCR health
    r = client.get("/api/smart-ai/ocr/health")
    assert r.status_code == 200

    # FHIR health
    r = client.get("/api/smart-ai/fhir/health")
    assert r.status_code == 200

    # Embed health
    r = client.get("/api/smart-ai/embed/health")
    assert r.status_code == 200
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_app_factory.py -v`
Expected: FAIL — `ocr_service.api.app` not found

- [ ] **Step 3: Create app.py**

Create `src/ocr_service/api/app.py`:

```python
"""FastAPI application factory."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import os


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Mounts all service routers under their respective prefixes.
    """
    app = FastAPI(
        title="Healthcare OCR Service",
        description="Multi-engine OCR with ABDM-compliant FHIR R4 conversion",
        version="1.0.0",
    )

    # CORS
    cors_origins = os.getenv("CORS_ALLOWED_ORIGINS", "*").split(",")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False if cors_origins == ["*"] else True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Mount service routers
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

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_app_factory.py -v`
Expected: PASS — all 6 tests

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/api/app.py tests/test_app_factory.py
git commit -m "feat: add app factory mounting all service routers"
```

---

### Task 8: Create `src/ocr_service/__main__.py`

**Files:**
- Create: `src/ocr_service/__main__.py`
- Test: `tests/test_packaging.py` (append)

- [ ] **Step 1: Write the test**

Append to `tests/test_packaging.py`:

```python
def test_main_module_exists():
    """__main__.py must exist for python -m ocr_service."""
    main_path = Path(__file__).parent.parent / "src" / "ocr_service" / "__main__.py"
    assert main_path.exists()


def test_main_module_imports_create_app():
    """__main__.py must import create_app."""
    import ast
    main_path = Path(__file__).parent.parent / "src" / "ocr_service" / "__main__.py"
    source = main_path.read_text()
    tree = ast.parse(source)
    import_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.names:
            for alias in node.names:
                import_names.append(alias.name)
    assert "create_app" in import_names
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_packaging.py::test_main_module_exists -v`
Expected: FAIL

- [ ] **Step 3: Create __main__.py**

Create `src/ocr_service/__main__.py`:

```python
"""Start the Healthcare OCR Service.

Usage:
    python -m ocr_service
"""
import uvicorn

from ocr_service.api.app import create_app

app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_packaging.py::test_main_module_exists tests/test_packaging.py::test_main_module_imports_create_app -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/__main__.py tests/test_packaging.py
git commit -m "feat: add __main__.py for python -m ocr_service entry point"
```

---

### Task 9: Create `src/ocr_service/workflow.py`

**Files:**
- Create: `src/ocr_service/workflow.py`
- Create: `tests/test_workflow.py`

- [ ] **Step 1: Write the test**

Create `tests/test_workflow.py`:

```python
"""Tests for workflow direct-call entry point."""
from unittest.mock import patch, MagicMock
from pathlib import Path


def test_workflow_module_exists():
    """workflow.py must exist."""
    path = Path(__file__).parent.parent / "src" / "ocr_service" / "workflow.py"
    assert path.exists()


def test_process_document_importable():
    """process_document must be importable."""
    from ocr_service.workflow import process_document
    assert callable(process_document)


@patch("ocr_service.workflow.DocumentRouter")
@patch("ocr_service.workflow.PipelineConfig")
def test_process_document_initializes_and_cleans_up(mock_config_cls, mock_router_cls):
    """process_document must initialize router and cleanup after."""
    from ocr_service.workflow import process_document

    mock_config = MagicMock()
    mock_config_cls.from_env.return_value = mock_config

    mock_router = MagicMock()
    mock_router_cls.return_value = mock_router
    mock_router.process_document.return_value = MagicMock()

    result = process_document("/fake/path.pdf")

    mock_router_cls.assert_called_once_with(mock_config)
    mock_router.initialize.assert_called_once()
    mock_router.process_document.assert_called_once_with("/fake/path.pdf")
    mock_router.cleanup.assert_called_once()


@patch("ocr_service.workflow.DocumentRouter")
@patch("ocr_service.workflow.PipelineConfig")
def test_process_document_cleans_up_on_error(mock_config_cls, mock_router_cls):
    """cleanup must run even if processing raises."""
    from ocr_service.workflow import process_document

    mock_config = MagicMock()
    mock_config_cls.from_env.return_value = mock_config

    mock_router = MagicMock()
    mock_router_cls.return_value = mock_router
    mock_router.process_document.side_effect = RuntimeError("OCR failed")

    try:
        process_document("/fake/path.pdf")
    except RuntimeError:
        pass

    mock_router.cleanup.assert_called_once()


@patch("ocr_service.workflow.DocumentRouter")
def test_process_document_accepts_custom_config(mock_router_cls):
    """process_document must accept a custom PipelineConfig."""
    from ocr_service.workflow import process_document
    from ocr_service.core.config.pipeline_config import PipelineConfig

    custom_config = MagicMock(spec=PipelineConfig)
    mock_router = MagicMock()
    mock_router_cls.return_value = mock_router
    mock_router.process_document.return_value = MagicMock()

    process_document("/fake/path.pdf", config=custom_config)

    mock_router_cls.assert_called_once_with(custom_config)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_workflow.py -v`
Expected: FAIL — `workflow.py` not found

- [ ] **Step 3: Create workflow.py**

Create `src/ocr_service/workflow.py`:

```python
"""Direct document processing without API server.

Usage from Claude Code or any script:
    from ocr_service.workflow import process_document
    result = process_document("/path/to/file.pdf")
"""
from __future__ import annotations

from ocr_service.core.orchestrator.document_router import DocumentRouter
from ocr_service.core.orchestrator.data_types import DocumentResult
from ocr_service.core.config.pipeline_config import PipelineConfig


def process_document(file_path: str, config: PipelineConfig | None = None) -> DocumentResult:
    """Process a document file directly.

    Args:
        file_path: Path to PDF or image file.
        config: Optional pipeline config. Uses default if not provided.

    Returns:
        DocumentResult with extracted text and metadata.
    """
    config = config or PipelineConfig.from_env()
    router = DocumentRouter(config)
    router.initialize()
    try:
        return router.process_document(file_path)
    finally:
        router.cleanup()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_workflow.py -v`
Expected: PASS — all 5 tests

- [ ] **Step 5: Commit**

```bash
git add src/ocr_service/workflow.py tests/test_workflow.py
git commit -m "feat: add workflow.py for direct document processing entry point"
```

---

## Chunk 4: Cleanup and Dockerfile

### Task 10: Delete old api/ service files (keep unified_api.py for now)

**Files:**
- Delete: `api/run_services.py`
- Delete: `api/services/ocr_service.py`
- Delete: `api/services/fhir_service.py`
- Delete: `api/services/embedding_service.py`
- Delete: `api/services/search_service.py`
- Delete: `api/services/__init__.py`
- Keep: `api/unified_api.py` — contains ~600 lines of LLM prompts, vision processing, and config logic not yet extracted. Will be decomposed in a follow-up plan.
- Keep: `api/__init__.py` — kept while `unified_api.py` remains

Note: The 4 service files were copied (not moved) in Tasks 5-6, so the originals are removed here. `run_services.py` is superseded by `python -m ocr_service`. `unified_api.py` is NOT deleted yet — its unique business logic (LLM prompt functions, vision endpoints, `/config` route) must be extracted into `src/ocr_service/module/medical/llm_prompts.py` and the OCR service router in a follow-up plan before deletion.

- [ ] **Step 1: Verify new API works before deleting old files**

Run: `.venv/bin/python -m pytest tests/test_app_factory.py -v`
Expected: PASS — confirms new API is functional

- [ ] **Step 2: Delete old service files (keep unified_api.py)**

```bash
rm api/run_services.py
rm api/services/ocr_service.py api/services/fhir_service.py api/services/embedding_service.py api/services/search_service.py
rm api/services/__init__.py
rmdir api/services
```

- [ ] **Step 3: Verify tests still pass**

Run: `.venv/bin/python -m pytest tests/ -v --tb=short 2>&1 | tail -20`
Expected: All tests pass

- [ ] **Step 4: Commit**

```bash
git add -A api/
git commit -m "refactor: remove old api/services/ and run_services.py, replaced by src/ocr_service/api/"
```

---

### Task 11: Update Dockerfile

**Files:**
- Modify: `Dockerfile`

- [ ] **Step 1: Update Dockerfile**

Replace the build/install and runtime sections. Keep the system dependencies (apt-get) unchanged.

Remove `ENV PYTHONPATH="/app/src"`.

Replace from `COPY requirements.ocr.txt` through `CMD [...]` with:

```dockerfile
# Copy build config first for better caching
COPY pyproject.toml .

# Copy source code
COPY src/ ./src/
COPY config/ ./config/
COPY prompt/ ./prompt/

# Install package
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[surya,science]"

# Route bytecode to compiled directory
ENV PYTHONPYCACHEPREFIX="/app/src/compiled/bytecode"

# Create directories for input/output
RUN mkdir -p /app/input /app/output /app/logs

# Expose the unified API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run via package entry point
CMD ["python", "-m", "ocr_service"]
```

- [ ] **Step 2: Commit**

```bash
git add Dockerfile
git commit -m "refactor: update Dockerfile to use pyproject.toml and python -m ocr_service"
```

---

### Task 12: Deprecate requirements.ocr.txt

**Files:**
- Modify: `requirements.ocr.txt:1` (add comment at top)

- [ ] **Step 1: Add deprecation comment**

Add as the first line of `requirements.ocr.txt`:

```
# Legacy - use pyproject.toml: pip install -e ".[all]"
```

- [ ] **Step 2: Commit**

```bash
git add requirements.ocr.txt
git commit -m "docs: deprecate requirements.ocr.txt in favor of pyproject.toml"
```

---

### Task 13: Run full test suite and verify all entry points

**Files:** None (verification only)

- [ ] **Step 1: Run all tests**

Run: `.venv/bin/python -m pytest tests/ -v --tb=short 2>&1 | tail -30`
Expected: All tests pass (existing 68 + new ~20 = ~88 tests)

- [ ] **Step 2: Verify app starts**

Run: `.venv/bin/python -c "from ocr_service.api.app import create_app; app = create_app(); print('App created:', app.title)"`
Expected: `App created: Healthcare OCR Service`

- [ ] **Step 3: Verify workflow entry point**

Run: `.venv/bin/python -c "from ocr_service.workflow import process_document; print('Workflow importable:', callable(process_document))"`
Expected: `Workflow importable: True`

- [ ] **Step 4: Verify __main__ is parseable**

Run: `.venv/bin/python -c "import ast; ast.parse(open('src/ocr_service/__main__.py').read()); print('__main__.py valid')"`
Expected: `__main__.py valid`

- [ ] **Step 5: Verify old service files are gone**

Run: `ls api/services/ 2>&1`
Expected: `ls: api/services/: No such file or directory`

Run: `ls api/unified_api.py 2>&1`
Expected: File still exists (kept for follow-up decomposition)

---

## Summary

| Task | Description | Files | Tests |
|------|-------------|-------|-------|
| 1 | Create pyproject.toml | 1 new | 5 |
| 2 | Create compiled/ dir + .gitignore | 3 new | 2 |
| 3 | Remove sys.path from conftest | 1 modified | 0 (regression) |
| 4 | Create API package structure | 2 new | 0 (import check) |
| 5 | Migrate OCR service | 1 copy+modify | 0 (import check) |
| 6 | Migrate FHIR, Embed, Search services | 3 copy+modify | 0 (import check) |
| 7 | Create app factory with tests | 1 new | 6 |
| 8 | Create __main__.py | 1 new | 2 |
| 9 | Create workflow.py | 1 new | 5 |
| 10 | Delete old api/services + run_services | 6 deleted | 0 (regression) |
| 11 | Update Dockerfile | 1 modified | 0 |
| 12 | Deprecate requirements.ocr.txt | 1 modified | 0 |
| 13 | Full verification | 0 | ~88 total |
| **Total** | | **~15 files changed** | **~20 new tests** |

## Deferred Items (Follow-Up Plan Required)

These items are in the spec's "In scope" list but deferred from THIS plan because they require deeper changes beyond packaging restructure:

| Item | Spec Reference | Reason for Deferral |
|------|----------------|---------------------|
| **Wire DocumentRouter into OCR endpoint** | Spec line 297 | Requires refactoring OCR service's `perform_ocr()` chain to use DocumentRouter instead of direct engine calls. `workflow.py` uses DocumentRouter for direct testing. HTTP endpoint wiring is a separate task. |
| **Decompose `unified_api.py`** | Spec lines 219-227 | 600+ lines of LLM prompt functions, vision processing, and `/config` endpoint need extraction to `src/ocr_service/module/medical/llm_prompts.py` and absorption into OCR service router. `unified_api.py` is kept (not deleted) until this work is done. |
| **Delete `api/unified_api.py`** | Spec line 232 | Blocked by decomposition above — deleting before extracting would lose business logic. |
