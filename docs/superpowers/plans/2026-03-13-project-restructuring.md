# Project Restructuring Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restructure the Healthcare OCR project from a messy flat layout into a clean, well-organized codebase with clear module boundaries — Big Bang approach.

**Architecture:** Rename `src/pyt/` to `src/ocr_service/`, group 40+ flat module files into 5 subdirectories (`detectors/`, `extraction/`, `medical/`, `quality/`, `infrastructure/`), consolidate duplicates, move tests to top-level `tests/`, move scripts to `scripts/`, clean `enabler/`, refactor `unified_api.py` to delegate to services, and update all imports.

**Tech Stack:** Python, FastAPI, pytest

**Spec:** `docs/superpowers/specs/2026-03-13-project-restructuring-design.md`

---

## Chunk 1: Setup & File Moves

### Task 1: Initialize Git & Create Safety Branch

This project is not yet a git repository. Initialize one for rollback safety.

**Files:**
- Create: `.gitignore`

- [ ] **Step 1: Initialize git repository**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
git init
```

- [ ] **Step 2: Create .gitignore**

```
__pycache__/
*.pyc
*.pyo
*.egg-info/
.env
*.log
.venv/
venv/
dist/
build/
~$*
.DS_Store
```

- [ ] **Step 3: Initial commit of current state**

```bash
git add -A
git commit -m "chore: initial commit before project restructuring"
```

- [ ] **Step 4: Create feature branch**

```bash
git checkout -b restructure/cleanup
```

---

### Task 2: Create New Directory Structure

Create all new directories that don't exist yet.

- [ ] **Step 1: Create new directories**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract

# Root-level
mkdir -p scripts
mkdir -p tests/accuracy tests/api tests/compliance tests/fixtures tests/performance tests/security tests/unit tests/utils
mkdir -p config/environments

# Module subdirectories
mkdir -p src/pyt/module/detectors
mkdir -p src/pyt/module/extraction
mkdir -p src/pyt/module/quality
mkdir -p src/pyt/module/infrastructure
```

- [ ] **Step 2: Create `__init__.py` files for new directories**

Create empty `__init__.py` in each new package directory:

```bash
touch tests/__init__.py
touch tests/accuracy/__init__.py
touch tests/api/__init__.py
touch tests/compliance/__init__.py
touch tests/fixtures/__init__.py
touch tests/performance/__init__.py
touch tests/security/__init__.py
touch tests/unit/__init__.py
touch tests/utils/__init__.py
touch src/pyt/module/detectors/__init__.py
touch src/pyt/module/extraction/__init__.py
touch src/pyt/module/quality/__init__.py
touch src/pyt/module/infrastructure/__init__.py
touch src/pyt/module/medical/__init__.py  # Does NOT exist yet — must create
```

Note: Do NOT create `scripts/__init__.py` — scripts are standalone executables, not a Python package.

Also create missing `__init__.py` for existing directories:

```bash
touch src/pyt/core/orchestrator/__init__.py  # if missing
touch src/pyt/core/api/__init__.py           # if missing
```

- [ ] **Step 3: Verify directories exist**

```bash
ls -d scripts tests/accuracy tests/api src/pyt/module/detectors src/pyt/module/extraction src/pyt/module/quality src/pyt/module/infrastructure config/environments
```

Expected: All directories listed without errors.

---

### Task 3: Move Module Files Into Subdirectories

Move flat files from `src/pyt/module/` into their new subdirectory homes.

- [ ] **Step 1: Move detector files**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
mv src/pyt/module/checkbox_detector.py src/pyt/module/detectors/
mv src/pyt/module/form_detector.py src/pyt/module/detectors/
mv src/pyt/module/handwriting_detector.py src/pyt/module/detectors/
mv src/pyt/module/input_detector.py src/pyt/module/detectors/
mv src/pyt/module/symbol_detector.py src/pyt/module/detectors/
mv src/pyt/module/table_detector.py src/pyt/module/detectors/
```

- [ ] **Step 2: Move extraction files**

```bash
mv src/pyt/module/table_extractor.py src/pyt/module/extraction/
mv src/pyt/module/table_reconstructor.py src/pyt/module/extraction/
mv src/pyt/module/text_extractor.py src/pyt/module/extraction/
# PDF files stay for now — will be consolidated in Task 8
mv src/pyt/module/pdf_extractor.py src/pyt/module/extraction/
mv src/pyt/module/pdf_handler.py src/pyt/module/extraction/
mv src/pyt/module/pdf_page_splitter.py src/pyt/module/extraction/
```

- [ ] **Step 3: Move medical files into existing medical/ subdirectory**

```bash
mv src/pyt/module/medical_context_validator.py src/pyt/module/medical/
mv src/pyt/module/medical_language_model.py src/pyt/module/medical/
mv src/pyt/module/medical_spell_corrector.py src/pyt/module/medical/
mv src/pyt/module/confusion_pair_corrector.py src/pyt/module/medical/
mv src/pyt/module/medical_table_processor.py src/pyt/module/medical/
mv src/pyt/module/unit_normalizer.py src/pyt/module/medical/
mv src/pyt/module/universal_medical_filters.py src/pyt/module/medical/
```

- [ ] **Step 4: Move FHIR into medical/**

```bash
mv src/pyt/module/fhir/fhir_converter_abdm.py src/pyt/module/medical/
# Remove now-empty fhir directory (has __init__.py with re-exports that are no longer needed)
rm -rf src/pyt/module/fhir/
```

**Important:** The old `fhir/__init__.py` had `from .fhir_converter_abdm import FHIRConverterABDM`. Add this re-export to `medical/__init__.py`:

```python
# In src/pyt/module/medical/__init__.py, add:
from .fhir_converter_abdm import FHIRConverterABDM
```

Also handle any code that imports `from pyt.module.fhir import FHIRConverterABDM`:
```bash
find . -name "*.py" -exec grep -l "from.*module\.fhir import" {} +
```
Update these to `from ocr_service.module.medical.fhir_converter_abdm import FHIRConverterABDM` (will be handled in Task 14, but note for awareness).

- [ ] **Step 5: Move quality files**

```bash
mv src/pyt/module/confidence_selector.py src/pyt/module/quality/
mv src/pyt/module/consensus_builder.py src/pyt/module/quality/
mv src/pyt/module/pattern_validators.py src/pyt/module/quality/
mv src/pyt/module/quality_scorer.py src/pyt/module/quality/
```

- [ ] **Step 6: Move infrastructure files**

```bash
mv src/pyt/module/adaptive_learning_system.py src/pyt/module/infrastructure/
mv src/pyt/module/metrics_dashboard.py src/pyt/module/infrastructure/
mv src/pyt/module/parallel_processor.py src/pyt/module/infrastructure/
mv src/pyt/module/performance_monitor.py src/pyt/module/infrastructure/
```

- [ ] **Step 7: Verify module/ has only cross-cutting files remaining**

```bash
ls src/pyt/module/*.py
```

Expected remaining files at module root:
- `__init__.py`
- `background_cleaner.py`
- `engine_adapter.py`
- `fallback_manager.py`
- `geometry_processor.py`
- `layoutparser_integration.py`
- `model_loader.py`
- `noise_filters.py`
- `orchestrator_config.py`
- `profile_models.py`

These are cross-cutting utilities that don't fit into one subdirectory.

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "refactor: organize module/ flat files into subdirectories

Move detectors, extraction, medical, quality, and infrastructure
files into grouped subdirectories for better organization."
```

---

### Task 4: Move Root Scripts to `scripts/`

- [ ] **Step 1: Move processing scripts**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
mv process_samples.py scripts/
mv process_samples_simple.py scripts/
mv process_all_with_quality.py scripts/
mv process_multilingual.py scripts/
mv process_and_convert_to_fhir.py scripts/
mv intelligent_ocr_pipeline.py scripts/
```

- [ ] **Step 2: Verify `app.py` stays at root**

```bash
ls app.py
```

Expected: `app.py` exists at root (Streamlit entry point, stays).

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "refactor: move processing scripts to scripts/ directory"
```

---

### Task 5: Move Tests to Top-Level `tests/`

- [ ] **Step 1: Move test subdirectories from `src/pyt/test/`**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract

# Move subdirectory contents
cp -r src/pyt/test/accuracy/* tests/accuracy/
cp -r src/pyt/test/api/* tests/api/
cp -r src/pyt/test/compliance/* tests/compliance/
cp -r src/pyt/test/fixtures/* tests/fixtures/
cp -r src/pyt/test/performance/* tests/performance/
cp -r src/pyt/test/security/* tests/security/
cp -r src/pyt/test/unit/* tests/unit/
cp -r src/pyt/test/utils/* tests/utils/
```

- [ ] **Step 2: Move top-level test files from `src/pyt/test/`**

```bash
mv src/pyt/test/conftest.py tests/
mv src/pyt/test/__init__.py tests/
mv src/pyt/test/quick_test_enhanced.py tests/
mv src/pyt/test/test_basic_functionality.py tests/
mv src/pyt/test/test_device_config.py tests/
mv src/pyt/test/test_dynamic_orchestrator_integration.py tests/
mv src/pyt/test/test_dynamic_orchestrator.py tests/
mv src/pyt/test/test_imports.py tests/
mv src/pyt/test/test_integrated_modules.py tests/
mv src/pyt/test/test_modular_profiler.py tests/
mv src/pyt/test/test_ocr_process.py tests/
mv src/pyt/test/test_prescription_integration.py tests/
mv src/pyt/test/test_simple_profiler.py tests/
mv src/pyt/test/test_streamlit_app.py tests/
mv src/pyt/test/test_surya_engine.py tests/
```

- [ ] **Step 3: Move stray test files**

```bash
# Test files mixed into business code
mv src/pyt/module/test_orchestrator.py tests/
mv src/pyt/module/test_framework.py tests/

# Stray test at src/ root
mv src/test_layout_detection_compilation.py tests/
```

- [ ] **Step 3.5: Verify test files were copied correctly**

```bash
# Spot-check that files exist in destination
ls tests/accuracy/test_ocr_accuracy.py
ls tests/api/test_healthcare_api.py
ls tests/unit/test_text_utils.py
```

Expected: All files exist. Only proceed to delete old directory after confirming.

- [ ] **Step 4: Fix conftest.py**

The `conftest.py` has imports from `healthcare_ocr_nlp` (a non-existent module) and `sys.path` manipulation. Fix both:

1. Update `sys.path.insert` — after moving from `src/pyt/test/conftest.py` to `tests/conftest.py`, the path to `src/` changes:
   ```python
   # Old: sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
   # New: sys.path.insert(0, str(Path(__file__).parent / "src"))
   ```

2. Replace ALL `healthcare_ocr_nlp.*` imports with `ocr_service.*` equivalents. Read `conftest.py` first to identify all imports, then map each to the correct `ocr_service.*` path. If a referenced class doesn't exist in the codebase, comment out the import.

- [ ] **Step 5: Remove old test directory**

```bash
rm -rf src/pyt/test/
```

- [ ] **Step 6: Verify tests directory**

```bash
ls tests/*.py | wc -l
ls tests/*/  | head -20
```

Expected: ~18 test files at top level + 8 subdirectories with test files.

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "refactor: move all tests to top-level tests/ directory"
```

---

### Task 6: Move Config & Clean Build Artifacts

- [ ] **Step 1: Move production config**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
mv src/pyt/config/environments/production.py config/environments/
```

- [ ] **Step 2: Remove old config directory**

```bash
rm -rf src/pyt/config/
```

- [ ] **Step 3: Delete build artifacts**

```bash
rm -rf src/healthcare_ocr_system.egg-info/
```

- [ ] **Step 4: Delete Word temp file**

```bash
rm -f "docs/~\$althcare_OCR_Framework_Capabilities.docx"
```

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: consolidate config to root config/, remove build artifacts"
```

---

### Task 7: Rename Package `pyt` → `ocr_service`

This is the most impactful change — touches every import.

- [ ] **Step 1: Rename the directory**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
mv src/pyt src/ocr_service
```

- [ ] **Step 2: Verify the rename**

```bash
ls src/ocr_service/__init__.py
ls src/ocr_service/core/engines/surya_engine.py
```

Expected: Both files exist at new paths.

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "refactor: rename package pyt → ocr_service"
```

---

## Chunk 2: Enabler Cleanup & Duplicate Consolidation

### Task 8: Clean Up `enabler/` Directory

Delete dead and duplicate files.

- [ ] **Step 1: Delete dead files (broken imports)**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
rm enabler/apis/healthcare_api.py
rm enabler/streamlit/streamlit_app.py
rm enabler/scripts/main.py
rm enabler/scripts/api_server.py
rm enabler/scripts/start_healthcare_api.py
rm enabler/scripts/process_folder.py
```

- [ ] **Step 2: Delete duplicate tools**

```bash
rm enabler/tools/simple_orphan_finder.py
rm enabler/tools/quick_orphan_finder.py
rm enabler/tools/simple_dependency_analyzer.py
rm enabler/tools/simple_httpclient.py
rm enabler/tools/simple_py3.py
```

- [ ] **Step 3: Remove empty directories**

```bash
rmdir enabler/apis/ 2>/dev/null || rm -rf enabler/apis/
rmdir enabler/streamlit/ 2>/dev/null || rm -rf enabler/streamlit/
```

- [ ] **Step 4: Fix `healthcare_ocr_nlp` imports in remaining enabler files**

Some kept files (e.g., `demo_ocr_workflow.py`, `batch_process_prescriptions.py`) may import from the non-existent `healthcare_ocr_nlp` module. Check and fix:

```bash
grep -rn "healthcare_ocr_nlp" enabler/ --include="*.py"
```

For each match: either update the import to `ocr_service.*` with the correct path, or comment out the import if the referenced class doesn't exist in the codebase. These are reference scripts, so commenting out broken imports with a `# TODO: update import path` note is acceptable.

- [ ] **Step 5: Verify remaining enabler/ structure**

```bash
find enabler/ -type f -name "*.py" | sort
```

Expected: 8 scripts + 5 tools + 1 monitoring = 14 Python files.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "refactor: clean enabler/ — remove 6 dead + 5 duplicate files"
```

---

### Task 9: Delete Duplicate Source Files

Remove files that have been superseded by consolidated or moved versions.

- [ ] **Step 1: Delete duplicate image preprocessor**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
rm src/ocr_service/module/image_preprocessor.py
```

This is the unused duplicate. `core/image_preprocessor_advanced.py` is the kept version.

- [ ] **Step 2: Verify deletions**

```bash
# These should NOT exist:
ls src/ocr_service/module/image_preprocessor.py 2>&1
ls src/ocr_service/module/fhir/ 2>&1
ls src/ocr_service/config/ 2>&1
ls src/healthcare_ocr_system.egg-info/ 2>&1
```

Expected: All return "No such file or directory".

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "refactor: remove duplicate image_preprocessor.py"
```

---

### Task 10: Consolidate PDF Handlers

Merge 3 PDF files into single `extraction/pdf_handler.py`.

**Files:**
- Read: `src/ocr_service/module/extraction/pdf_extractor.py`
- Read: `src/ocr_service/module/extraction/pdf_handler.py`
- Read: `src/ocr_service/module/extraction/pdf_page_splitter.py`
- Modify: `src/ocr_service/module/extraction/pdf_handler.py`
- Delete: `src/ocr_service/module/extraction/pdf_extractor.py`
- Delete: `src/ocr_service/module/extraction/pdf_page_splitter.py`

- [ ] **Step 1: Read all three PDF files**

Read all three files to understand their classes and methods:
- `pdf_extractor.py` — `PDFPageExtractor` class
- `pdf_handler.py` — `PDFHandler` class
- `pdf_page_splitter.py` — `PDFPageSplitter` class

- [ ] **Step 2: Merge into single `pdf_handler.py`**

Combine all three classes into `src/ocr_service/module/extraction/pdf_handler.py`:
- Keep `PDFHandler` as the main class
- Add `PDFPageExtractor` methods as methods on `PDFHandler` (or keep as separate class in same file)
- Add `PDFPageSplitter` methods as methods on `PDFHandler` (or keep as separate class in same file)
- Preserve all public APIs for backward compatibility
- Update internal imports between the classes

- [ ] **Step 3: Delete redundant files**

```bash
rm src/ocr_service/module/extraction/pdf_extractor.py
rm src/ocr_service/module/extraction/pdf_page_splitter.py
```

- [ ] **Step 4: Update `extraction/__init__.py`**

```python
from .pdf_handler import PDFHandler
from .table_extractor import TableExtractor
from .text_extractor import TextExtractor
```

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: consolidate 3 PDF handlers into single pdf_handler.py"
```

---

### Task 11: Consolidate Entity Extractors

Merge 2 entity extractor files into single `medical/entity_extractor.py`.

**Files:**
- Read: `src/ocr_service/module/medical/entity_extractor.py`
- Read: `src/ocr_service/module/medical/medical_entity_extractor.py`
- Modify: `src/ocr_service/module/medical/entity_extractor.py`
- Delete: `src/ocr_service/module/medical/medical_entity_extractor.py`

- [ ] **Step 1: Read both entity extractor files**

Understand the class hierarchy:
- `entity_extractor.py` — `EntityExtractor` (generic base)
- `medical_entity_extractor.py` — `MedicalEntityExtractor` (specialized)

- [ ] **Step 2: Merge into single `entity_extractor.py`**

In `src/ocr_service/module/medical/entity_extractor.py`:
- Keep `EntityExtractor` as the base class
- Add `MedicalEntityExtractor` inheriting from `EntityExtractor`
- Both classes in one file
- Preserve all public methods and attributes

- [ ] **Step 3: Delete redundant file**

```bash
rm src/ocr_service/module/medical/medical_entity_extractor.py
```

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "refactor: consolidate entity extractors into single file"
```

---

### Task 12: Fix AlertManager Naming Conflict

**Files:**
- Modify: `src/ocr_service/module/infrastructure/performance_monitor.py`

- [ ] **Step 1: Read performance_monitor.py**

Find the `AlertManager` class definition.

- [ ] **Step 2: Rename class**

In `src/ocr_service/module/infrastructure/performance_monitor.py`:
- Rename `class AlertManager` → `class PerformanceAlertManager`
- Update all internal references to `AlertManager` within the file
- Update `self.__class__.__name__` references if any

- [ ] **Step 3: Search for external references**

```bash
grep -r "from.*performance_monitor.*import.*AlertManager" src/ api/ tests/ app.py
```

Update any imports found to use `PerformanceAlertManager`.

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "refactor: rename AlertManager → PerformanceAlertManager in performance_monitor.py"
```

---

## Chunk 3: Import Migration

### Task 13: Update All Imports — Package Rename (`pyt` → `ocr_service`)

This is the largest task. Every file that imports from `pyt.*` must be updated.

- [ ] **Step 1: Find all files with `pyt` imports**

```bash
grep -rn "from pyt\." src/ api/ tests/ app.py scripts/ enabler/ --include="*.py" -l
grep -rn "import pyt\." src/ api/ tests/ app.py scripts/ enabler/ --include="*.py" -l
```

- [ ] **Step 2: Bulk replace `from pyt.` → `from ocr_service.` across all Python files**

```bash
find src/ api/ tests/ scripts/ enabler/ -name "*.py" -exec sed -i '' 's/from pyt\./from ocr_service./g' {} +
find src/ api/ tests/ scripts/ enabler/ -name "*.py" -exec sed -i '' 's/import pyt\./import ocr_service./g' {} +
```

Also update `app.py` at root:
```bash
sed -i '' 's/from pyt\./from ocr_service./g' app.py
sed -i '' 's/import pyt\./import ocr_service./g' app.py
```

- [ ] **Step 3: Fix relative imports for all files moved one level deeper**

Files moved from `module/X.py` to `module/subdir/X.py` are now one directory level deeper. Every relative import `from ..` must become `from ...` (add one dot).

**Affected directories and their files:**

```bash
# Fix relative imports in detectors/ (were at module/, now at module/detectors/)
for file in src/ocr_service/module/detectors/*.py; do
  sed -i '' 's/from \.\.core/from ...core/g' "$file"
  sed -i '' 's/from \.\.shared/from ...shared/g' "$file"
  sed -i '' 's/from \.\.module/from ...module/g' "$file"
done

# Fix relative imports in extraction/
for file in src/ocr_service/module/extraction/*.py; do
  sed -i '' 's/from \.\.core/from ...core/g' "$file"
  sed -i '' 's/from \.\.shared/from ...shared/g' "$file"
done

# Fix relative imports in quality/
for file in src/ocr_service/module/quality/*.py; do
  sed -i '' 's/from \.\.core/from ...core/g' "$file"
  sed -i '' 's/from \.\.shared/from ...shared/g' "$file"
done

# Fix relative imports in infrastructure/
for file in src/ocr_service/module/infrastructure/*.py; do
  sed -i '' 's/from \.\.core/from ...core/g' "$file"
  sed -i '' 's/from \.\.shared/from ...shared/g' "$file"
done

# Fix relative imports in medical/ for NEWLY MOVED files only
# (files already in medical/ like entity_extractor.py, document_classifier.py, prescription_parser.py
#  already have correct relative import depth — do NOT modify those)
for f in medical_context_validator medical_language_model medical_spell_corrector confusion_pair_corrector medical_table_processor unit_normalizer universal_medical_filters fhir_converter_abdm; do
  if [ -f "src/ocr_service/module/medical/$f.py" ]; then
    sed -i '' 's/from \.\.core/from ...core/g' "src/ocr_service/module/medical/$f.py"
    sed -i '' 's/from \.\.shared/from ...shared/g' "src/ocr_service/module/medical/$f.py"
  fi
done
```

**Also fix cross-references between moved files.** For example, `pdf_handler.py` (now in `extraction/`) may import `from .image_preprocessor import ImagePreprocessor`. Since `image_preprocessor.py` is deleted (Task 9), update to:
```python
from ...core.image_preprocessor_advanced import AdvancedImagePreprocessor
```

Search for any remaining broken relative imports:
```bash
grep -rn "from \.\." src/ocr_service/module/detectors/ src/ocr_service/module/extraction/ src/ocr_service/module/quality/ src/ocr_service/module/infrastructure/ --include="*.py"
```

Verify each import points to a file that exists at that relative path.

- [ ] **Step 4: Verify no `pyt.` references remain**

```bash
grep -rn "from pyt\.\|import pyt\." src/ api/ tests/ app.py scripts/ enabler/ --include="*.py"
```

Expected: No output (zero matches).

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "refactor: update all imports pyt → ocr_service"
```

---

### Task 14: Update Imports for Moved Module Files

Files that were moved to subdirectories need their import paths updated everywhere.

- [ ] **Step 1: Update detector imports**

Find and replace across all files:

| Old import | New import |
|---|---|
| `from ocr_service.module.checkbox_detector` | `from ocr_service.module.detectors.checkbox_detector` |
| `from ocr_service.module.form_detector` | `from ocr_service.module.detectors.form_detector` |
| `from ocr_service.module.handwriting_detector` | `from ocr_service.module.detectors.handwriting_detector` |
| `from ocr_service.module.input_detector` | `from ocr_service.module.detectors.input_detector` |
| `from ocr_service.module.symbol_detector` | `from ocr_service.module.detectors.symbol_detector` |
| `from ocr_service.module.table_detector` | `from ocr_service.module.detectors.table_detector` |

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
for f in checkbox_detector form_detector handwriting_detector input_detector symbol_detector table_detector; do
  find . -name "*.py" -exec sed -i '' "s/from ocr_service\.module\.$f/from ocr_service.module.detectors.$f/g" {} +
done
```

- [ ] **Step 2: Update extraction imports**

| Old import | New import |
|---|---|
| `from ocr_service.module.table_extractor` | `from ocr_service.module.extraction.table_extractor` |
| `from ocr_service.module.table_reconstructor` | `from ocr_service.module.extraction.table_reconstructor` |
| `from ocr_service.module.text_extractor` | `from ocr_service.module.extraction.text_extractor` |
| `from ocr_service.module.pdf_extractor` | `from ocr_service.module.extraction.pdf_handler` |
| `from ocr_service.module.pdf_handler` | `from ocr_service.module.extraction.pdf_handler` |
| `from ocr_service.module.pdf_page_splitter` | `from ocr_service.module.extraction.pdf_handler` |

```bash
for f in table_extractor table_reconstructor text_extractor; do
  find . -name "*.py" -exec sed -i '' "s/from ocr_service\.module\.$f/from ocr_service.module.extraction.$f/g" {} +
done
# PDF files consolidated — all point to pdf_handler now
for f in pdf_extractor pdf_handler pdf_page_splitter; do
  find . -name "*.py" -exec sed -i '' "s/from ocr_service\.module\.$f/from ocr_service.module.extraction.pdf_handler/g" {} +
done
```

- [ ] **Step 3: Update medical imports**

Files moved into `medical/` from module root:

```bash
for f in medical_context_validator medical_language_model medical_spell_corrector confusion_pair_corrector medical_table_processor unit_normalizer universal_medical_filters; do
  find . -name "*.py" -exec sed -i '' "s/from ocr_service\.module\.$f/from ocr_service.module.medical.$f/g" {} +
done
```

Also update FHIR import paths (both patterns):
```bash
# Direct file import
find . -name "*.py" -exec sed -i '' 's/from ocr_service\.module\.fhir\.fhir_converter_abdm/from ocr_service.module.medical.fhir_converter_abdm/g' {} +
# Package-level import (from fhir/__init__.py re-export)
find . -name "*.py" -exec sed -i '' 's/from ocr_service\.module\.fhir import/from ocr_service.module.medical.fhir_converter_abdm import/g' {} +
```

**Note:** Files already in `medical/` before restructuring (`document_classifier.py`, `entity_extractor.py`, `prescription_parser.py`) keep their existing import paths — no changes needed for those.

- [ ] **Step 4: Update quality imports**

```bash
for f in confidence_selector consensus_builder pattern_validators quality_scorer; do
  find . -name "*.py" -exec sed -i '' "s/from ocr_service\.module\.$f/from ocr_service.module.quality.$f/g" {} +
done
```

- [ ] **Step 5: Update infrastructure imports**

```bash
for f in adaptive_learning_system metrics_dashboard parallel_processor performance_monitor; do
  find . -name "*.py" -exec sed -i '' "s/from ocr_service\.module\.$f/from ocr_service.module.infrastructure.$f/g" {} +
done
```

- [ ] **Step 6: Update entity extractor imports**

```bash
# Old: from ocr_service.module.medical.medical_entity_extractor
# New: from ocr_service.module.medical.entity_extractor
find . -name "*.py" -exec sed -i '' 's/from ocr_service\.module\.medical\.medical_entity_extractor/from ocr_service.module.medical.entity_extractor/g' {} +
# Also update class name if imported: MedicalEntityExtractor stays the same class name
```

- [ ] **Step 7: Verify no stale module-level imports remain**

```bash
# Check for any imports still referencing module/<moved_file> directly
grep -rn "from ocr_service\.module\.\(checkbox_detector\|form_detector\|handwriting_detector\|input_detector\|symbol_detector\|table_detector\|table_extractor\|table_reconstructor\|text_extractor\|pdf_extractor\|pdf_handler\|pdf_page_splitter\|medical_context_validator\|medical_language_model\|medical_spell_corrector\|confusion_pair_corrector\|medical_table_processor\|unit_normalizer\|universal_medical_filters\|confidence_selector\|consensus_builder\|pattern_validators\|quality_scorer\|adaptive_learning_system\|metrics_dashboard\|parallel_processor\|performance_monitor\|image_preprocessor\)" --include="*.py" .
```

Expected: No output (zero matches for old paths).

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "refactor: update all imports for moved module files to new subdirectory paths"
```

---

## Chunk 4: API Refactoring

### Task 15: Refactor `unified_api.py` to Delegate to Services

**Files:**
- Read: `api/unified_api.py` (2,500 lines)
- Read: `api/services/ocr_service.py`
- Read: `api/services/fhir_service.py`
- Read: `api/services/embedding_service.py`
- Read: `api/services/search_service.py`
- Modify: `api/unified_api.py`

- [ ] **Step 1: Read unified_api.py and all service files**

Identify:
1. Which routes in `unified_api.py` duplicate logic from services
2. Which routes are unique to `unified_api.py`
3. Shared setup code (CORS, middleware, health checks)

- [ ] **Step 2: Refactor unified_api.py**

Rewrite `api/unified_api.py` as a thin routing layer:

```python
"""Unified API — thin routing layer that delegates to individual services."""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Import service apps
from api.services.ocr_service import app as ocr_app
from api.services.fhir_service import app as fhir_app
from api.services.embedding_service import app as embedding_app
from api.services.search_service import app as search_app

app = FastAPI(title="Healthcare OCR Unified API", version="2.0.0")

# CORS configuration
_cors_origins = os.getenv("CORS_ALLOWED_ORIGINS", "*").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False if _cors_origins == ["*"] else True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount sub-applications
app.mount("/api/smart-ai/ocr", ocr_app)
app.mount("/api/smart-ai/fhir", fhir_app)
app.mount("/api/smart-ai/embed", embedding_app)
app.mount("/api/smart-ai/search", search_app)

@app.get("/health")
async def health():
    return {"status": "healthy", "service": "unified-api"}
```

**Important:** Read the actual service files first. The services may not have clean `app` objects to mount. Adapt the approach:
- If services use `app = FastAPI(...)`, mount them directly
- If services define route functions, import and add routes to the unified app
- Keep any unique logic from `unified_api.py` that doesn't exist in services (e.g., combined OCR+FHIR pipeline endpoints)

- [ ] **Step 3: Test the unified API starts**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
PYTHONPATH=src python -c "from api.unified_api import app; print('OK')"
```

Expected: `OK`

- [ ] **Step 4: Commit**

```bash
git add -A
git commit -m "refactor: slim unified_api.py to thin routing layer delegating to services"
```

---

## Chunk 5: Documentation & Verification

### Task 16: Update CLAUDE.md

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update all file paths in CLAUDE.md**

Replace all references:
- `src/pyt/` → `src/ocr_service/`
- `src/pyt/core/engines/surya_engine.py` → `src/ocr_service/core/engines/surya_engine.py`
- `src/pyt/core/engines/device_config.py` → `src/ocr_service/core/engines/device_config.py`
- `src/pyt/core/orchestrator/main_orchestrator.py` → `src/ocr_service/core/orchestrator/main_orchestrator.py`
- `src/pyt/module/fhir/fhir_converter_abdm.py` → `src/ocr_service/module/medical/fhir_converter_abdm.py`
- `src/pyt/core/image_preprocessor_advanced.py` → `src/ocr_service/core/image_preprocessor_advanced.py`
- `src/pyt/core/image_quality_analyzer.py` → `src/ocr_service/core/image_quality_analyzer.py`

- [ ] **Step 2: Update import examples**

```python
# Before
PYTHONPATH="/app/src"  # stays the same

# Update import examples in Development Guidelines
# Old: from pyt.core.engines.surya_engine import SuryaEngine
# New: from ocr_service.core.engines.surya_engine import SuryaEngine
```

- [ ] **Step 3: Remove enabler/streamlit reference**

Remove or update the line:
```
python -m streamlit run enabler/streamlit/streamlit_app.py  # Enhanced prescription extractor
```

- [ ] **Step 4: Add scripts/ to documentation**

```markdown
| `scripts/` | Processing scripts (samples, multilingual, FHIR conversion) |
```

- [ ] **Step 5: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md with new file paths after restructuring"
```

---

### Task 17: Update Dockerfile

**Files:**
- Read: `Dockerfile`
- Modify: `Dockerfile` (if needed)

- [ ] **Step 1: Check Dockerfile COPY paths**

Read the Dockerfile. Currently it copies:
```dockerfile
COPY src/ ./src/
COPY api/ ./api/
COPY config/ ./config/
COPY prompt/ ./prompt/
```

Since we renamed `src/pyt/` → `src/ocr_service/`, and the COPY uses `src/`, this should work without changes. The `PYTHONPATH="/app/src"` also stays correct.

- [ ] **Step 2: Verify PYTHONPATH works with new package name**

```bash
# Simulate the Docker import path
PYTHONPATH=/Users/srinivaasant/OCR/ocr-aws-textract/src python -c "from ocr_service.core.engines.surya_engine import SuryaEngine; print('OK')"
```

- [ ] **Step 3: Check ALL Dockerfiles for `pyt` references**

```bash
grep -rn "pyt" Dockerfile deploy/docker/Dockerfile.core deploy/docker/docker-compose.yml 2>/dev/null
```

If any references to `pyt` are found in Dockerfiles or compose files, update them to `ocr_service`.

- [ ] **Step 4: Verify health check**

The health check references `http://localhost:8010/api/smart-ai/ocr/health` — this is a URL, not a file path, so no change needed.

- [ ] **Step 5: Commit if any changes**

```bash
git add Dockerfile deploy/
git commit -m "docs: verify Dockerfile paths after restructuring"
```

---

### Task 18: Regenerate Project Tree & Final Verification

- [ ] **Step 1: Regenerate project tree**

```bash
cd /Users/srinivaasant/OCR/ocr-aws-textract
tree -I '__pycache__|*.pyc|.venv|venv|.git|node_modules|*.egg-info' > docs/project_tree.txt
```

- [ ] **Step 2: Run import smoke test**

```bash
PYTHONPATH=src .venv/bin/python -c "
from ocr_service.core.engines.surya_engine import SuryaEngine
from ocr_service.core.engines.device_config import get_device_config
from ocr_service.core.engines import OCREngineType
from ocr_service.module.detectors.checkbox_detector import CheckboxDetector
from ocr_service.module.extraction.pdf_handler import PDFHandler
from ocr_service.module.medical.fhir_converter_abdm import FHIRConverterABDM
from ocr_service.module.quality.quality_scorer import QualityScorer
from ocr_service.module.infrastructure.metrics_dashboard import AlertManager
print('All imports OK')
"
```

Expected: `All imports OK`

Note: Some imports may fail if the classes have different names than expected. Fix any `ImportError` by checking the actual class names in the files.

- [ ] **Step 3: Run test suite**

```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/test_surya_engine.py -v
```

Expected: All 14 tests pass.

Then run the broader suite:
```bash
PYTHONPATH=src .venv/bin/python -m pytest tests/ -v --tb=short 2>&1 | tail -30
```

Fix any import errors in test files.

- [ ] **Step 4: Verify API starts**

```bash
PYTHONPATH=src timeout 5 .venv/bin/python -m uvicorn api.unified_api:app --host 0.0.0.0 --port 8000 2>&1 | head -5
```

Expected: Server starts without import errors. (Will timeout after 5s — that's fine, we just need to see it boot.)

- [ ] **Step 5: Verify `app.py` starts**

```bash
PYTHONPATH=src timeout 5 .venv/bin/python -m streamlit run app.py --server.headless true 2>&1 | head -5
```

Expected: Streamlit starts without import errors.

- [ ] **Step 6: Commit final state**

```bash
git add -A
git commit -m "chore: regenerate project tree, verify all imports after restructuring"
```

- [ ] **Step 7: Review final structure**

```bash
cat docs/project_tree.txt
```

Verify the structure matches the spec at `docs/superpowers/specs/2026-03-13-project-restructuring-design.md`.
