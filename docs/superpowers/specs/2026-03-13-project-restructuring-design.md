# Project Restructuring Design

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan.

**Goal:** Restructure the Healthcare OCR project from a messy, flat layout with duplicated code into a clean, well-organized codebase with clear module boundaries.

**Approach:** Big Bang — all changes in one coordinated pass.

---

## 1. Problem Statement

The current project has 15 structural issues:

- **40+ loose files** in `src/pyt/module/` with no subdirectory organization
- **7 processing scripts** cluttering the root directory
- **Duplicate code**: 2 AlertManagers, 3 PDF handlers, 2 image preprocessors, 2 entity extractors
- **`enabler/` directory** contains 6 dead files (broken imports to non-existent `healthcare_ocr_nlp` module), 5 duplicate analysis tools
- **`unified_api.py`** (2,500 lines) reimplements logic from `api/services/` instead of delegating
- **Package named `pyt`** — cryptic, meaningless name
- **Tests mixed into business code** (`test_orchestrator.py`, `test_framework.py` inside `module/`)
- **Config scattered** across `config/`, `src/pyt/config/`, and inline in API files

## 2. Decisions

| Decision | Choice |
|---|---|
| `enabler/` directory | Clean up: remove 6 dead + 5 duplicate files, keep 14 useful files |
| Package name | Rename `src/pyt/` → `src/ocr_service/` |
| `module/` organization | Group into `detectors/`, `extraction/`, `medical/`, `quality/`, `infrastructure/` |
| API architecture | Keep both `unified_api.py` and `services/`; refactor unified to delegate |
| Root scripts | Move 6 scripts to `scripts/`, keep `app.py` at root |
| Duplicates | Consolidate each into single definitive implementation |
| Tests | Move all to top-level `tests/` directory |
| Config | Consolidate all into root `config/` |
| Execution approach | Big Bang — one coordinated pass |

## 3. Target Structure

```
ocr-aws-textract/
├── api/
│   ├── services/
│   │   ├── __init__.py
│   │   ├── embedding_service.py
│   │   ├── fhir_service.py
│   │   ├── ocr_service.py
│   │   └── search_service.py
│   ├── __init__.py
│   ├── requirements.txt
│   ├── run_services.py
│   └── unified_api.py              # Refactored: thin routing layer delegating to services/
│
├── config/
│   ├── environments/
│   │   └── production.py           # Moved from src/pyt/config/
│   ├── llm_config.py
│   └── README.md
│
├── deploy/
│   └── docker/
│       ├── docker-compose.yml
│       └── Dockerfile.core
│
├── docs/
│   ├── superpowers/
│   │   ├── plans/
│   │   └── specs/
│   └── ...
│
├── enabler/                        # Cleaned up: 14 useful files only
│   ├── scripts/
│   │   ├── __init__.py
│   │   ├── batch_process_prescriptions.py
│   │   ├── build.py
│   │   ├── clean.py
│   │   ├── demo_ocr_workflow.py
│   │   ├── download_spacy_model.py
│   │   ├── launch_streamlit.py
│   │   ├── process_real_document.py
│   │   └── security_validation.py
│   ├── tools/
│   │   ├── analyze_orphaned_classes.py
│   │   ├── dependency_analyzer.py
│   │   ├── dependency_cluster_analyzer.py
│   │   ├── fix_easyocr.py
│   │   └── project_orphan_finder.py
│   ├── monitoring/
│   │   └── production_monitor_example.py
│   └── workflow_engine/
│       └── HEALTHCARE_WORKFLOW_ENGINE_TODO.md
│
├── prompt/
│   ├── ministral-handwriting-prompt.txt
│   └── ministral-json-extraction-prompt.txt
│
├── scripts/                        # NEW: moved from root
│   ├── process_samples.py
│   ├── process_samples_simple.py
│   ├── process_all_with_quality.py
│   ├── process_multilingual.py
│   ├── process_and_convert_to_fhir.py
│   └── intelligent_ocr_pipeline.py
│
├── src/
│   └── ocr_service/                # RENAMED from pyt
│       ├── core/
│       │   ├── api/
│       │   │   ├── __init__.py
│       │   │   └── rest_api.py
│       │   ├── document_layout/
│       │   │   ├── layout_detection/
│       │   │   │   ├── __init__.py
│       │   │   │   ├── base_detector.py
│       │   │   │   ├── docstrum_detector.py
│       │   │   │   ├── hybrid_selector.py
│       │   │   │   └── xycut_detector.py
│       │   │   ├── __init__.py
│       │   │   ├── models.py
│       │   │   └── pdf_processor.py
│       │   ├── engines/
│       │   │   ├── __init__.py
│       │   │   ├── device_config.py
│       │   │   ├── easyocr_engine.py
│       │   │   ├── engine_manager.py
│       │   │   ├── engine_router.py
│       │   │   ├── medical_lexicon.py
│       │   │   ├── paddleocr_engine.py
│       │   │   ├── psm_router.py
│       │   │   ├── region_based_ocr.py
│       │   │   ├── surya_engine.py
│       │   │   └── tesseract_engine.py
│       │   ├── orchestrator/
│       │   │   ├── __init__.py
│       │   │   ├── document_profiler.py
│       │   │   ├── engine_selector.py
│       │   │   ├── main_orchestrator.py
│       │   │   └── prescription_orchestrator.py
│       │   ├── preprocessing/
│       │   │   ├── __init__.py
│       │   │   ├── advanced_binarization.py
│       │   │   ├── clahe_enhancement.py
│       │   │   ├── deskewing.py
│       │   │   ├── dewarping.py
│       │   │   ├── enhancement.py
│       │   │   ├── illumination_correction.py
│       │   │   ├── morphological_processor.py
│       │   │   ├── noise_reduction.py
│       │   │   └── unified_orchestrator.py
│       │   ├── __init__.py
│       │   ├── confidence_utils.py
│       │   ├── config.py
│       │   ├── exceptions.py
│       │   ├── image_preprocessor_advanced.py
│       │   ├── image_quality_analyzer.py
│       │   ├── io_utils.py
│       │   ├── models.py
│       │   ├── modular_document_profile.py
│       │   ├── optimized_base.py
│       │   ├── resource_manager.py
│       │   ├── security.py
│       │   ├── smart_temp_directory.py
│       │   └── types.py
│       │
│       ├── module/
│       │   ├── detectors/                  # NEW: grouped from flat files
│       │   │   ├── __init__.py
│       │   │   ├── checkbox_detector.py
│       │   │   ├── form_detector.py
│       │   │   ├── handwriting_detector.py
│       │   │   ├── input_detector.py
│       │   │   ├── symbol_detector.py
│       │   │   └── table_detector.py
│       │   ├── document_profiler/              # EXISTS: kept as-is
│       │   │   ├── analyzers/
│       │   │   │   ├── base_analyzer.py
│       │   │   │   ├── content_analyzer.py
│       │   │   │   ├── geometry_analyzer.py
│       │   │   │   ├── language_analyzer.py
│       │   │   │   ├── medical_analyzer.py
│       │   │   │   ├── processing_analyzer.py
│       │   │   │   └── quality_analyzer.py
│       │   │   └── master_profiler.py
│       │   ├── extraction/                 # NEW: grouped + consolidated
│       │   │   ├── __init__.py
│       │   │   ├── pdf_handler.py          # Consolidated from 3 PDF files
│       │   │   ├── table_extractor.py
│       │   │   ├── table_reconstructor.py  # Moved from module/ root
│       │   │   └── text_extractor.py
│       │   ├── ingestion/                  # EXISTS: kept as-is
│       │   │   ├── document_loader.py
│       │   │   └── dpi_normalizer.py
│       │   ├── layout/                     # EXISTS: kept as-is
│       │   │   ├── page_segmentation_orchestrator.py
│       │   │   └── region_detector.py
│       │   ├── medical/                    # EXISTS: absorbs loose medical files
│       │   │   ├── __init__.py
│       │   │   ├── fhir_converter_abdm.py  # Moved from module/fhir/
│       │   │   ├── document_classifier.py
│       │   │   ├── entity_extractor.py     # Consolidated from 2 extractors
│       │   │   ├── medical_context_validator.py
│       │   │   ├── medical_language_model.py
│       │   │   ├── medical_spell_corrector.py
│       │   │   ├── confusion_pair_corrector.py  # Moved from module/ root
│       │   │   ├── medical_table_processor.py
│       │   │   ├── prescription_parser.py
│       │   │   ├── unit_normalizer.py
│       │   │   └── universal_medical_filters.py
│       │   ├── quality/                    # NEW: grouped from flat files
│       │   │   ├── __init__.py
│       │   │   ├── confidence_selector.py
│       │   │   ├── consensus_builder.py
│       │   │   ├── pattern_validators.py
│       │   │   └── quality_scorer.py
│       │   ├── infrastructure/             # NEW: grouped from flat files
│       │   │   ├── __init__.py
│       │   │   ├── adaptive_learning_system.py
│       │   │   ├── metrics_dashboard.py    # AlertManager stays here
│       │   │   ├── parallel_processor.py
│       │   │   └── performance_monitor.py  # AlertManager → PerformanceAlertManager
│       │   ├── pipeline/
│       │   │   ├── __init__.py
│       │   │   ├── concurrent_processor.py
│       │   │   ├── parallel_document_processor.py
│       │   │   └── pipeline_orchestrator.py
│       │   ├── processors/
│       │   │   ├── __init__.py
│       │   │   ├── discharge_processor.py
│       │   │   ├── lab_report_processor.py
│       │   │   ├── prescription_processor.py
│       │   │   └── radiology_processor.py
│       │   ├── vision/
│       │   │   ├── __init__.py
│       │   │   └── ministral_vision.py
│       │   ├── __init__.py
│       │   │   # Remaining cross-cutting utilities that don't fit one subdirectory:
│       │   ├── background_cleaner.py
│       │   ├── engine_adapter.py
│       │   ├── fallback_manager.py
│       │   ├── geometry_processor.py
│       │   ├── layoutparser_integration.py
│       │   ├── model_loader.py
│       │   ├── noise_filters.py
│       │   ├── orchestrator_config.py
│       │   └── profile_models.py
│       │
│       ├── shared/
│       │   ├── __init__.py
│       │   ├── database_utils.py
│       │   ├── image_utils.py
│       │   ├── medical_utils.py
│       │   └── text_utils.py
│       │
│       ├── utils/
│       │   ├── debug_ocr_text.py
│       │   ├── extract_pdf_content.py
│       │   ├── extract_pdf_text.py
│       │   └── prescription_extractor.py
│       │
│       ├── __init__.py
│       └── healthcare_ocr.py
│
├── tests/                          # NEW: top-level, moved from src/pyt/test/
│   ├── accuracy/
│   │   └── test_ocr_accuracy.py
│   ├── api/
│   │   ├── test_healthcare_api_integration.py
│   │   └── test_healthcare_api.py
│   ├── compliance/
│   │   └── test_hipaa_compliance.py
│   ├── fixtures/
│   │   └── test_fixtures.py
│   ├── performance/
│   │   └── test_benchmarks.py
│   ├── security/
│   │   └── test_security_measures.py
│   ├── unit/
│   │   ├── test_database_utils.py
│   │   ├── test_image_utils.py
│   │   ├── test_medical_utils.py
│   │   └── test_text_utils.py
│   ├── utils/
│   │   └── test_utilities.py
│   ├── __init__.py
│   ├── conftest.py
│   ├── quick_test_enhanced.py
│   ├── test_basic_functionality.py
│   ├── test_device_config.py
│   ├── test_dynamic_orchestrator_integration.py
│   ├── test_dynamic_orchestrator.py
│   ├── test_imports.py
│   ├── test_integrated_modules.py
│   ├── test_layout_detection_compilation.py  # Moved from src/
│   ├── test_modular_profiler.py
│   ├── test_ocr_process.py
│   ├── test_prescription_integration.py
│   ├── test_simple_profiler.py
│   ├── test_streamlit_app.py
│   ├── test_surya_engine.py
│   ├── test_orchestrator.py          # Moved from src/pyt/module/
│   └── test_framework.py             # Moved from src/pyt/module/
│
├── app.py                          # Stays: Streamlit entry point
├── CLAUDE.md                       # Updated with new paths
├── Dockerfile                      # Updated PYTHONPATH unchanged
├── Medical-RAG-API.postman_collection.json
└── requirements.ocr.txt
```

## 4. Consolidation Details

### 4.1 PDF Handlers → Single `extraction/pdf_handler.py`

Merge functionality from three files:
- `pdf_extractor.py` (602 lines) — `PDFPageExtractor` class
- `pdf_handler.py` (398 lines) — `PDFHandler` class
- `pdf_page_splitter.py` (278 lines) — `PDFPageSplitter` class

Consolidated into single `pdf_handler.py` with:
- `PDFHandler` class — main entry point
- Page extraction, text extraction, and page splitting as methods
- Single import path: `from ocr_service.module.extraction.pdf_handler import PDFHandler`

### 4.2 Entity Extractors → Single `medical/entity_extractor.py`

Merge:
- `entity_extractor.py` (491 lines) — generic `EntityExtractor`
- `medical_entity_extractor.py` (1,013 lines) — specialized `MedicalEntityExtractor`

Consolidated: `MedicalEntityExtractor` inherits from base `EntityExtractor`, both in one file.

### 4.3 Image Preprocessor Duplicate

- **Keep**: `core/image_preprocessor_advanced.py` (290 lines) — used by API and Streamlit
- **Delete**: `module/image_preprocessor.py` (397 lines) — unused duplicate

### 4.4 AlertManager Conflict

- `metrics_dashboard.py` → keeps `AlertManager` (metrics-focused)
- `performance_monitor.py` → rename to `PerformanceAlertManager` (performance-focused)
- No merge needed — different responsibilities, just naming conflict

### 4.5 `module/fhir/` → Absorbed into `module/medical/`

- Move `fhir_converter_abdm.py` into `medical/`
- Delete empty `fhir/` subdirectory
- FHIR conversion is a medical concern, belongs with medical modules

## 5. `unified_api.py` Refactoring

**Current state**: 2,500 lines reimplementing OCR, FHIR, embedding, search logic inline.

**Target state**: ~300-500 line thin routing layer that:
- Imports service modules from `api/services/`
- Mounts each service as a sub-application or delegates route handlers
- Handles shared concerns (CORS, auth, health check)
- No business logic — pure routing and composition

## 6. Import Migration

All imports change from `pyt.*` to `ocr_service.*`:

```python
# Before
from pyt.core.engines.surya_engine import SuryaEngine
from pyt.module.checkbox_detector import CheckboxDetector
from pyt.module.fhir.fhir_converter_abdm import FHIRConverter

# After
from ocr_service.core.engines.surya_engine import SuryaEngine
from ocr_service.module.detectors.checkbox_detector import CheckboxDetector
from ocr_service.module.medical.fhir_converter_abdm import FHIRConverter
```

Files that need import updates:
- All files in `src/ocr_service/` (internal imports)
- All files in `api/` (service imports)
- `app.py` (Streamlit imports)
- All files in `tests/` (test imports)
- `Dockerfile` (`PYTHONPATH` stays `/app/src` — no change needed)
- `CLAUDE.md` (documentation paths)

## 7. `enabler/` Cleanup

### Files to Delete (11 files)

**Dead (broken imports):**
- `enabler/apis/healthcare_api.py`
- `enabler/streamlit/streamlit_app.py`
- `enabler/scripts/main.py`
- `enabler/scripts/api_server.py`
- `enabler/scripts/start_healthcare_api.py`
- `enabler/scripts/process_folder.py`

**Duplicate:**
- `enabler/tools/simple_orphan_finder.py`
- `enabler/tools/quick_orphan_finder.py`
- `enabler/tools/simple_dependency_analyzer.py`
- `enabler/tools/simple_httpclient.py`
- `enabler/tools/simple_py3.py`

### Empty directories to remove after cleanup
- `enabler/apis/`
- `enabler/streamlit/`

## 8. Files to Delete from `src/`

After consolidation and moves, these files are deleted from `src/`:

**Duplicates replaced by consolidated versions:**
- `src/pyt/module/pdf_extractor.py` — merged into `extraction/pdf_handler.py`
- `src/pyt/module/pdf_page_splitter.py` — merged into `extraction/pdf_handler.py`
- `src/pyt/module/image_preprocessor.py` — unused, `core/image_preprocessor_advanced.py` kept
- `src/pyt/module/medical/medical_entity_extractor.py` — merged into `medical/entity_extractor.py`

**Tests moved to top-level `tests/`:**
- `src/pyt/module/test_orchestrator.py`
- `src/pyt/module/test_framework.py`
- `src/test_layout_detection_compilation.py`

**Build artifacts:**
- `src/healthcare_ocr_system.egg-info/` — entire directory deleted (build artifact, will regenerate)

**Empty directories after moves:**
- `src/pyt/module/fhir/` — absorbed into `medical/`
- `src/pyt/config/` — moved to root `config/`

## 9. Config Consolidation (continued)

Move `src/pyt/config/environments/production.py` → `config/environments/production.py`

Delete `src/ocr_service/config/` directory after move.

All configuration accessed via root `config/` directory.

## 10. Files Updated After Restructuring

- `CLAUDE.md` — all file paths, import examples, command examples; remove `enabler/streamlit/streamlit_app.py` reference
- `Dockerfile` — `COPY` paths if needed (`PYTHONPATH` unchanged)
- `deploy/docker/docker-compose.yml` — verify paths
- `requirements.ocr.txt` — no changes expected
- `docs/project_tree.txt` — regenerate

## 11. Docs Cleanup

- Delete `docs/~$althcare_OCR_Framework_Capabilities.docx` (Word temp file)
- Keep all other docs files unchanged

## 12. Verification

After restructuring:
1. Run `python -c "from ocr_service.core.engines.surya_engine import SuryaEngine"` — import check
2. Run full test suite from `tests/`
3. Start unified API and verify health endpoint
4. Start individual microservices and verify health endpoints
5. Verify Streamlit `app.py` starts without import errors

## 13. Rollback Plan

All restructuring work should be done on a feature branch. If verification fails:
1. The original code is preserved on `main`
2. `git checkout main` reverts everything
3. No destructive operations — all changes are file moves, renames, and edits
