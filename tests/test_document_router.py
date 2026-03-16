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
