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
        bbox=(10, 20, 200, 40), text="Patient Name", source="surya",
        confidence=0.95, region_type="printed", low_confidence_warning=False,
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
        full_text="test", total_confidence=0.92,
        engine_stats={"surya": {"pages": 1, "avg_time": 0.5}},
    )
    assert len(doc.pages) == 1
    assert doc.total_confidence == 0.92
