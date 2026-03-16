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
