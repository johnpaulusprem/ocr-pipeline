import pytest
import numpy as np
from unittest.mock import MagicMock, patch


class TestPDFHandler:
    def _make_mock_doc(self, pages_data):
        """Create a mock fitz document that works as a context manager."""
        mock_doc = MagicMock()
        mock_pages = []
        for text in pages_data:
            p = MagicMock()
            p.get_text.return_value = text
            mock_pages.append(p)
        mock_doc.__len__ = MagicMock(return_value=len(mock_pages))
        mock_doc.__iter__ = MagicMock(return_value=iter(mock_pages))
        mock_doc.__getitem__ = MagicMock(side_effect=lambda i: mock_pages[i])
        mock_doc.__enter__ = MagicMock(return_value=mock_doc)
        mock_doc.__exit__ = MagicMock(return_value=False)
        return mock_doc

    def test_detect_type_born_digital(self):
        from ocr_pipeline.prep.pdf_handler import detect_pdf_type

        with patch("ocr_pipeline.prep.pdf_handler.fitz") as mock_fitz, \
             patch("ocr_pipeline.prep.pdf_handler.FITZ_AVAILABLE", True):
            mock_doc = self._make_mock_doc(["Patient Name: John Doe " * 20])
            mock_fitz.open.return_value = mock_doc
            result = detect_pdf_type(b"fake", min_digital_words=10, sample_pages=3)
            assert result["type"] == "born_digital"

    def test_detect_type_scanned(self):
        from ocr_pipeline.prep.pdf_handler import detect_pdf_type

        with patch("ocr_pipeline.prep.pdf_handler.fitz") as mock_fitz, \
             patch("ocr_pipeline.prep.pdf_handler.FITZ_AVAILABLE", True):
            mock_doc = self._make_mock_doc([""])
            mock_fitz.open.return_value = mock_doc
            result = detect_pdf_type(b"fake", min_digital_words=50, sample_pages=3)
            assert result["type"] == "scanned"

    def test_extract_digital_text(self):
        from ocr_pipeline.prep.pdf_handler import extract_digital_text

        with patch("ocr_pipeline.prep.pdf_handler.fitz") as mock_fitz, \
             patch("ocr_pipeline.prep.pdf_handler.FITZ_AVAILABLE", True):
            mock_doc = self._make_mock_doc(["Digital text content " * 20])
            mock_fitz.open.return_value = mock_doc
            pages = extract_digital_text(b"fake", min_words=10)
            assert 0 in pages


class TestImageCleaner:
    def test_analyze_quality(self):
        from ocr_pipeline.prep.image_cleaner import analyze_quality

        img = np.random.randint(50, 200, (500, 500, 3), dtype=np.uint8)
        score, issues = analyze_quality(img)
        assert 0 <= score <= 100

    def test_preprocess_if_needed_good_quality(self):
        from ocr_pipeline.prep.image_cleaner import preprocess_if_needed

        img = np.random.randint(50, 200, (500, 500, 3), dtype=np.uint8)
        result = preprocess_if_needed(img, quality_threshold=0)
        assert result.shape == img.shape

    def test_adaptive_dpi_clean(self):
        from ocr_pipeline.prep.image_cleaner import choose_dpi

        assert choose_dpi(quality_score=80, clean_dpi=200, poor_dpi=300, threshold=70) == 200

    def test_adaptive_dpi_poor(self):
        from ocr_pipeline.prep.image_cleaner import choose_dpi

        assert choose_dpi(quality_score=50, clean_dpi=200, poor_dpi=300, threshold=70) == 300

    def test_adaptive_dpi_handwriting(self):
        from ocr_pipeline.prep.image_cleaner import choose_dpi

        assert (
            choose_dpi(
                quality_score=80,
                has_handwriting=True,
                clean_dpi=200,
                poor_dpi=300,
                threshold=70,
            )
            == 300
        )
