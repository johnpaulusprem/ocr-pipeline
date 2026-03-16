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
