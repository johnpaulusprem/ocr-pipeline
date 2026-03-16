"""Data flow types for the OCR routing pipeline."""
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


@dataclass
class PageClassification:
    """Result of PyMuPDF per-page classification."""
    page_number: int
    is_digital: bool
    text: Optional[str] = None
    image: Optional[np.ndarray] = None


@dataclass
class RegionResult:
    """OCR result for a single region on a page."""
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2
    text: str
    source: str  # "surya", "vlm", "pymupdf", "paddle"
    confidence: float
    region_type: str  # "printed", "handwriting", "table", etc.
    low_confidence_warning: bool = False


@dataclass
class PageResult:
    """Combined OCR result for a single page."""
    page_number: int
    regions: list[RegionResult]
    full_text: str
    handwriting_percentage: float
    processing_sources: list[str]


@dataclass
class DocumentResult:
    """Final OCR result for an entire document."""
    pages: list[PageResult]
    full_text: str
    total_confidence: float
    engine_stats: dict[str, Any] = field(default_factory=dict)
