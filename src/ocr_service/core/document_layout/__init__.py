"""
Document Layout Analysis Module

Provides PDF processing and layout detection capabilities:
- PDF type detection (digital vs scanned)
- Page counting and splitting
- Layout region detection (XY-Cut, Docstrum)
- Hybrid intelligent routing

CPU-optimized, no GPU required.
"""

from .pdf_processor import PDFProcessor, create_pdf_processor
from .models import (
    PDFInfo,
    PDFType,
    PageImage,
    LayoutRegion,
    RegionType,
    LayoutDetectionResult
)

__all__ = [
    'PDFProcessor',
    'create_pdf_processor',
    'PDFInfo',
    'PDFType',
    'PageImage',
    'LayoutRegion',
    'RegionType',
    'LayoutDetectionResult'
]
