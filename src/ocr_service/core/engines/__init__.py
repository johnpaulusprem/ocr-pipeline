"""
OCR Engines module for healthcare document processing.
Provides multiple OCR engines with medical optimizations and intelligent routing.
"""

from enum import Enum


class OCREngineType(Enum):
    """Supported OCR engine types (single source of truth)."""
    SURYA = "surya"
    TESSERACT = "tesseract"
    EASYOCR = "easyocr"
    PYMUPDF = "pymupdf"
    VLM = "vlm"
    PADDLE = "paddle"
    LOCAL_VLM = "local_vlm"