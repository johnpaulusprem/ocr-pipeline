"""
Layout Detection Module

Provides CPU-only layout detection algorithms:
- XY-Cut: Fast rule-based segmentation (80ms/page)
- Docstrum: Bottom-up clustering for complex layouts (300ms/page)
- Hybrid: Intelligent method selection

No GPU required.
"""

from .base_detector import BaseLayoutDetector
from .xycut_detector import XYCutDetector
from .docstrum_detector import DocstrumDetector
from .hybrid_selector import HybridLayoutDetector, create_layout_detector

__all__ = [
    'BaseLayoutDetector',
    'XYCutDetector',
    'DocstrumDetector',
    'HybridLayoutDetector',
    'create_layout_detector'
]
