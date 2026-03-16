"""
Shared Utilities Module for Healthcare OCR System
==================================================

This module contains common utilities used across the entire codebase.
All utility functions should be imported from here to maintain DRY principle.

Organization:
- image_utils: Image loading, conversion, preprocessing
- database_utils: Database operations and connections
- medical_utils: Medical text processing and corrections
- text_utils: Text cleaning, normalization, formatting
- quality_utils: Quality and confidence calculations
- validation_utils: Input validation and type checking
- file_utils: File I/O operations

Usage:
    from ocr_service.shared.image_utils import load_image
    from ocr_service.shared.medical_utils import apply_medical_corrections
    from ocr_service.shared.text_utils import normalize_text
"""

__version__ = "1.0.0"
__all__ = [
    # Image utilities
    'image_utils',
    # Database utilities
    'database_utils',
    # Medical utilities
    'medical_utils',
    # Text utilities
    'text_utils',
    # Quality utilities
    'quality_utils',
    # Validation utilities
    'validation_utils',
    # File utilities
    'file_utils',
]
