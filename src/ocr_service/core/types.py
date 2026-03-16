"""
Core type definitions for Healthcare OCR/NLP System
Provides shared type definitions used across modules
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, List
from datetime import datetime
from enum import Enum

# Define ProcessingResult directly (instead of importing from non-existent module)
@dataclass
class ProcessingResult:
    """Result of a processing operation"""
    success: bool = False
    data: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    processing_time: Optional[float] = None
    timestamp: datetime = field(default_factory=datetime.now)

    # Handwriting-specific fields
    total_handwritten_area: float = 0.0
    handwriting_regions: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0

__all__ = ['ProcessingResult']