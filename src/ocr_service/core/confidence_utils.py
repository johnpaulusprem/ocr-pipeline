"""
Shared confidence utilities for Healthcare OCR/NLP System
Provides common confidence level classification and validation utilities
"""

from enum import Enum
from typing import Union

class ConfidenceLevel(Enum):
    """Confidence levels for validations and corrections."""
    HIGH = "high"           # > 0.9
    MEDIUM = "medium"       # 0.7 - 0.9
    LOW = "low"            # 0.5 - 0.7
    UNCERTAIN = "uncertain" # < 0.5

def classify_confidence(confidence: float) -> ConfidenceLevel:
    """
    Classify confidence level based on numeric confidence score.
    
    Args:
        confidence: Numeric confidence score between 0.0 and 1.0
        
    Returns:
        ConfidenceLevel: Classified confidence level
        
    Examples:
        >>> classify_confidence(0.95)
        ConfidenceLevel.HIGH
        >>> classify_confidence(0.8)
        ConfidenceLevel.MEDIUM
        >>> classify_confidence(0.6)
        ConfidenceLevel.LOW
        >>> classify_confidence(0.3)
        ConfidenceLevel.UNCERTAIN
    """
    if confidence >= 0.9:
        return ConfidenceLevel.HIGH
    elif confidence >= 0.7:
        return ConfidenceLevel.MEDIUM
    elif confidence >= 0.5:
        return ConfidenceLevel.LOW
    else:
        return ConfidenceLevel.UNCERTAIN

def is_confident(confidence: Union[float, ConfidenceLevel], min_level: ConfidenceLevel = ConfidenceLevel.MEDIUM) -> bool:
    """
    Check if confidence meets minimum threshold.
    
    Args:
        confidence: Either numeric confidence or ConfidenceLevel
        min_level: Minimum acceptable confidence level
        
    Returns:
        bool: True if confidence meets or exceeds minimum level
    """
    if isinstance(confidence, float):
        confidence = classify_confidence(confidence)
    
    level_order = [ConfidenceLevel.UNCERTAIN, ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM, ConfidenceLevel.HIGH]
    return level_order.index(confidence) >= level_order.index(min_level)

def confidence_to_score(level: ConfidenceLevel) -> float:
    """
    Convert ConfidenceLevel back to numeric score (midpoint of range).
    
    Args:
        level: ConfidenceLevel to convert
        
    Returns:
        float: Representative numeric score for the level
    """
    mapping = {
        ConfidenceLevel.HIGH: 0.95,
        ConfidenceLevel.MEDIUM: 0.8,
        ConfidenceLevel.LOW: 0.6,
        ConfidenceLevel.UNCERTAIN: 0.25
    }
    return mapping[level]