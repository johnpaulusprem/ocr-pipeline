"""
Shared Medical Utilities for Healthcare OCR System
===================================================

Common medical text processing, corrections, and entity handling.
Consolidates duplicate medical processing code from across OCR engines.

Functions:
- apply_medical_corrections(): Standard OCR error corrections for medical text
- normalize_medical_terms(): Normalize medical terminology
- validate_medical_data(): Validate extracted medical data
- extract_medical_entities(): Extract common medical entities

Usage:
    from ocr_service.shared.medical_utils import apply_medical_corrections

    # Clean up OCR errors in medical text
    clean_text = apply_medical_corrections(raw_ocr_text)
"""

import re
import logging
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass

logger = logging.getLogger(__name__)


# Common medical OCR error patterns
# Consolidates patterns from 4+ OCR engine implementations
COMMON_OCR_ERRORS = {
    # Number/Letter confusions
    '0': 'O',      # Zero to letter O
    'l': 'I',      # Lowercase L to I
    '|': 'I',      # Pipe to I
    '1': 'I',      # One to I (context dependent)

    # Symbol confusions
    '°': 'o',      # Degree symbol to o
    '©': 'c',      # Copyright to c
    '®': 'R',      # Registered to R
    '™': 'TM',     # Trademark

    # Common artifacts
    '¢': 'c',
    '£': 'E',
    '¥': 'Y',
}

MEDICAL_SYMBOL_CORRECTIONS = {
    # Medical symbols that get misrecognized
    'µ': 'micro',   # Micro symbol
    'α': 'alpha',
    'β': 'beta',
    'γ': 'gamma',
    '∆': 'delta',
    '≥': '>=',
    '≤': '<=',
    '±': '+/-',
}

COMMON_MEDICAL_ABBREVIATIONS = {
    # Standardized medical abbreviations
    'mg': 'milligram',
    'ml': 'milliliter',
    'mcg': 'microgram',
    'kg': 'kilogram',
    'lb': 'pound',
    'oz': 'ounce',
}


@dataclass
class MedicalCorrectionResult:
    """Result of medical text correction"""
    original_text: str
    corrected_text: str
    corrections_applied: int
    correction_details: List[Tuple[str, str]]  # (pattern, replacement)


def apply_medical_corrections(
    text: str,
    apply_ocr_fixes: bool = True,
    apply_symbol_fixes: bool = True,
    apply_whitespace_fixes: bool = True,
    language: str = 'en'
) -> str:
    """
    Apply medical-specific OCR error corrections.

    This function consolidates duplicate implementations from:
    - core/engines/easyocr_engine.py::_apply_medical_postprocessing()
    - core/engines/paddleocr_engine.py::_apply_medical_postprocessing()  # PaddleOCR inactive — kept for future use
    - core/engines/surya_engine.py::_apply_medical_postprocessing()
    - core/engines/engine_router.py::_apply_medical_postprocessing()

    Args:
        text: Input text from OCR
        apply_ocr_fixes: Apply common OCR error corrections (default: True)
        apply_symbol_fixes: Fix medical symbol misrecognition (default: True)
        apply_whitespace_fixes: Clean up whitespace issues (default: True)
        language: Text language for language-specific corrections (default: 'en')

    Returns:
        Corrected text

    Examples:
        >>> text = "Patient weight: 70 kg | BP: l20/80"
        >>> corrected = apply_medical_corrections(text)
        >>> # Result: "Patient weight: 70 kg I BP: I20/80"
    """
    if not text or not text.strip():
        return text

    processed = text

    # 1. Apply common OCR error corrections
    if apply_ocr_fixes:
        for wrong, right in COMMON_OCR_ERRORS.items():
            # Use word boundaries to avoid over-correction
            # For example, don't change "10" to "IO"
            if wrong.isalnum():
                # Only replace if it's a standalone character or at word boundary
                processed = re.sub(rf'\b{re.escape(wrong)}\b', right, processed)
            else:
                # For symbols, replace directly
                processed = processed.replace(wrong, right)

    # 2. Fix medical symbol misrecognition
    if apply_symbol_fixes:
        for symbol, replacement in MEDICAL_SYMBOL_CORRECTIONS.items():
            processed = processed.replace(symbol, replacement)

    # 3. Clean up whitespace issues
    if apply_whitespace_fixes:
        # Remove extra spaces
        processed = re.sub(r' +', ' ', processed)

        # Fix spacing around punctuation
        processed = re.sub(r' +([\.,;:!?])', r'\1', processed)
        processed = re.sub(r'([\.,;:!?])([A-Za-z])', r'\1 \2', processed)

        # Fix spacing around parentheses
        processed = re.sub(r'\( +', '(', processed)
        processed = re.sub(r' +\)', ')', processed)

    # 4. Language-specific corrections
    if language == 'en':
        processed = _apply_english_medical_corrections(processed)
    elif language == 'zh':
        processed = _apply_chinese_medical_corrections(processed)

    return processed.strip()


def _apply_english_medical_corrections(text: str) -> str:
    """Apply English-specific medical text corrections"""
    # Fix common medical term OCR errors
    corrections = {
        r'\bpatient\b': 'patient',  # Ensure lowercase
        r'\bdoctor\b': 'doctor',
        r'\bnurse\b': 'nurse',
    }

    processed = text
    for pattern, replacement in corrections.items():
        processed = re.sub(pattern, replacement, processed, flags=re.IGNORECASE)

    return processed


def _apply_chinese_medical_corrections(text: str) -> str:
    """Apply Chinese-specific medical text corrections"""
    # Common Chinese medical term OCR errors
    # This is a placeholder - actual implementation would have comprehensive mappings
    return text


def normalize_medical_units(text: str) -> str:
    """
    Normalize medical units to standard forms.

    Args:
        text: Input text containing medical units

    Returns:
        Text with normalized units

    Examples:
        >>> normalize_medical_units("70mg/day")
        >>> # "70 mg/day"
    """
    # Add space before units if missing
    unit_pattern = r'(\d+)(mg|ml|mcg|kg|lb|oz|g|L|mL|µg)'
    text = re.sub(unit_pattern, r'\1 \2', text)

    # Standardize unit cases
    text = re.sub(r'\bMG\b', 'mg', text)
    text = re.sub(r'\bML\b', 'ml', text)
    text = re.sub(r'\bKG\b', 'kg', text)

    return text


def extract_medical_measurements(text: str) -> List[Dict[str, str]]:
    """
    Extract medical measurements from text.

    Args:
        text: Input text

    Returns:
        List of dictionaries with measurement information

    Examples:
        >>> measurements = extract_medical_measurements("BP: 120/80 mmHg, Weight: 70 kg")
        >>> # [{'type': 'blood_pressure', 'value': '120/80', 'unit': 'mmHg'}, ...]
    """
    measurements = []

    # Blood pressure pattern
    bp_pattern = r'(\d{2,3})/(\d{2,3})\s*(mmHg|mm Hg)?'
    for match in re.finditer(bp_pattern, text):
        measurements.append({
            'type': 'blood_pressure',
            'value': f"{match.group(1)}/{match.group(2)}",
            'unit': match.group(3) or 'mmHg',
            'systolic': match.group(1),
            'diastolic': match.group(2)
        })

    # Weight pattern
    weight_pattern = r'(\d+(?:\.\d+)?)\s*(kg|lb|lbs|pounds)'
    for match in re.finditer(weight_pattern, text, re.IGNORECASE):
        measurements.append({
            'type': 'weight',
            'value': match.group(1),
            'unit': match.group(2).lower()
        })

    # Temperature pattern
    temp_pattern = r'(\d+(?:\.\d+)?)\s*(°?[CF]|degrees?\s*[CF])'
    for match in re.finditer(temp_pattern, text, re.IGNORECASE):
        measurements.append({
            'type': 'temperature',
            'value': match.group(1),
            'unit': 'C' if 'C' in match.group(2).upper() else 'F'
        })

    # General measurement pattern (number + unit)
    general_pattern = r'(\d+(?:\.\d+)?)\s*(mg|ml|mcg|g|L|mL|µg|IU|units?)'
    for match in re.finditer(general_pattern, text):
        measurements.append({
            'type': 'measurement',
            'value': match.group(1),
            'unit': match.group(2)
        })

    return measurements


def validate_medical_text_quality(text: str) -> Tuple[bool, float, str]:
    """
    Validate quality of medical OCR text.

    Args:
        text: OCR extracted text

    Returns:
        Tuple of (is_valid, confidence_score, message)

    Examples:
        >>> is_valid, score, msg = validate_medical_text_quality(ocr_text)
        >>> if not is_valid:
        >>>     print(f"Low quality: {msg}")
    """
    if not text or len(text.strip()) < 10:
        return False, 0.0, "Text too short"

    # Calculate quality metrics
    total_chars = len(text)
    alpha_chars = sum(c.isalpha() for c in text)
    digit_chars = sum(c.isdigit() for c in text)
    space_chars = sum(c.isspace() for c in text)
    special_chars = total_chars - alpha_chars - digit_chars - space_chars

    # Check for reasonable character distribution
    alpha_ratio = alpha_chars / total_chars
    special_ratio = special_chars / total_chars

    # Too many special characters suggests poor OCR
    if special_ratio > 0.3:
        return False, 0.5, f"Too many special characters ({special_ratio:.1%})"

    # Too few alphabetic characters
    if alpha_ratio < 0.4:
        return False, 0.6, f"Too few alphabetic characters ({alpha_ratio:.1%})"

    # Check for excessive repetition (OCR artifacts)
    if re.search(r'(.)\1{10,}', text):
        return False, 0.4, "Excessive character repetition detected"

    # Calculate confidence score
    confidence = min(1.0, alpha_ratio + (1 - special_ratio) * 0.5)

    return True, confidence, f"Quality acceptable (confidence: {confidence:.2f})"


# Export public API
__all__ = [
    'apply_medical_corrections',
    'normalize_medical_units',
    'extract_medical_measurements',
    'validate_medical_text_quality',
    'MedicalCorrectionResult',
    'COMMON_OCR_ERRORS',
    'MEDICAL_SYMBOL_CORRECTIONS',
]
