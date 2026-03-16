"""
Medical Unit Normalization System for Healthcare OCR.
Provides comprehensive normalization of medical units, measurements, and dosages with OCR error correction.
"""

import logging
from typing import Dict, List, Optional, Tuple, Set, Any, Union
from enum import Enum
from dataclasses import dataclass, field
import re
import json
import numpy as np
import threading
from collections import defaultdict, Counter
import math
import time

# Import shared confidence utilities
from ...core.confidence_utils import ConfidenceLevel, classify_confidence

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class UnitCategory(Enum):
    """Categories of medical units."""
    MASS = "mass"               # mg, g, kg, mcg, μg
    VOLUME = "volume"           # ml, L, cc, fl oz, tsp, tbsp
    CONCENTRATION = "concentration"  # mg/dL, mmol/L, g/L, %
    PRESSURE = "pressure"       # mmHg, kPa, torr
    TEMPERATURE = "temperature" # °F, °C, K
    TIME = "time"              # min, hr, day, week
    FREQUENCY = "frequency"     # /day, /hr, q8h, BID, TID
    RATIO = "ratio"            # units/kg, mg/kg/day
    PERCENTAGE = "percentage"   # %, percent
    ACTIVITY = "activity"       # IU, units, mEq, osmol
    LENGTH = "length"          # cm, in, ft, mm
    AREA = "area"              # cm², m², sq ft
    ENERGY = "energy"          # cal, kcal, J, kJ

class NormalizationMethod(Enum):
    """Methods used for unit normalization."""
    DIRECT_MAPPING = "direct_mapping"
    CONVERSION_FACTOR = "conversion_factor"
    OCR_CORRECTION = "ocr_correction"
    ABBREVIATION_EXPANSION = "abbreviation_expansion"
    CONTEXTUAL_INFERENCE = "contextual_inference"
    FUZZY_MATCHING = "fuzzy_matching"

@dataclass
class UnitDefinition:
    """Definition of a medical unit."""
    unit_symbol: str
    full_name: str
    category: UnitCategory
    standard_unit: str = ""  # Standard unit in category
    conversion_factor: float = 1.0  # Factor to convert to standard unit
    aliases: List[str] = field(default_factory=list)
    common_errors: List[str] = field(default_factory=list)  # Common OCR errors
    contexts: List[str] = field(default_factory=list)  # Medical contexts where used
    is_standard: bool = False

@dataclass
class UnitNormalization:
    """Result of unit normalization."""
    original_text: str
    normalized_text: str
    original_unit: str
    normalized_unit: str
    conversion_factor: float
    category: UnitCategory
    confidence: float
    method: NormalizationMethod
    confidence_level: ConfidenceLevel
    span: Tuple[int, int]
    value: Optional[float] = None
    normalized_value: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class NormalizationStats:
    """Statistics for unit normalization."""
    total_normalizations: int = 0
    successful_normalizations: int = 0
    ocr_corrections: int = 0
    unit_conversions: int = 0
    processing_time: float = 0.0
    method_usage: Dict[NormalizationMethod, int] = field(default_factory=lambda: defaultdict(int))
    category_usage: Dict[UnitCategory, int] = field(default_factory=lambda: defaultdict(int))

class UnitNormalizer:
    """
    Advanced medical unit normalization system.
    
    Features:
    - Comprehensive medical unit definitions and conversions
    - OCR error correction (μ vs u vs mc, etc.)
    - Context-aware unit recognition
    - Standardized unit normalization
    - Dosage and concentration normalization
    - Multi-language unit support
    - Common medical abbreviation expansion
    """
    
    def __init__(self):
        """Initialize unit normalizer."""
        # Unit definitions database
        self.unit_definitions: Dict[str, UnitDefinition] = {}
        self.category_standards: Dict[UnitCategory, str] = {}
        
        # OCR error mappings
        self.ocr_corrections = {
            # Micro symbol variations
            'μ': 'μ', 'u': 'μ', 'μ': 'μ', 'mc': 'μ',  # micrograms
            'µ': 'μ', 'ug': 'μg', 'mcg': 'μg',
            
            # Common character substitutions
            '0': 'O', 'O': '0', '1': 'I', 'I': '1', 'l': '1', '|': '1',
            '5': 'S', 'S': '5', '8': 'B', 'B': '8', '6': 'G', 'G': '6',
            '2': 'Z', 'Z': '2', 'rn': 'm', 'cl': 'd',
            
            # Unit-specific corrections
            'rnl': 'ml', 'mI': 'ml', 'rnL': 'mL', 'MG': 'mg',
            'KG': 'kg', 'LB': 'lb', 'LBS': 'lbs'
        }
        
        # Medical unit patterns
        self.unit_patterns = [
            # Mass units with values
            re.compile(r'(\d+(?:\.\d+)?)\s*(mg|g|kg|μg|mcg|ug|gr|oz|lb|lbs)\b', re.IGNORECASE),
            # Volume units
            re.compile(r'(\d+(?:\.\d+)?)\s*(ml|mL|L|cc|fl\s*oz|tsp|tbsp|gal|qt|pt)\b', re.IGNORECASE),
            # Concentration units
            re.compile(r'(\d+(?:\.\d+)?)\s*(mg/dL|mg/dl|mmol/L|g/L|g/dl|μg/dL|mcg/dL|mEq/L|%)\b', re.IGNORECASE),
            # Pressure units
            re.compile(r'(\d+(?:\.\d+)?)\s*(mmHg|mm\s*Hg|kPa|torr|psi)\b', re.IGNORECASE),
            # Temperature
            re.compile(r'(\d+(?:\.\d+)?)\s*°?\s*([FC])\b', re.IGNORECASE),
            # Time units
            re.compile(r'(\d+(?:\.\d+)?)\s*(min|mins|hr|hrs|h|hours?|days?|weeks?|months?)\b', re.IGNORECASE),
            # Frequency
            re.compile(r'\b(BID|TID|QID|QD|PRN|q\d+h|q\d+hr|daily|twice\s+daily|three\s+times\s+daily)\b', re.IGNORECASE),
            # Activity units
            re.compile(r'(\d+(?:\.\d+)?)\s*(IU|units?|U|mEq|osmol|mOsm)\b', re.IGNORECASE),
        ]
        
        # Initialize standard unit definitions
        self._initialize_unit_definitions()
        
        # Statistics
        self.stats = NormalizationStats()
        
        # Thread safety
        self.lock = threading.Lock()
        
        logger.info(f"UnitNormalizer initialized with {len(self.unit_definitions)} unit definitions")

    def _initialize_unit_definitions(self):
        """Initialize comprehensive medical unit definitions."""
        
        # Mass units
        mass_units = [
            UnitDefinition("mg", "milligram", UnitCategory.MASS, "mg", 1.0, 
                         ["milligrams", "MG"], ["rng", "rnG", "mG"], ["dosage", "medication"], True),
            UnitDefinition("g", "gram", UnitCategory.MASS, "mg", 1000.0, 
                         ["grams", "gm", "G"], ["g", "grn"], ["dosage", "weight"]),
            UnitDefinition("kg", "kilogram", UnitCategory.MASS, "mg", 1000000.0, 
                         ["kilograms", "KG", "kgs"], ["Kg", "kg"], ["body weight"]),
            UnitDefinition("μg", "microgram", UnitCategory.MASS, "mg", 0.001, 
                         ["micrograms", "mcg", "ug"], ["μg", "ug", "mc", "u"], ["trace amounts"]),
            UnitDefinition("gr", "grain", UnitCategory.MASS, "mg", 64.79891, 
                         ["grains"], ["gr"], ["traditional dosing"]),
            UnitDefinition("oz", "ounce", UnitCategory.MASS, "mg", 28349.5, 
                         ["ounces"], ["oz"], ["weight measurement"]),
            UnitDefinition("lb", "pound", UnitCategory.MASS, "mg", 453592.0, 
                         ["lbs", "pounds", "pound"], ["lb", "lbs"], ["body weight"]),
        ]
        
        # Volume units  
        volume_units = [
            UnitDefinition("ml", "milliliter", UnitCategory.VOLUME, "ml", 1.0, 
                         ["mL", "milliliters", "cc"], ["rnl", "mI", "rnL"], ["liquid medication"], True),
            UnitDefinition("L", "liter", UnitCategory.VOLUME, "ml", 1000.0, 
                         ["l", "liters", "litre", "litres"], ["L"], ["large volumes"]),
            UnitDefinition("tsp", "teaspoon", UnitCategory.VOLUME, "ml", 4.92892, 
                         ["teaspoons"], ["tsp"], ["home dosing"]),
            UnitDefinition("tbsp", "tablespoon", UnitCategory.VOLUME, "ml", 14.7868, 
                         ["tablespoons"], ["tbsp"], ["home dosing"]),
            UnitDefinition("fl oz", "fluid ounce", UnitCategory.VOLUME, "ml", 29.5735, 
                         ["fl. oz", "fluid ounces"], ["fl oz"], ["liquid measurement"]),
            UnitDefinition("gal", "gallon", UnitCategory.VOLUME, "ml", 3785.41, 
                         ["gallons"], ["gal"], ["large volumes"]),
        ]
        
        # Concentration units
        concentration_units = [
            UnitDefinition("mg/dL", "milligrams per deciliter", UnitCategory.CONCENTRATION, "mg/dL", 1.0, 
                         ["mg/dl", "mg per dL", "mg per dl"], ["rng/dL", "mg/dL"], ["blood glucose", "lab values"], True),
            UnitDefinition("mmol/L", "millimoles per liter", UnitCategory.CONCENTRATION, "mmol/L", 1.0, 
                         ["mmol per L", "mM"], ["mmol/L"], ["electrolytes"], True),
            UnitDefinition("g/L", "grams per liter", UnitCategory.CONCENTRATION, "g/L", 1.0, 
                         ["g per L", "g/l"], ["g/L"], ["protein levels"], True),
            UnitDefinition("μg/dL", "micrograms per deciliter", UnitCategory.CONCENTRATION, "μg/dL", 1.0, 
                         ["mcg/dL", "μg per dL", "ug/dL"], ["μg/dL"], ["trace elements"], True),
            UnitDefinition("mEq/L", "milliequivalents per liter", UnitCategory.CONCENTRATION, "mEq/L", 1.0, 
                         ["mEq per L"], ["mEq/L"], ["electrolyte balance"], True),
            UnitDefinition("%", "percent", UnitCategory.PERCENTAGE, "%", 1.0, 
                         ["percent", "pct"], ["%"], ["concentration"], True),
        ]
        
        # Pressure units
        pressure_units = [
            UnitDefinition("mmHg", "millimeters of mercury", UnitCategory.PRESSURE, "mmHg", 1.0, 
                         ["mm Hg", "mm of Hg"], ["rnmHg", "mmHG"], ["blood pressure"], True),
            UnitDefinition("kPa", "kilopascal", UnitCategory.PRESSURE, "mmHg", 7.50062, 
                         ["kilopascals"], ["kPa"], ["pressure measurement"]),
            UnitDefinition("torr", "torr", UnitCategory.PRESSURE, "mmHg", 1.0, 
                         ["torrs"], ["torr"], ["pressure measurement"]),
        ]
        
        # Temperature units
        temperature_units = [
            UnitDefinition("°F", "degrees Fahrenheit", UnitCategory.TEMPERATURE, "°F", 1.0, 
                         ["F", "degrees F", "Fahrenheit"], ["°F"], ["body temperature"], True),
            UnitDefinition("°C", "degrees Celsius", UnitCategory.TEMPERATURE, "°C", 1.0, 
                         ["C", "degrees C", "Celsius"], ["°C"], ["body temperature"], True),
            UnitDefinition("K", "Kelvin", UnitCategory.TEMPERATURE, "K", 1.0, 
                         ["Kelvin"], ["K"], ["scientific measurement"], True),
        ]
        
        # Time units
        time_units = [
            UnitDefinition("min", "minute", UnitCategory.TIME, "min", 1.0, 
                         ["mins", "minutes", "minute"], ["rnin", "min"], ["duration"], True),
            UnitDefinition("hr", "hour", UnitCategory.TIME, "min", 60.0, 
                         ["h", "hrs", "hours", "hour"], ["hr"], ["duration"]),
            UnitDefinition("day", "day", UnitCategory.TIME, "min", 1440.0, 
                         ["days", "d"], ["day"], ["dosing interval"]),
            UnitDefinition("week", "week", UnitCategory.TIME, "min", 10080.0, 
                         ["weeks", "wk", "wks"], ["week"], ["dosing interval"]),
        ]
        
        # Activity units
        activity_units = [
            UnitDefinition("IU", "international unit", UnitCategory.ACTIVITY, "IU", 1.0, 
                         ["international units", "units"], ["IU"], ["vitamins", "enzymes"], True),
            UnitDefinition("U", "unit", UnitCategory.ACTIVITY, "IU", 1.0, 
                         ["units", "unit"], ["U"], ["insulin", "enzymes"]),
            UnitDefinition("mEq", "milliequivalent", UnitCategory.ACTIVITY, "mEq", 1.0, 
                         ["milliequivalents"], ["mEq"], ["electrolytes"], True),
            UnitDefinition("osmol", "osmole", UnitCategory.ACTIVITY, "osmol", 1.0, 
                         ["osmoles", "mOsm"], ["osmol"], ["osmolarity"], True),
        ]
        
        # Frequency units (special handling)
        frequency_units = [
            UnitDefinition("BID", "twice daily", UnitCategory.FREQUENCY, "BID", 1.0, 
                         ["twice daily", "b.i.d.", "bid"], ["BID"], ["dosing frequency"], True),
            UnitDefinition("TID", "three times daily", UnitCategory.FREQUENCY, "TID", 1.0, 
                         ["three times daily", "t.i.d.", "tid"], ["TID"], ["dosing frequency"], True),
            UnitDefinition("QID", "four times daily", UnitCategory.FREQUENCY, "QID", 1.0, 
                         ["four times daily", "q.i.d.", "qid"], ["QID"], ["dosing frequency"], True),
            UnitDefinition("QD", "once daily", UnitCategory.FREQUENCY, "QD", 1.0, 
                         ["once daily", "q.d.", "qd", "daily"], ["QD"], ["dosing frequency"], True),
            UnitDefinition("PRN", "as needed", UnitCategory.FREQUENCY, "PRN", 1.0, 
                         ["as needed", "p.r.n.", "prn"], ["PRN"], ["dosing frequency"], True),
        ]
        
        # Combine all unit definitions
        all_units = (mass_units + volume_units + concentration_units + 
                    pressure_units + temperature_units + time_units + 
                    activity_units + frequency_units)
        
        # Index units by symbol and aliases
        for unit_def in all_units:
            # Index by primary symbol
            self.unit_definitions[unit_def.unit_symbol.lower()] = unit_def
            
            # Index by aliases
            for alias in unit_def.aliases:
                self.unit_definitions[alias.lower()] = unit_def
            
            # Index by common errors
            for error in unit_def.common_errors:
                self.unit_definitions[error.lower()] = unit_def
        
        # Set category standards
        for unit_def in all_units:
            if unit_def.is_standard:
                self.category_standards[unit_def.category] = unit_def.unit_symbol

    def normalize_units(self, text: str) -> List[UnitNormalization]:
        """
        Normalize all units found in text.
        
        Args:
            text: Text containing medical units
            
        Returns:
            List of unit normalizations
        """
        start_time = time.time()
        normalizations = []
        
        try:
            # Extract unit patterns from text
            unit_matches = self._extract_unit_patterns(text)
            
            for match in unit_matches:
                normalization = self._normalize_single_unit(match, text)
                if normalization:
                    normalizations.append(normalization)
            
            # Update statistics
            processing_time = time.time() - start_time
            with self.lock:
                self.stats.total_normalizations += len(unit_matches)
                self.stats.successful_normalizations += len(normalizations)
                self.stats.processing_time += processing_time
                
                for norm in normalizations:
                    self.stats.method_usage[norm.method] += 1
                    self.stats.category_usage[norm.category] += 1
                    
                    if norm.method == NormalizationMethod.OCR_CORRECTION:
                        self.stats.ocr_corrections += 1
                    if norm.conversion_factor != 1.0:
                        self.stats.unit_conversions += 1
            
            logger.info(f"Normalized {len(normalizations)} units in {processing_time:.3f}s")
            
            return normalizations
            
        except Exception as e:
            logger.error(f"Error in unit normalization: {str(e)}")
            return []

    def apply_normalizations(self, text: str, normalizations: List[UnitNormalization]) -> str:
        """Apply unit normalizations to text."""
        if not normalizations:
            return text
        
        # Sort by position (reverse order to avoid offset issues)
        sorted_normalizations = sorted(normalizations, key=lambda n: n.span[0], reverse=True)
        
        normalized_text = text
        
        for normalization in sorted_normalizations:
            start, end = normalization.span
            
            # Verify span still matches
            if (start < len(normalized_text) and 
                end <= len(normalized_text) and 
                normalized_text[start:end] == normalization.original_text):
                
                normalized_text = (normalized_text[:start] + 
                                 normalization.normalized_text + 
                                 normalized_text[end:])
        
        return normalized_text

    def _extract_unit_patterns(self, text: str) -> List[Dict[str, Any]]:
        """Extract unit patterns from text."""
        matches = []
        
        for pattern in self.unit_patterns:
            for match in pattern.finditer(text):
                match_info = {
                    'full_match': match.group(0),
                    'value': None,
                    'unit': None,
                    'span': match.span(),
                    'groups': match.groups()
                }
                
                # Extract value and unit from groups
                if len(match.groups()) >= 2:
                    try:
                        match_info['value'] = float(match.group(1))
                        match_info['unit'] = match.group(2).strip()
                    except (ValueError, IndexError):
                        match_info['unit'] = match.group(0)
                elif len(match.groups()) == 1:
                    match_info['unit'] = match.group(1)
                else:
                    match_info['unit'] = match.group(0)
                
                matches.append(match_info)
        
        return matches

    def _normalize_single_unit(self, match_info: Dict[str, Any], context: str) -> Optional[UnitNormalization]:
        """Normalize a single unit match."""
        original_text = match_info['full_match']
        original_unit = match_info['unit']
        value = match_info['value']
        span = match_info['span']
        
        # Apply OCR corrections to unit
        corrected_unit = self._apply_ocr_corrections(original_unit)
        
        # Find unit definition
        unit_def = self._find_unit_definition(corrected_unit, context)
        
        if not unit_def:
            return None
        
        # Determine normalization method
        method = self._determine_normalization_method(original_unit, corrected_unit, unit_def)
        
        # Calculate normalized value if applicable
        normalized_value = None
        if value is not None and unit_def.conversion_factor != 1.0:
            normalized_value = value * unit_def.conversion_factor
        
        # Create normalized text
        if value is not None:
            if normalized_value is not None and unit_def.conversion_factor != 1.0:
                # Convert value and unit
                normalized_text = f"{normalized_value} {unit_def.standard_unit}"
            else:
                # Just normalize unit
                normalized_text = f"{value} {unit_def.unit_symbol}"
        else:
            # Unit only
            normalized_text = unit_def.unit_symbol
        
        # Calculate confidence
        confidence = self._calculate_normalization_confidence(
            original_unit, corrected_unit, unit_def, method
        )
        
        return UnitNormalization(
            original_text=original_text,
            normalized_text=normalized_text,
            original_unit=original_unit,
            normalized_unit=unit_def.unit_symbol,
            conversion_factor=unit_def.conversion_factor,
            category=unit_def.category,
            confidence=confidence,
            method=method,
            confidence_level=classify_confidence(confidence),
            span=span,
            value=value,
            normalized_value=normalized_value,
            metadata={
                'unit_full_name': unit_def.full_name,
                'is_standard_unit': unit_def.is_standard,
                'ocr_corrected': corrected_unit != original_unit,
                'contexts': unit_def.contexts
            }
        )

    def _apply_ocr_corrections(self, unit_text: str) -> str:
        """Apply OCR error corrections to unit text."""
        corrected = unit_text.lower()
        
        # Apply character-level corrections
        for wrong, correct in self.ocr_corrections.items():
            corrected = corrected.replace(wrong, correct)
        
        # Apply unit-specific corrections
        unit_corrections = {
            'rnl': 'ml', 'mI': 'ml', 'rnL': 'mL', 'MG': 'mg',
            'KG': 'kg', 'LB': 'lb', 'LBS': 'lbs', 'rng': 'mg',
            'rng/dL': 'mg/dL', 'mg/dl': 'mg/dL', 'mmol/l': 'mmol/L',
            'μ': 'μ', 'mc': 'μ', 'ug': 'μg', 'mcg': 'μg'
        }
        
        for wrong, correct in unit_corrections.items():
            if corrected == wrong:
                corrected = correct
                break
        
        return corrected

    def _find_unit_definition(self, unit_text: str, context: str) -> Optional[UnitDefinition]:
        """Find unit definition for unit text."""
        unit_lower = unit_text.lower()
        
        # Direct lookup
        if unit_lower in self.unit_definitions:
            return self.unit_definitions[unit_lower]
        
        # Fuzzy matching for partial matches
        best_match = None
        best_score = 0.0
        
        for unit_symbol, unit_def in self.unit_definitions.items():
            # Check symbol similarity
            if unit_lower in unit_symbol or unit_symbol in unit_lower:
                score = len(unit_lower) / max(len(unit_symbol), len(unit_lower))
                if score > best_score:
                    best_score = score
                    best_match = unit_def
            
            # Check alias similarity
            for alias in unit_def.aliases:
                if unit_lower in alias.lower() or alias.lower() in unit_lower:
                    score = len(unit_lower) / max(len(alias), len(unit_lower))
                    if score > best_score:
                        best_score = score
                        best_match = unit_def
        
        # Context-based disambiguation
        if best_match and best_score > 0.7:
            return best_match
        
        return None

    def _determine_normalization_method(self, original: str, corrected: str, unit_def: UnitDefinition) -> NormalizationMethod:
        """Determine the method used for normalization."""
        original_lower = original.lower()
        
        # Check if OCR correction was applied
        if original != corrected:
            return NormalizationMethod.OCR_CORRECTION
        
        # Check if it's a direct symbol match
        if original_lower == unit_def.unit_symbol.lower():
            return NormalizationMethod.DIRECT_MAPPING
        
        # Check if it's an alias expansion
        if original_lower in [alias.lower() for alias in unit_def.aliases]:
            return NormalizationMethod.ABBREVIATION_EXPANSION
        
        # Check if conversion factor is applied
        if unit_def.conversion_factor != 1.0:
            return NormalizationMethod.CONVERSION_FACTOR
        
        return NormalizationMethod.FUZZY_MATCHING

    def _calculate_normalization_confidence(self, original: str, corrected: str, 
                                          unit_def: UnitDefinition, method: NormalizationMethod) -> float:
        """Calculate confidence for normalization."""
        base_confidence = 0.5
        
        # Method-based confidence
        method_confidence = {
            NormalizationMethod.DIRECT_MAPPING: 0.95,
            NormalizationMethod.ABBREVIATION_EXPANSION: 0.90,
            NormalizationMethod.OCR_CORRECTION: 0.85,
            NormalizationMethod.CONVERSION_FACTOR: 0.80,
            NormalizationMethod.CONTEXTUAL_INFERENCE: 0.75,
            NormalizationMethod.FUZZY_MATCHING: 0.60
        }
        
        base_confidence = method_confidence.get(method, 0.5)
        
        # Exact match bonus
        if original.lower() == unit_def.unit_symbol.lower():
            base_confidence += 0.05
        
        # Alias match bonus
        if original.lower() in [alias.lower() for alias in unit_def.aliases]:
            base_confidence += 0.03
        
        # Standard unit bonus
        if unit_def.is_standard:
            base_confidence += 0.02
        
        return min(1.0, base_confidence)

    def convert_units(self, value: float, from_unit: str, to_unit: str) -> Optional[Tuple[float, float]]:
        """
        Convert value between units.
        
        Returns:
            Tuple of (converted_value, confidence) or None if conversion not possible
        """
        from_def = self._find_unit_definition(from_unit, "")
        to_def = self._find_unit_definition(to_unit, "")
        
        if not from_def or not to_def:
            return None
        
        # Check if units are in the same category
        if from_def.category != to_def.category:
            return None
        
        # Special handling for temperature conversion
        if from_def.category == UnitCategory.TEMPERATURE:
            return self._convert_temperature(value, from_unit, to_unit)
        
        # Standard conversion through base unit
        base_value = value * from_def.conversion_factor
        converted_value = base_value / to_def.conversion_factor
        
        # Calculate confidence based on standard units
        confidence = 0.9 if (from_def.is_standard and to_def.is_standard) else 0.8
        
        return converted_value, confidence

    def _convert_temperature(self, value: float, from_unit: str, to_unit: str) -> Optional[Tuple[float, float]]:
        """Convert temperature between units."""
        from_unit = from_unit.upper().replace('°', '')
        to_unit = to_unit.upper().replace('°', '')
        
        # Convert to Celsius first
        if from_unit == 'F':
            celsius = (value - 32) * 5/9
        elif from_unit == 'K':
            celsius = value - 273.15
        else:  # C
            celsius = value
        
        # Convert from Celsius to target
        if to_unit == 'F':
            result = celsius * 9/5 + 32
        elif to_unit == 'K':
            result = celsius + 273.15
        else:  # C
            result = celsius
        
        return result, 0.95

    def get_unit_info(self, unit_symbol: str) -> Optional[Dict[str, Any]]:
        """Get comprehensive information about a unit."""
        unit_def = self._find_unit_definition(unit_symbol, "")
        
        if not unit_def:
            return None
        
        return {
            'symbol': unit_def.unit_symbol,
            'full_name': unit_def.full_name,
            'category': unit_def.category.value,
            'standard_unit': unit_def.standard_unit,
            'conversion_factor': unit_def.conversion_factor,
            'aliases': unit_def.aliases,
            'common_errors': unit_def.common_errors,
            'contexts': unit_def.contexts,
            'is_standard': unit_def.is_standard
        }

    def get_statistics(self) -> Dict[str, Any]:
        """Get normalization statistics."""
        with self.lock:
            return {
                'total_normalizations': self.stats.total_normalizations,
                'successful_normalizations': self.stats.successful_normalizations,
                'ocr_corrections': self.stats.ocr_corrections,
                'unit_conversions': self.stats.unit_conversions,
                'success_rate': (
                    self.stats.successful_normalizations / max(1, self.stats.total_normalizations)
                ),
                'average_processing_time': (
                    self.stats.processing_time / max(1, self.stats.total_normalizations)
                ),
                'method_usage': {
                    method.value: count for method, count in self.stats.method_usage.items()
                },
                'category_usage': {
                    category.value: count for category, count in self.stats.category_usage.items()
                },
                'total_units_defined': len(self.unit_definitions)
            }

def test_unit_normalizer():
    """Test the UnitNormalizer implementation."""
    print("Testing UnitNormalizer...")
    
    # Initialize normalizer
    normalizer = UnitNormalizer()
    
    # Test cases with various unit formats and OCR errors
    test_cases = [
        # Mass units with OCR errors
        "Take 500 rng of medication",  # mg
        "Patient weighs 70 Kg",        # kg
        "Dosage: 250 μg daily",        # μg (correct)
        "Prescribed 100 mcg vitamin",   # mcg -> μg
        "Give 2.5 g of salt",          # g
        
        # Volume measurements
        "Drink 250 rnl of water",      # ml
        "Administer 2.5 mI IV",        # ml
        "Take 1 tsp with meals",       # tsp
        "Apply 5 cc topically",        # cc -> ml
        
        # Concentration values
        "Glucose: 120 mg/dL",          # Standard
        "Hemoglobin: 15 g/L",          # Standard
        "Sodium: 140 mEq/L",           # Standard
        "Creatinine: 1.2 rng/dL",      # mg/dL with OCR error
        
        # Temperature measurements
        "Temperature: 98.6°F",         # Fahrenheit
        "Fever: 39°C",                 # Celsius
        "Room temp: 20 C",             # Celsius without symbol
        
        # Pressure measurements
        "BP: 120/80 rnmHg",            # mmHg with OCR error
        "IOP: 15 mmHG",                # mmHg with case error
        
        # Frequency and dosing
        "Take BID with meals",         # Standard
        "Give TID as needed",          # Standard
        "Apply PRN for pain",          # Standard
        
        # Combined measurements
        """Patient Data:
        Weight: 70 kg
        Height: 175 cm  
        BP: 120/80 mmHg
        Temp: 98.6°F
        Medication: 500 rng BID
        Lab: Glucose 120 mg/dL, Hgb 15 g/L"""
    ]
    
    print("\n--- Testing Unit Normalization ---")
    
    for i, test_text in enumerate(test_cases):
        print(f"\nTest Case {i + 1}: '{test_text}'")
        
        normalizations = normalizer.normalize_units(test_text)
        
        if normalizations:
            print(f"Found {len(normalizations)} units to normalize:")
            for norm in normalizations:
                print(f"  - '{norm.original_text}' -> '{norm.normalized_text}'")
                print(f"    Unit: {norm.original_unit} -> {norm.normalized_unit} ({norm.category.value})")
                print(f"    Method: {norm.method.value}, Confidence: {norm.confidence:.3f}")
                
                if norm.value and norm.normalized_value and norm.conversion_factor != 1.0:
                    print(f"    Converted: {norm.value} -> {norm.normalized_value} (×{norm.conversion_factor})")
                
                if norm.metadata.get('ocr_corrected'):
                    print(f"    OCR corrected: Yes")
        else:
            print("  No units found to normalize")
    
    # Test text normalization
    print("\n--- Testing Text Normalization ---")
    
    error_text = "Patient weighs 70 Kg, prescribed 500 rng BID, BP: 120/80 rnmHg"
    print(f"Original: {error_text}")
    
    normalizations = normalizer.normalize_units(error_text)
    normalized_text = normalizer.apply_normalizations(error_text, normalizations)
    
    print(f"Normalized: {normalized_text}")
    
    # Test unit conversions
    print("\n--- Testing Unit Conversions ---")
    
    conversion_tests = [
        (500, "mg", "g"),        # mg to g
        (70, "kg", "lb"),        # kg to lb  
        (98.6, "°F", "°C"),      # F to C
        (250, "ml", "tsp"),      # ml to tsp
        (1, "g", "mg"),          # g to mg
    ]
    
    for value, from_unit, to_unit in conversion_tests:
        result = normalizer.convert_units(value, from_unit, to_unit)
        if result:
            converted_value, confidence = result
            print(f"{value} {from_unit} = {converted_value:.2f} {to_unit} (confidence: {confidence:.3f})")
        else:
            print(f"Cannot convert {value} {from_unit} to {to_unit}")
    
    # Test unit information
    print("\n--- Testing Unit Information ---")
    
    units_to_check = ["mg", "μg", "ml", "mmHg", "°F", "BID"]
    
    for unit in units_to_check:
        info = normalizer.get_unit_info(unit)
        if info:
            print(f"{unit}:")
            print(f"  Full name: {info['full_name']}")
            print(f"  Category: {info['category']}")
            print(f"  Standard: {info['is_standard']}")
            if info['aliases']:
                print(f"  Aliases: {info['aliases'][:3]}")  # Show first 3
        else:
            print(f"{unit}: No information found")
    
    # Show statistics
    print("\n--- Normalization Statistics ---")
    stats = normalizer.get_statistics()
    print(f"Total normalizations: {stats['total_normalizations']}")
    print(f"Successful normalizations: {stats['successful_normalizations']}")
    print(f"OCR corrections: {stats['ocr_corrections']}")
    print(f"Unit conversions: {stats['unit_conversions']}")
    print(f"Success rate: {stats['success_rate']:.2%}")
    print(f"Average processing time: {stats['average_processing_time']:.4f}s")
    
    if stats['method_usage']:
        print("Method usage:")
        for method, count in stats['method_usage'].items():
            print(f"  {method}: {count}")
    
    if stats['category_usage']:
        print("Category usage:")
        for category, count in stats['category_usage'].items():
            print(f"  {category}: {count}")
    
    print(f"Total units defined: {stats['total_units_defined']}")
    
    print("\nUnit normalizer test completed successfully!")

if __name__ == "__main__":
    test_unit_normalizer()