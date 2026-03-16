"""
Pattern Validators for Healthcare OCR Text Processing.
Provides comprehensive validation and correction of medical identifiers, dates, measurements, and other structured data.
"""

import logging
from typing import Dict, List, Optional, Tuple, Set, Any, Union, Pattern
from enum import Enum
from dataclasses import dataclass, field
import re
import datetime
import time
import phonenumbers
from phonenumbers import PhoneNumberMatch, PhoneNumber
import numpy as np
import json
import threading
from collections import defaultdict, Counter
import string

# Import shared confidence utilities
from ...core.confidence_utils import ConfidenceLevel, classify_confidence

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ValidatorType(Enum):
    """Types of pattern validators."""
    MRN = "mrn"                     # Medical Record Number
    ACCESSION_ID = "accession_id"   # Laboratory accession ID
    DATE = "date"                   # Date validation and normalization
    TIME = "time"                   # Time validation
    PHONE = "phone"                 # Phone number validation
    SSN = "ssn"                     # Social Security Number
    INSURANCE_ID = "insurance_id"   # Insurance member ID
    NPI = "npi"                     # National Provider Identifier
    DEA = "dea"                     # DEA number
    EMAIL = "email"                 # Email address
    ADDRESS = "address"             # Physical address
    ZIP_CODE = "zip_code"           # ZIP/postal code
    MEASUREMENT = "measurement"     # Medical measurements
    VITAL_SIGNS = "vital_signs"     # Vital signs format
    LAB_VALUES = "lab_values"       # Laboratory values
    MEDICATION_ID = "medication_id" # NDC/medication identifiers

class ValidationResult(Enum):
    """Results of pattern validation."""
    VALID = "valid"
    INVALID = "invalid"
    CORRECTABLE = "correctable"
    UNCERTAIN = "uncertain"

@dataclass
class ValidationError:
    """Validation error details."""
    error_type: str
    position: Tuple[int, int]
    message: str
    suggested_correction: Optional[str] = None
    confidence: float = 0.0

@dataclass
class PatternMatch:
    """Pattern match result."""
    validator_type: ValidatorType
    original_text: str
    normalized_text: str
    confidence: float
    validation_result: ValidationResult
    confidence_level: ConfidenceLevel
    span: Tuple[int, int]
    errors: List[ValidationError] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ValidationStats:
    """Statistics for pattern validation."""
    total_validations: int = 0
    valid_patterns: int = 0
    corrected_patterns: int = 0
    invalid_patterns: int = 0
    validation_time: float = 0.0
    validator_usage: Dict[ValidatorType, int] = field(default_factory=lambda: defaultdict(int))

class PatternValidator:
    """Base class for pattern validators."""
    
    def __init__(self, validator_type: ValidatorType):
        self.validator_type = validator_type
        self.patterns: List[Pattern] = []
        self.correction_rules: Dict[str, str] = {}
    
    def validate(self, text: str) -> PatternMatch:
        """Validate a text pattern."""
        raise NotImplementedError
    
    def extract_patterns(self, text: str) -> List[PatternMatch]:
        """Extract all instances of this pattern from text."""
        raise NotImplementedError

class MRNValidator(PatternValidator):
    """Medical Record Number validator."""
    
    def __init__(self):
        super().__init__(ValidatorType.MRN)
        
        # Common MRN patterns
        self.patterns = [
            re.compile(r'\b(?:MRN|Medical\s+Record|Record\s+Number)[:\s]*([A-Z0-9]{6,12})\b', re.IGNORECASE),
            re.compile(r'\b([A-Z]{2,3}\d{6,9})\b'),  # 2-3 letters + 6-9 digits
            re.compile(r'\b(\d{7,10})\b'),           # 7-10 digits only
            re.compile(r'\b([A-Z]\d{6,8})\b'),       # 1 letter + 6-8 digits
        ]
        
        # Correction rules for common OCR errors
        self.correction_rules = {
            'O': '0', 'o': '0', 'I': '1', 'l': '1', '|': '1',
            'S': '5', 'B': '8', 'G': '6', 'Z': '2'
        }
    
    def validate(self, text: str) -> PatternMatch:
        """Validate MRN format."""
        original_text = text.strip()
        
        # Apply basic corrections
        corrected_text = self._apply_corrections(original_text)
        
        # Check length constraints
        if len(corrected_text) < 6 or len(corrected_text) > 12:
            return PatternMatch(
                validator_type=self.validator_type,
                original_text=original_text,
                normalized_text=corrected_text,
                confidence=0.2,
                validation_result=ValidationResult.INVALID,
                confidence_level=ConfidenceLevel.UNCERTAIN,
                span=(0, len(original_text)),
                errors=[ValidationError(
                    "length_error",
                    (0, len(original_text)),
                    f"MRN length should be 6-12 characters, got {len(corrected_text)}"
                )]
            )
        
        # Check character composition
        if not re.match(r'^[A-Z0-9]+$', corrected_text, re.IGNORECASE):
            return PatternMatch(
                validator_type=self.validator_type,
                original_text=original_text,
                normalized_text=corrected_text,
                confidence=0.3,
                validation_result=ValidationResult.INVALID,
                confidence_level=ConfidenceLevel.UNCERTAIN,
                span=(0, len(original_text)),
                errors=[ValidationError(
                    "character_error",
                    (0, len(original_text)),
                    "MRN should contain only letters and numbers"
                )]
            )
        
        # Calculate confidence based on pattern matching
        confidence = self._calculate_mrn_confidence(corrected_text)
        
        if confidence >= 0.8:
            result = ValidationResult.VALID
        elif confidence >= 0.5 and corrected_text != original_text:
            result = ValidationResult.CORRECTABLE
        else:
            result = ValidationResult.INVALID
        
        return PatternMatch(
            validator_type=self.validator_type,
            original_text=original_text,
            normalized_text=corrected_text.upper(),
            confidence=confidence,
            validation_result=result,
            confidence_level=classify_confidence(confidence),
            span=(0, len(original_text)),
            metadata={
                'pattern_score': self._get_pattern_score(corrected_text),
                'corrections_applied': corrected_text != original_text
            }
        )
    
    def extract_patterns(self, text: str) -> List[PatternMatch]:
        """Extract MRN patterns from text."""
        matches = []
        
        for pattern in self.patterns:
            for match in pattern.finditer(text):
                if match.lastindex and match.lastindex >= 1:
                    mrn_text = match.group(1)
                    validation = self.validate(mrn_text)
                    validation.span = match.span(1)
                    matches.append(validation)
                else:
                    # Fallback for patterns without groups
                    mrn_text = match.group(0)
                    validation = self.validate(mrn_text)
                    validation.span = match.span()
                    matches.append(validation)
        
        return matches
    
    def _apply_corrections(self, text: str) -> str:
        """Apply OCR error corrections."""
        corrected = text
        for wrong_char, correct_char in self.correction_rules.items():
            corrected = corrected.replace(wrong_char, correct_char)
        return corrected
    
    def _calculate_mrn_confidence(self, text: str) -> float:
        """Calculate confidence score for MRN."""
        score = 0.5  # Base score
        
        # Length bonus
        if 7 <= len(text) <= 10:
            score += 0.2
        elif 6 <= len(text) <= 12:
            score += 0.1
        
        # Character composition bonus
        letter_count = sum(1 for c in text if c.isalpha())
        digit_count = sum(1 for c in text if c.isdigit())
        
        if digit_count >= 6:  # MRNs typically have many digits
            score += 0.2
        
        if 1 <= letter_count <= 3:  # Some letters, but not too many
            score += 0.1
        
        return min(1.0, score)
    
    def _get_pattern_score(self, text: str) -> float:
        """Get pattern matching score."""
        # Check against common MRN patterns
        if re.match(r'^[A-Z]{2,3}\d{6,9}$', text, re.IGNORECASE):
            return 0.9
        elif re.match(r'^[A-Z]\d{6,8}$', text, re.IGNORECASE):
            return 0.8
        elif re.match(r'^\d{7,10}$', text):
            return 0.7
        else:
            return 0.5
    
class DateValidator(PatternValidator):
    """Date pattern validator and normalizer."""
    
    def __init__(self):
        super().__init__(ValidatorType.DATE)
        
        self.date_patterns = [
            # MM/DD/YYYY, MM-DD-YYYY, MM.DD.YYYY
            re.compile(r'\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})\b'),
            # YYYY/MM/DD, YYYY-MM-DD
            re.compile(r'\b(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})\b'),
            # Month DD, YYYY
            re.compile(r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2}),?\s+(\d{4})\b', re.IGNORECASE),
            # DD Month YYYY
            re.compile(r'\b(\d{1,2})\s+(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{4})\b', re.IGNORECASE),
            # MMDDYYYY, DDMMYYYY (8 digits)
            re.compile(r'\b(\d{8})\b'),
        ]
        
        self.month_names = {
            'january': 1, 'february': 2, 'march': 3, 'april': 4,
            'may': 5, 'june': 6, 'july': 7, 'august': 8,
            'september': 9, 'october': 10, 'november': 11, 'december': 12,
            'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
            'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
        }
    
    def validate(self, text: str) -> PatternMatch:
        """Validate and normalize date format."""
        original_text = text.strip()
        
        try:
            # Try to parse the date
            parsed_date, confidence = self._parse_date(original_text)
            
            if parsed_date:
                # Normalize to standard format
                normalized_text = parsed_date.strftime('%Y-%m-%d')
                
                return PatternMatch(
                    validator_type=self.validator_type,
                    original_text=original_text,
                    normalized_text=normalized_text,
                    confidence=confidence,
                    validation_result=ValidationResult.VALID if confidence > 0.7 else ValidationResult.CORRECTABLE,
                    confidence_level=classify_confidence(confidence),
                    span=(0, len(original_text)),
                    metadata={
                        'parsed_date': parsed_date.isoformat(),
                        'day_of_week': parsed_date.strftime('%A'),
                        'is_future': parsed_date > datetime.date.today(),
                        'age_in_days': (datetime.date.today() - parsed_date).days
                    }
                )
            else:
                return PatternMatch(
                    validator_type=self.validator_type,
                    original_text=original_text,
                    normalized_text=original_text,
                    confidence=0.1,
                    validation_result=ValidationResult.INVALID,
                    confidence_level=ConfidenceLevel.UNCERTAIN,
                    span=(0, len(original_text)),
                    errors=[ValidationError(
                        "parse_error",
                        (0, len(original_text)),
                        "Unable to parse date format"
                    )]
                )
        
        except Exception as e:
            return PatternMatch(
                validator_type=self.validator_type,
                original_text=original_text,
                normalized_text=original_text,
                confidence=0.0,
                validation_result=ValidationResult.INVALID,
                confidence_level=ConfidenceLevel.UNCERTAIN,
                span=(0, len(original_text)),
                errors=[ValidationError(
                    "validation_error",
                    (0, len(original_text)),
                    f"Date validation error: {str(e)}"
                )]
            )
    
    def extract_patterns(self, text: str) -> List[PatternMatch]:
        """Extract date patterns from text."""
        matches = []
        
        for pattern in self.date_patterns:
            for match in pattern.finditer(text):
                date_text = match.group(0)
                validation = self.validate(date_text)
                validation.span = match.span()
                matches.append(validation)
        
        return matches
    
    def _parse_date(self, text: str) -> Tuple[Optional[datetime.date], float]:
        """Parse date string and return date object with confidence."""
        text = text.strip()
        confidence = 0.5
        
        # Try different parsing strategies
        
        # Strategy 1: Standard formats with separators
        for pattern in [r'(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})', 
                       r'(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})']:
            match = re.match(pattern, text)
            if match:
                parts = [int(x) for x in match.groups()]
                
                if len(str(parts[2])) == 2:  # Convert 2-digit year
                    if parts[2] < 30:
                        parts[2] += 2000
                    else:
                        parts[2] += 1900
                
                # Determine if it's MM/DD/YYYY or YYYY/MM/DD
                if parts[0] > 1900:  # First part is year
                    year, month, day = parts
                    confidence = 0.9
                else:  # First part is month
                    month, day, year = parts
                    confidence = 0.8
                
                try:
                    return datetime.date(year, month, day), confidence
                except ValueError:
                    # Try swapping month and day
                    try:
                        return datetime.date(year, day, month), confidence * 0.8
                    except ValueError:
                        continue
        
        # Strategy 2: Month names
        month_pattern = r'(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(\d{1,2}),?\s+(\d{4})'
        match = re.search(month_pattern, text, re.IGNORECASE)
        if match:
            month_name, day, year = match.groups()
            month = self.month_names.get(month_name.lower())
            if month:
                try:
                    return datetime.date(int(year), month, int(day)), 0.95
                except ValueError:
                    pass
        
        # Strategy 3: 8-digit format (MMDDYYYY or DDMMYYYY)
        if re.match(r'^\d{8}$', text):
            # Try MMDDYYYY
            try:
                month = int(text[:2])
                day = int(text[2:4])
                year = int(text[4:])
                return datetime.date(year, month, day), 0.7
            except ValueError:
                # Try DDMMYYYY
                try:
                    day = int(text[:2])
                    month = int(text[2:4])
                    year = int(text[4:])
                    return datetime.date(year, month, day), 0.6
                except ValueError:
                    pass
        
        return None, 0.0
    
class PhoneValidator(PatternValidator):
    """Phone number validator using phonenumbers library."""
    
    def __init__(self, default_country: str = "US"):
        super().__init__(ValidatorType.PHONE)
        self.default_country = default_country
    
    def validate(self, text: str) -> PatternMatch:
        """Validate phone number format."""
        original_text = text.strip()
        
        try:
            # Parse phone number
            phone_number = phonenumbers.parse(original_text, self.default_country)
            
            # Validate the number
            is_valid = phonenumbers.is_valid_number(phone_number)
            is_possible = phonenumbers.is_possible_number(phone_number)
            
            # Format in standard formats
            international = phonenumbers.format_number(phone_number, phonenumbers.PhoneNumberFormat.INTERNATIONAL)
            national = phonenumbers.format_number(phone_number, phonenumbers.PhoneNumberFormat.NATIONAL)
            e164 = phonenumbers.format_number(phone_number, phonenumbers.PhoneNumberFormat.E164)
            
            confidence = 0.9 if is_valid else (0.6 if is_possible else 0.3)
            
            result = ValidationResult.VALID if is_valid else (
                ValidationResult.CORRECTABLE if is_possible else ValidationResult.INVALID
            )
            
            return PatternMatch(
                validator_type=self.validator_type,
                original_text=original_text,
                normalized_text=national.strip(),
                confidence=confidence,
                validation_result=result,
                confidence_level=classify_confidence(confidence),
                span=(0, len(original_text)),
                metadata={
                    'international_format': international,
                    'national_format': national,
                    'e164_format': e164,
                    'country_code': phone_number.country_code,
                    'number_type': phonenumbers.number_type(phone_number).name,
                    'carrier': self._get_carrier_info(phone_number)
                }
            )
        
        except phonenumbers.phonenumberutil.NumberParseException as e:
            return PatternMatch(
                validator_type=self.validator_type,
                original_text=original_text,
                normalized_text=original_text,
                confidence=0.1,
                validation_result=ValidationResult.INVALID,
                confidence_level=ConfidenceLevel.UNCERTAIN,
                span=(0, len(original_text)),
                errors=[ValidationError(
                    "parse_error",
                    (0, len(original_text)),
                    f"Phone parsing error: {e.error_type.name}"
                )]
            )
    
    def extract_patterns(self, text: str) -> List[PatternMatch]:
        """Extract phone number patterns from text."""
        matches = []
        
        try:
            # Use phonenumbers library to find phone numbers
            phone_matches = phonenumbers.PhoneNumberMatcher(text, self.default_country)
            
            for match in phone_matches:
                phone_text = text[match.start:match.end]
                validation = self.validate(phone_text)
                validation.span = (match.start, match.end)
                matches.append(validation)
        
        except Exception as e:
            logger.warning(f"Error extracting phone patterns: {str(e)}")
        
        return matches
    
    def _get_carrier_info(self, phone_number: PhoneNumber) -> str:
        """Get carrier information for phone number."""
        try:
            import phonenumbers.carrier
            return phonenumbers.carrier.name_for_number(phone_number, "en")
        except:
            return "Unknown"
    
class MeasurementValidator(PatternValidator):
    """Medical measurement validator and normalizer."""
    
    def __init__(self):
        super().__init__(ValidatorType.MEASUREMENT)
        
        # Common medical measurement patterns
        self.measurement_patterns = [
            # Blood pressure: 120/80 mmHg
            re.compile(r'\b(\d{2,3})/(\d{2,3})\s*(mmHg|mm\s*Hg)?\b', re.IGNORECASE),
            # Weight: 150 lbs, 68 kg
            re.compile(r'\b(\d+(?:\.\d+)?)\s*(lbs?|pounds?|kg|kilograms?)\b', re.IGNORECASE),
            # Height: 5'10", 170 cm
            re.compile(r'\b(\d+)\'(\d+)\"?\b'),  # Feet and inches
            re.compile(r'\b(\d+(?:\.\d+)?)\s*(cm|centimeters?|in|inches?|ft|feet)\b', re.IGNORECASE),
            # Temperature: 98.6°F, 37°C
            re.compile(r'\b(\d+(?:\.\d+)?)\s*°?\s*([FC])\b', re.IGNORECASE),
            # General measurements with units
            re.compile(r'\b(\d+(?:\.\d+)?)\s*(mg|ml|g|mcg|μg|units?|iu|cc|tsp|tbsp|oz|fl\s*oz)\b', re.IGNORECASE),
        ]
        
        # Unit conversions
        self.unit_conversions = {
            # Weight conversions to kg
            'lbs': 0.453592, 'lb': 0.453592, 'pounds': 0.453592, 'pound': 0.453592,
            'kg': 1.0, 'kilograms': 1.0, 'kilogram': 1.0,
            
            # Length conversions to cm
            'in': 2.54, 'inches': 2.54, 'inch': 2.54,
            'ft': 30.48, 'feet': 30.48, 'foot': 30.48,
            'cm': 1.0, 'centimeters': 1.0, 'centimeter': 1.0,
            
            # Volume conversions to ml
            'tsp': 4.92892, 'teaspoon': 4.92892, 'teaspoons': 4.92892,
            'tbsp': 14.7868, 'tablespoon': 14.7868, 'tablespoons': 14.7868,
            'oz': 29.5735, 'fl oz': 29.5735, 'fluid ounces': 29.5735,
            'cc': 1.0, 'ml': 1.0, 'milliliters': 1.0, 'milliliter': 1.0,
            
            # Mass conversions to mg
            'g': 1000, 'grams': 1000, 'gram': 1000,
            'mg': 1.0, 'milligrams': 1.0, 'milligram': 1.0,
            'mcg': 0.001, 'μg': 0.001, 'micrograms': 0.001, 'microgram': 0.001,
        }
        
        # Normal ranges for common measurements
        self.normal_ranges = {
            'systolic_bp': (90, 140),      # mmHg
            'diastolic_bp': (60, 90),      # mmHg
            'heart_rate': (60, 100),       # bpm
            'temperature_f': (97.0, 99.5), # °F
            'temperature_c': (36.1, 37.5), # °C
            'weight_kg': (40, 200),        # kg
            'height_cm': (140, 220),       # cm
        }
    
    def validate(self, text: str) -> PatternMatch:
        """Validate measurement format and values."""
        original_text = text.strip()
        
        # Try to parse the measurement
        measurement_type, value, unit, confidence = self._parse_measurement(original_text)
        
        if measurement_type:
            # Normalize the measurement
            normalized_text = self._normalize_measurement(measurement_type, value, unit)
            
            # Check if value is in normal range
            is_normal = self._check_normal_range(measurement_type, value, unit)
            
            result = ValidationResult.VALID if confidence > 0.7 else ValidationResult.CORRECTABLE
            
            metadata = {
                'measurement_type': measurement_type,
                'value': value,
                'unit': unit,
                'is_normal_range': is_normal,
                'normalized_value': self._convert_to_standard_unit(value, unit, measurement_type)
            }
            
            # Add range information if available
            if measurement_type in self.normal_ranges:
                metadata['normal_range'] = self.normal_ranges[measurement_type]
            
            return PatternMatch(
                validator_type=self.validator_type,
                original_text=original_text,
                normalized_text=normalized_text,
                confidence=confidence,
                validation_result=result,
                confidence_level=classify_confidence(confidence),
                span=(0, len(original_text)),
                metadata=metadata
            )
        else:
            return PatternMatch(
                validator_type=self.validator_type,
                original_text=original_text,
                normalized_text=original_text,
                confidence=0.1,
                validation_result=ValidationResult.INVALID,
                confidence_level=ConfidenceLevel.UNCERTAIN,
                span=(0, len(original_text)),
                errors=[ValidationError(
                    "parse_error",
                    (0, len(original_text)),
                    "Unable to parse measurement format"
                )]
            )
    
    def extract_patterns(self, text: str) -> List[PatternMatch]:
        """Extract measurement patterns from text."""
        matches = []
        
        for pattern in self.measurement_patterns:
            for match in pattern.finditer(text):
                measurement_text = match.group(0)
                validation = self.validate(measurement_text)
                validation.span = match.span()
                matches.append(validation)
        
        return matches
    
    def _parse_measurement(self, text: str) -> Tuple[Optional[str], Optional[float], Optional[str], float]:
        """Parse measurement text and extract type, value, unit, and confidence."""
        text = text.strip()
        confidence = 0.5
        
        # Blood pressure pattern
        bp_match = re.match(r'(\d{2,3})/(\d{2,3})\s*(mmHg|mm\s*Hg)?', text, re.IGNORECASE)
        if bp_match:
            systolic, diastolic = int(bp_match.group(1)), int(bp_match.group(2))
            return 'blood_pressure', (systolic, diastolic), 'mmHg', 0.9
        
        # Temperature pattern
        temp_match = re.match(r'(\d+(?:\.\d+)?)\s*°?\s*([FC])', text, re.IGNORECASE)
        if temp_match:
            value, unit = float(temp_match.group(1)), temp_match.group(2).upper()
            return f'temperature_{unit.lower()}', value, f'°{unit}', 0.9
        
        # Height in feet/inches
        height_ft_match = re.match(r'(\d+)\'(\d+)\"?', text)
        if height_ft_match:
            feet, inches = int(height_ft_match.group(1)), int(height_ft_match.group(2))
            total_inches = feet * 12 + inches
            return 'height_cm', total_inches * 2.54, 'cm', 0.8
        
        # General number + unit pattern
        general_match = re.match(r'(\d+(?:\.\d+)?)\s*([a-zA-Zμ°]+)', text, re.IGNORECASE)
        if general_match:
            value, unit = float(general_match.group(1)), general_match.group(2).lower()
            
            # Determine measurement type based on unit
            measurement_type = self._infer_measurement_type(unit)
            return measurement_type, value, unit, 0.7
        
        return None, None, None, 0.0
    
    def _infer_measurement_type(self, unit: str) -> str:
        """Infer measurement type from unit."""
        unit = unit.lower()
        
        weight_units = ['lbs', 'lb', 'kg', 'pounds', 'pound', 'kilograms', 'kilogram']
        height_units = ['cm', 'in', 'ft', 'inches', 'feet', 'centimeters']
        volume_units = ['ml', 'cc', 'tsp', 'tbsp', 'oz', 'fl oz']
        mass_units = ['mg', 'g', 'mcg', 'μg', 'grams', 'milligrams']
        
        if unit in weight_units:
            return 'weight'
        elif unit in height_units:
            return 'height'
        elif unit in volume_units:
            return 'volume'
        elif unit in mass_units:
            return 'mass'
        else:
            return 'unknown'
    
    def _normalize_measurement(self, measurement_type: str, value: Union[float, Tuple], unit: str) -> str:
        """Normalize measurement to standard format."""
        if measurement_type == 'blood_pressure':
            systolic, diastolic = value
            return f"{systolic}/{diastolic} mmHg"
        elif measurement_type.startswith('temperature'):
            return f"{value}°{unit[-1]}"
        elif isinstance(value, tuple):
            return f"{value[0]}/{value[1]} {unit}"
        else:
            return f"{value} {unit}"
    
    def _convert_to_standard_unit(self, value: Union[float, Tuple], unit: str, measurement_type: str) -> Union[float, Tuple]:
        """Convert measurement to standard unit."""
        if isinstance(value, tuple):
            return value  # Blood pressure, don't convert
        
        unit_lower = unit.lower()
        if unit_lower in self.unit_conversions:
            return value * self.unit_conversions[unit_lower]
        
        return value
    
    def _check_normal_range(self, measurement_type: str, value: Union[float, Tuple], unit: str) -> bool:
        """Check if measurement is in normal range."""
        if measurement_type == 'blood_pressure':
            systolic, diastolic = value
            systolic_normal = self.normal_ranges['systolic_bp'][0] <= systolic <= self.normal_ranges['systolic_bp'][1]
            diastolic_normal = self.normal_ranges['diastolic_bp'][0] <= diastolic <= self.normal_ranges['diastolic_bp'][1]
            return systolic_normal and diastolic_normal
        elif measurement_type in self.normal_ranges:
            min_val, max_val = self.normal_ranges[measurement_type]
            return min_val <= value <= max_val
        
        return True  # Unknown measurement type, assume normal
    
class PatternValidatorManager:
    """
    Manager for all pattern validators.
    
    Features:
    - Comprehensive validation of medical identifiers and measurements
    - Pattern extraction and normalization
    - Multi-validator coordination
    - Performance monitoring and statistics
    """
    
    def __init__(self, enabled_validators: List[ValidatorType] = None):
        """Initialize pattern validator manager."""
        if enabled_validators is None:
            enabled_validators = [
                ValidatorType.MRN,
                ValidatorType.DATE,
                ValidatorType.PHONE,
                ValidatorType.MEASUREMENT
            ]
        
        # Initialize validators
        self.validators: Dict[ValidatorType, PatternValidator] = {}
        
        for validator_type in enabled_validators:
            if validator_type == ValidatorType.MRN:
                self.validators[validator_type] = MRNValidator()
            elif validator_type == ValidatorType.DATE:
                self.validators[validator_type] = DateValidator()
            elif validator_type == ValidatorType.PHONE:
                self.validators[validator_type] = PhoneValidator()
            elif validator_type == ValidatorType.MEASUREMENT:
                self.validators[validator_type] = MeasurementValidator()
            # Add other validators as needed
        
        # Statistics
        self.stats = ValidationStats()
        
        # Thread safety
        self.lock = threading.Lock()
        
        logger.info(f"PatternValidatorManager initialized with {len(self.validators)} validators")
    
    def validate_text(self, text: str, validator_types: List[ValidatorType] = None) -> List[PatternMatch]:
        """Validate text using specified validators."""
        if validator_types is None:
            validator_types = list(self.validators.keys())
        
        start_time = time.time()
        all_matches = []
        
        try:
            for validator_type in validator_types:
                if validator_type in self.validators:
                    validator = self.validators[validator_type]
                    matches = validator.extract_patterns(text)
                    all_matches.extend(matches)
                    
                    # Update statistics
                    with self.lock:
                        self.stats.validator_usage[validator_type] += len(matches)
                        self.stats.total_validations += len(matches)
                        
                        for match in matches:
                            if match.validation_result == ValidationResult.VALID:
                                self.stats.valid_patterns += 1
                            elif match.validation_result == ValidationResult.CORRECTABLE:
                                self.stats.corrected_patterns += 1
                            else:
                                self.stats.invalid_patterns += 1
            
            # Sort matches by position
            all_matches.sort(key=lambda m: m.span[0])
            
            # Remove overlapping matches (keep highest confidence)
            non_overlapping_matches = self._remove_overlaps(all_matches)
            
            # Update processing time
            processing_time = time.time() - start_time
            with self.lock:
                self.stats.validation_time += processing_time
            
            logger.info(f"Validated text with {len(non_overlapping_matches)} patterns in {processing_time:.3f}s")
            
            return non_overlapping_matches
            
        except Exception as e:
            logger.error(f"Error in text validation: {str(e)}")
            return []
    
    def apply_corrections(self, text: str, matches: List[PatternMatch]) -> str:
        """Apply corrections to text based on pattern matches."""
        if not matches:
            return text
        
        # Sort matches by position (reverse order to avoid offset issues)
        sorted_matches = sorted(matches, key=lambda m: m.span[0], reverse=True)
        
        corrected_text = text
        
        for match in sorted_matches:
            if (match.validation_result in [ValidationResult.VALID, ValidationResult.CORRECTABLE] and
                match.normalized_text != match.original_text):
                
                start, end = match.span
                
                # Verify the span still matches
                if (start < len(corrected_text) and 
                    end <= len(corrected_text) and 
                    corrected_text[start:end] == match.original_text):
                    
                    corrected_text = (corrected_text[:start] + 
                                    match.normalized_text + 
                                    corrected_text[end:])
        
        return corrected_text
    
    def get_validation_report(self, matches: List[PatternMatch]) -> Dict[str, Any]:
        """Generate validation report for matches."""
        report = {
            'total_patterns': len(matches),
            'valid_patterns': sum(1 for m in matches if m.validation_result == ValidationResult.VALID),
            'correctable_patterns': sum(1 for m in matches if m.validation_result == ValidationResult.CORRECTABLE),
            'invalid_patterns': sum(1 for m in matches if m.validation_result == ValidationResult.INVALID),
            'high_confidence': sum(1 for m in matches if m.confidence_level == ConfidenceLevel.HIGH),
            'medium_confidence': sum(1 for m in matches if m.confidence_level == ConfidenceLevel.MEDIUM),
            'low_confidence': sum(1 for m in matches if m.confidence_level == ConfidenceLevel.LOW),
            'patterns_by_type': defaultdict(int),
            'avg_confidence': np.mean([m.confidence for m in matches]) if matches else 0.0,
            'errors': []
        }
        
        for match in matches:
            report['patterns_by_type'][match.validator_type.value] += 1
            if match.errors:
                report['errors'].extend(match.errors)
        
        return report
    
    def _remove_overlaps(self, matches: List[PatternMatch]) -> List[PatternMatch]:
        """Remove overlapping matches, keeping highest confidence ones."""
        if not matches:
            return matches
        
        # Sort by start position
        sorted_matches = sorted(matches, key=lambda m: m.span[0])
        
        non_overlapping = []
        
        for match in sorted_matches:
            # Check if this match overlaps with any existing match
            overlaps = False
            
            for existing in non_overlapping:
                if self._spans_overlap(match.span, existing.span):
                    # If current match has higher confidence, replace existing
                    if match.confidence > existing.confidence:
                        non_overlapping.remove(existing)
                        non_overlapping.append(match)
                    overlaps = True
                    break
            
            if not overlaps:
                non_overlapping.append(match)
        
        return non_overlapping
    
    def _spans_overlap(self, span1: Tuple[int, int], span2: Tuple[int, int]) -> bool:
        """Check if two spans overlap."""
        return not (span1[1] <= span2[0] or span2[1] <= span1[0])
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get validation statistics."""
        with self.lock:
            return {
                'total_validations': self.stats.total_validations,
                'valid_patterns': self.stats.valid_patterns,
                'corrected_patterns': self.stats.corrected_patterns,
                'invalid_patterns': self.stats.invalid_patterns,
                'total_validation_time': self.stats.validation_time,
                'average_validation_time': (
                    self.stats.validation_time / max(1, self.stats.total_validations)
                ),
                'validator_usage': {
                    validator_type.value: count
                    for validator_type, count in self.stats.validator_usage.items()
                },
                'enabled_validators': list(self.validators.keys())
            }

def test_pattern_validators():
    """Test the pattern validation system."""
    print("Testing PatternValidators...")
    
    # Initialize validator manager
    manager = PatternValidatorManager()
    
    # Test cases
    test_cases = [
        # MRN patterns
        "Patient MRN: ABC123456",
        "Medical Record Number: XY7890123",
        "Record #: 12345678",
        
        # Date patterns
        "DOB: 01/15/1985",
        "Date of service: January 15, 2023",
        "Appointment: 2023-12-25",
        "Born: 15 January 1985",
        
        # Phone patterns
        "Contact: (555) 123-4567",
        "Phone: +1-800-555-0123",
        "Call 555.123.4567 for info",
        
        # Measurement patterns
        "BP: 120/80 mmHg",
        "Weight: 150 lbs",
        "Height: 5'10\"",
        "Temperature: 98.6°F",
        "Dosage: 10 mg",
        
        # Combined patterns
        """Patient John Doe, MRN: ABC123456
        DOB: 01/15/1985
        Contact: (555) 123-4567
        Weight: 150 lbs, Height: 5'10\"
        BP: 120/80 mmHg, Temp: 98.6°F
        Last visit: December 25, 2023"""
    ]
    
    print("\n--- Testing Individual Patterns ---")
    
    for i, test_text in enumerate(test_cases):
        print(f"\nTest Case {i + 1}: '{test_text}'")
        
        matches = manager.validate_text(test_text)
        
        if matches:
            print(f"Found {len(matches)} patterns:")
            for match in matches:
                print(f"  - {match.validator_type.value}: '{match.original_text}' -> '{match.normalized_text}'")
                print(f"    Confidence: {match.confidence:.3f} ({match.confidence_level.value})")
                print(f"    Result: {match.validation_result.value}")
                if match.metadata:
                    key_metadata = {k: v for k, v in match.metadata.items() if k in ['pattern_score', 'is_normal_range', 'number_type']}
                    if key_metadata:
                        print(f"    Metadata: {key_metadata}")
                if match.errors:
                    for error in match.errors:
                        print(f"    Error: {error.message}")
        else:
            print("  No patterns found")
    
    # Test text correction
    print("\n--- Testing Text Correction ---")
    
    error_text = """Patient MRN: ABC123O56 (O instead of 0)
    DOB: O1/15/l985 (OCR errors: O->0, l->1)
    Contact: (555) l23-456O
    BP: l20/8O mmHg"""
    
    print(f"Original text with OCR errors:\n{error_text}")
    
    matches = manager.validate_text(error_text)
    corrected_text = manager.apply_corrections(error_text, matches)
    
    print(f"\nCorrected text:\n{corrected_text}")
    
    print(f"\nCorrections applied:")
    for match in matches:
        if match.original_text != match.normalized_text:
            print(f"  - '{match.original_text}' -> '{match.normalized_text}' ({match.validator_type.value})")
    
    # Generate validation report
    print("\n--- Validation Report ---")
    
    report = manager.get_validation_report(matches)
    print(f"Total patterns found: {report['total_patterns']}")
    print(f"Valid patterns: {report['valid_patterns']}")
    print(f"Correctable patterns: {report['correctable_patterns']}")
    print(f"Invalid patterns: {report['invalid_patterns']}")
    print(f"Average confidence: {report['avg_confidence']:.3f}")
    
    print("Patterns by type:")
    for pattern_type, count in report['patterns_by_type'].items():
        print(f"  {pattern_type}: {count}")
    
    if report['errors']:
        print(f"Errors found: {len(report['errors'])}")
        for error in report['errors'][:3]:  # Show first 3 errors
            print(f"  - {error.message}")
    
    # Show statistics
    print("\n--- Overall Statistics ---")
    stats = manager.get_statistics()
    print(f"Total validations: {stats['total_validations']}")
    print(f"Valid patterns: {stats['valid_patterns']}")
    print(f"Corrected patterns: {stats['corrected_patterns']}")
    print(f"Invalid patterns: {stats['invalid_patterns']}")
    print(f"Average validation time: {stats['average_validation_time']:.4f}s")
    
    print("Validator usage:")
    for validator, count in stats['validator_usage'].items():
        print(f"  {validator}: {count}")
    
    print("\nPattern validators test completed successfully!")

if __name__ == "__main__":
    test_pattern_validators()