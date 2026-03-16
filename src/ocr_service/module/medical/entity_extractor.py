"""
Medical entity extraction module using multiple NLP models.

This module provides comprehensive medical Named Entity Recognition (NER) capabilities
for healthcare documents processed through OCR. It includes:

- EntityExtractor: Base class using regex patterns for medical entity extraction
- MedicalEntityExtractor: Advanced extractor using medspaCy/scispaCy for NER,
  entity linking to medical ontologies, context analysis, and section detection.

Features:
- Integration with medspaCy/scispaCy for medical NER
- Support for multiple medical entity types (medications, conditions, procedures, etc.)
- Custom medical entity recognition models
- Entity linking to medical ontologies (UMLS, RxNorm, SNOMED-CT, ICD-10)
- Confidence scoring and entity validation
- Span offset tracking for precise entity location
- Custom entity recognition for healthcare-specific terms
- Performance optimization for large document processing
"""

import re
import json
import logging
import sqlite3
from typing import Dict, List, Tuple, Optional, Set, NamedTuple, Union, Any, Iterator
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter
import threading
import numpy as np
from contextlib import contextmanager

from ...core.models import ExtractedEntity, EntityType
from ...core.exceptions import EntityExtractionException

try:
    import spacy
    from spacy import displacy
    from spacy.tokens import Doc, Span, Token
    from spacy.matcher import Matcher, PhraseMatcher
    from spacy.util import filter_spans
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logging.warning("spaCy not available. Core NER functionality will be limited.")

try:
    import medspacy
    from medspacy import visualize
    from medspacy.ner import TargetRule
    from medspacy.context import ConTextRule
    from medspacy.section_detection import Sectionizer
    MEDSPACY_AVAILABLE = True
except ImportError:
    MEDSPACY_AVAILABLE = False
    logging.warning("medspaCy not available. Medical NER features will be limited.")

try:
    import scispacy
    import en_core_sci_sm
    import en_core_sci_md
    import en_core_sci_lg
    SCISPACY_AVAILABLE = True
except ImportError:
    SCISPACY_AVAILABLE = False
    logging.warning("sciSpaCy not available. Scientific NER features will be limited.")


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data classes and type constants used by MedicalEntityExtractor
# ---------------------------------------------------------------------------

@dataclass
class EntitySpan:
    """Represents a span of text with character offsets"""
    start: int
    end: int
    text: str

    def __len__(self) -> int:
        return self.end - self.start

    def overlaps(self, other: 'EntitySpan') -> bool:
        """Check if this span overlaps with another"""
        return not (self.end <= other.start or other.end <= self.start)

    def contains(self, other: 'EntitySpan') -> bool:
        """Check if this span contains another span"""
        return self.start <= other.start and self.end >= other.end


@dataclass
class MedicalEntity:
    """Represents a medical entity with comprehensive metadata"""
    text: str
    label: str  # Entity type (MEDICATION, CONDITION, PROCEDURE, etc.)
    span: EntitySpan
    confidence: float
    semantic_type: str  # UMLS semantic type
    cui: Optional[str] = None  # UMLS Concept Unique Identifier
    rxnorm_id: Optional[str] = None  # RxNorm identifier
    snomed_id: Optional[str] = None  # SNOMED-CT identifier
    icd10_code: Optional[str] = None  # ICD-10 code
    negated: bool = False  # Whether entity is negated
    uncertain: bool = False  # Whether entity is uncertain
    conditional: bool = False  # Whether entity is conditional
    generic: bool = False  # Whether entity is generic
    section: Optional[str] = None  # Document section where found
    modifiers: List[str] = field(default_factory=list)  # Context modifiers
    attributes: Dict[str, Any] = field(default_factory=dict)  # Additional attributes


@dataclass
class EntityExtractionResult:
    """Complete result from medical entity extraction"""
    text: str
    entities: List[MedicalEntity]
    sections: Dict[str, List[MedicalEntity]]
    processing_time: float
    model_used: str
    confidence_threshold: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def get_entities_by_type(self, entity_type: str) -> List[MedicalEntity]:
        """Get all entities of a specific type"""
        return [entity for entity in self.entities if entity.label == entity_type]

    def get_entities_by_section(self, section: str) -> List[MedicalEntity]:
        """Get all entities from a specific section"""
        return self.sections.get(section, [])


class MedicalEntityType:
    """Medical entity type string constants used by MedicalEntityExtractor"""
    MEDICATION = "MEDICATION"
    DOSAGE = "DOSAGE"
    FREQUENCY = "FREQUENCY"
    ROUTE = "ROUTE"
    CONDITION = "CONDITION"
    SYMPTOM = "SYMPTOM"
    PROCEDURE = "PROCEDURE"
    ANATOMY = "ANATOMY"
    LAB_TEST = "LAB_TEST"
    LAB_VALUE = "LAB_VALUE"
    VITAL_SIGN = "VITAL_SIGN"
    ALLERGY = "ALLERGY"
    FAMILY_HISTORY = "FAMILY_HISTORY"
    SOCIAL_HISTORY = "SOCIAL_HISTORY"
    DEVICE = "DEVICE"
    HEALTHCARE_PROVIDER = "HEALTHCARE_PROVIDER"
    DATE = "DATE"
    TIME = "TIME"
    AGE = "AGE"
    GENDER = "GENDER"
    RACE = "RACE"
    INSURANCE = "INSURANCE"


class SemanticType:
    """UMLS semantic types"""
    CLINICAL_DRUG = "T121"
    DISEASE_SYNDROME = "T047"
    THERAPEUTIC_PROCEDURE = "T061"
    DIAGNOSTIC_PROCEDURE = "T060"
    ANATOMICAL_STRUCTURE = "T017"
    LABORATORY_PROCEDURE = "T059"
    SIGN_SYMPTOM = "T184"
    BODY_SUBSTANCE = "T031"
    PHARMACOLOGIC_SUBSTANCE = "T121"


class SectionType:
    """Document section types"""
    CHIEF_COMPLAINT = "chief_complaint"
    HISTORY_PRESENT_ILLNESS = "history_present_illness"
    PAST_MEDICAL_HISTORY = "past_medical_history"
    MEDICATIONS = "medications"
    ALLERGIES = "allergies"
    SOCIAL_HISTORY = "social_history"
    FAMILY_HISTORY = "family_history"
    REVIEW_SYSTEMS = "review_systems"
    PHYSICAL_EXAM = "physical_exam"
    ASSESSMENT_PLAN = "assessment_plan"
    LAB_RESULTS = "lab_results"
    IMAGING = "imaging"
    DISCHARGE_INSTRUCTIONS = "discharge_instructions"


# ---------------------------------------------------------------------------
# EntityExtractor -- base class (regex / pattern-based extraction)
# ---------------------------------------------------------------------------

class EntityExtractor:
    """Extracts medical entities from text using multiple methods"""

    def __init__(self):
        # Note: Model loading would be handled by model_manager
        # self.ner_model = model_manager.get_model('ner')
        # self.spacy_model = model_manager.get_model('spacy')

        # Medical patterns for regex extraction
        self._init_patterns()

    def _init_patterns(self):
        """Initialize regex patterns for medical entities"""
        self.patterns = {
            'medications': [
                # Common prescription format: TAB. NAME strength
                r'TAB\.\s*([A-Z][A-Z\s-]+)\s*(\d+\.?\d*\s*(?:mg|mcg|g|mL|units?))',
                # CAP. format for capsules
                r'CAP\.\s*([A-Z][A-Z\s-]+)\s*(\d+\.?\d*\s*(?:mg|mcg|g|mL|units?))',
                # SYRUP format
                r'([A-Z][A-Z\s]+)\s*SYRUP',
                # Common Indian prescription medications
                r'\b(ATOCOR|CEFTUM|DULCOFLEX|SYNDOPA|LEVIPILL|DOXOLIN|DIGRAFT|MONTEK|RAZO|ALPRAX|SINAREST|BENADRYL)\b',
                # Generic pattern with dosage
                r'\b([A-Z][a-z]+(?:[\s-][A-Z]?[a-z]+)*)\s+(\d+\.?\d*\s*(?:mg|mcg|g|mL|units?))\b',
                # Common medications
                r'\b(aspirin|ibuprofen|acetaminophen|metformin|lisinopril|atorvastatin|omeprazole|levothyroxine|amlodipine|simvastatin)\b',
            ],
            'dosages': [
                # Numeric dosages with units
                r'(\d+\.?\d*)\s*(mg|mcg|g|mL|units?|tablets?|capsules?)',
                # Frequency patterns
                r'(once|twice|three times|four times|\d+\s*times?)\s*(daily|a day|per day|in a day)',
                r'(\d+/\d+)\s*(daily|per day)',  # fractional doses like 1/2 daily
                r'(1|2|3|4)\s*(times?\s*daily|times?\s*a\s*day)',
                # Morning/afternoon/night patterns
                r'(morning|afternoon|evening|night|before\s+food|after\s+food)',
            ],
            'lab_values': [
                r'(WBC|RBC|Hgb|Hct|PLT|Na|K|Cl|CO2|BUN|Cr|Glucose)[:\s]+(\d+\.?\d*)',
                r'(Blood pressure|BP)[:\s]+(\d+/\d+)',
                r'(Weight|BMI)[:\s]+(\d+\.?\d*)',
            ],
            'dates': [
                # DD/MM/YYYY format common in prescriptions
                r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
                r'(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}',
                # Next review date
                r'Next\s+review[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            ],
            'patient_info': [
                # Patient name patterns
                r'NAME[:\s]*([A-Z][A-Za-z\s]+)',
                r'Mr\.\s*([A-Z][A-Za-z\s]+)',
                r'Mrs\.\s*([A-Z][A-Za-z\s]+)',
                r'Ms\.\s*([A-Z][A-Za-z\s]+)',
                # Age patterns
                r'(\d+)\s*Years?\s*(\d+)?\s*Months?',
                r'AGE[:\s]*(\d+)',
                # Gender
                r'GENDER[:\s]*(MALE|FEMALE)',
                r'(MALE|FEMALE)',
            ],
            'prescriber_info': [
                # Doctor name patterns
                r'Dr\.?\s*([A-Z][A-Za-z\s\.]+)',
                r'Name\s*&\s*Signature[:\s]*([A-Za-z\s\.]+)',
                # Registration numbers
                r'Reg\s*No[:\s]*(\d+)',
                r'RegNo[:\s]*(\d+)',
            ],
            'timing_instructions': [
                # Food relation
                r'(before\s+food|after\s+food|with\s+food)',
                r'(Before|After)\s+(breakfast|lunch|dinner)',
                # Time of day
                r'(Morning|Afternoon|Evening|Night)',
                # Days count
                r'(\d+)\s*days?',
                r'for\s*(\d+)\s*days?',
            ],
            'medical_codes': [
                r'(ICD-10|ICD-9|CPT|SNOMED)[:\s]*([A-Z0-9]+(?:\.[A-Z0-9]+)*)',
                r'\b([A-Z]\d{2}(?:\.\d+)?)\b',  # ICD codes
            ]
        }

    def extract(self, text: str) -> Dict[EntityType, List[ExtractedEntity]]:
        """
        Extract all medical entities from text

        Args:
            text: Input text

        Returns:
            Dictionary mapping entity types to lists of extracted entities
        """
        entities = defaultdict(list)

        try:
            # Method 1: BioBERT NER
            # bert_entities = self._extract_with_bert(text)
            # entities = self._merge_entities(entities, bert_entities)

            # Method 2: ScispaCy NER
            # spacy_entities = self._extract_with_spacy(text)
            # entities = self._merge_entities(entities, spacy_entities)

            # Method 3: Pattern-based extraction
            pattern_entities = self._extract_with_patterns(text)
            entities = self._merge_entities(entities, pattern_entities)

            # Deduplicate entities
            for entity_type in entities:
                entities[entity_type] = self._deduplicate_entities(entities[entity_type])

            return dict(entities)

        except Exception as e:
            logger.error(f"Entity extraction failed: {str(e)}")
            raise EntityExtractionException(f"Failed to extract entities: {str(e)}")

    def _extract_with_patterns(self, text: str) -> Dict[EntityType, List[ExtractedEntity]]:
        """Extract entities using regex patterns"""
        entities = defaultdict(list)

        # Extract medications
        for pattern in self.patterns['medications']:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entity = ExtractedEntity(
                    text=match.group(0),
                    entity_type=EntityType.MEDICATION,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.95,
                    metadata={'source': 'pattern', 'pattern': pattern}
                )
                entities[EntityType.MEDICATION].append(entity)

        # Extract lab values
        for pattern in self.patterns['lab_values']:
            for match in re.finditer(pattern, text):
                entity = ExtractedEntity(
                    text=match.group(0),
                    entity_type=EntityType.LAB_VALUE,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.95,
                    metadata={'source': 'pattern', 'test_name': match.group(1), 'value': match.group(2)}
                )
                entities[EntityType.LAB_VALUE].append(entity)

        # Extract dates
        for pattern in self.patterns['dates']:
            for match in re.finditer(pattern, text):
                entity = ExtractedEntity(
                    text=match.group(0),
                    entity_type=EntityType.DATE,
                    start_pos=match.start(),
                    end_pos=match.end(),
                    confidence=0.95,
                    metadata={'source': 'pattern'}
                )
                entities[EntityType.DATE].append(entity)

        return entities

    def _chunk_text(self, text: str, chunk_size: int) -> List[tuple]:
        """Chunk text for processing"""
        chunks = []
        for i in range(0, len(text), chunk_size):
            chunk = text[i:i + chunk_size]
            chunks.append((i, chunk))
        return chunks

    def _merge_entities(
        self,
        entities1: Dict[EntityType, List[ExtractedEntity]],
        entities2: Dict[EntityType, List[ExtractedEntity]]
    ) -> Dict[EntityType, List[ExtractedEntity]]:
        """Merge two entity dictionaries"""
        for entity_type, entity_list in entities2.items():
            entities1[entity_type].extend(entity_list)
        return entities1

    def _deduplicate_entities(self, entities: List[ExtractedEntity]) -> List[ExtractedEntity]:
        """Remove duplicate entities based on text and position"""
        if not entities:
            return []

        # Sort by start position
        entities.sort(key=lambda x: x.start_pos)

        deduped = []
        for entity in entities:
            # Check if this entity overlaps with any already added
            is_duplicate = False
            for existing in deduped:
                # Check for overlap
                if (entity.start_pos >= existing.start_pos and entity.start_pos < existing.end_pos) or \
                   (entity.end_pos > existing.start_pos and entity.end_pos <= existing.end_pos):
                    # Keep the one with higher confidence
                    if entity.confidence > existing.confidence:
                        deduped.remove(existing)
                        deduped.append(entity)
                    is_duplicate = True
                    break

                # Check for same text at different positions (within 10 chars)
                if entity.text.lower() == existing.text.lower() and \
                   abs(entity.start_pos - existing.start_pos) < 10:
                    is_duplicate = True
                    break

            if not is_duplicate:
                deduped.append(entity)

        return deduped

    def extract_prescription_entities(self, text: str) -> Dict[str, List[Dict[str, Any]]]:
        """
        Enhanced prescription-specific entity extraction using comprehensive patterns

        Args:
            text: Input text from OCR

        Returns:
            Dictionary with categorized extracted entities
        """
        entities = {
            'Patient Information': [],
            'Medication': [],
            'Prescriber': [],
            'Dosage': [],
            'Timing': [],
            'Dates': [],
            'Lab Values': []
        }

        # Process text line by line for better context
        lines = text.split('\n')

        for line_idx, line in enumerate(lines):
            if not line.strip():
                continue

            # Extract patient information
            for pattern in self.patterns['patient_info']:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    entities['Patient Information'].append({
                        'text': match.group(0).strip(),
                        'value': match.group(1) if match.groups() else match.group(0).strip(),
                        'line': line_idx,
                        'confidence': 0.9,
                        'type': 'patient_info'
                    })

            # Extract medications - more comprehensive
            medication_found = False
            for pattern in self.patterns['medications']:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    full_text = match.group(0).strip()
                    medication_name = match.group(1) if match.groups() else full_text
                    dosage = match.group(2) if len(match.groups()) > 1 else ""

                    entities['Medication'].append({
                        'text': full_text,
                        'name': medication_name.strip(),
                        'dosage': dosage.strip(),
                        'line': line_idx,
                        'confidence': 0.95,
                        'type': 'medication'
                    })
                    medication_found = True

            # Extract dosages and timing
            for pattern in self.patterns['dosages']:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    entities['Dosage'].append({
                        'text': match.group(0).strip(),
                        'value': match.group(1) if match.groups() else match.group(0).strip(),
                        'unit': match.group(2) if len(match.groups()) > 1 else "",
                        'line': line_idx,
                        'confidence': 0.9,
                        'type': 'dosage'
                    })

            # Extract timing instructions
            for pattern in self.patterns['timing_instructions']:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    entities['Timing'].append({
                        'text': match.group(0).strip(),
                        'instruction': match.group(1) if match.groups() else match.group(0).strip(),
                        'line': line_idx,
                        'confidence': 0.85,
                        'type': 'timing'
                    })

            # Extract prescriber information
            for pattern in self.patterns['prescriber_info']:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    entities['Prescriber'].append({
                        'text': match.group(0).strip(),
                        'name': match.group(1) if match.groups() else match.group(0).strip(),
                        'line': line_idx,
                        'confidence': 0.9,
                        'type': 'prescriber'
                    })

            # Extract dates
            for pattern in self.patterns['dates']:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    entities['Dates'].append({
                        'text': match.group(0).strip(),
                        'date': match.group(1) if match.groups() else match.group(0).strip(),
                        'line': line_idx,
                        'confidence': 0.95,
                        'type': 'date'
                    })

            # Extract lab values
            for pattern in self.patterns['lab_values']:
                for match in re.finditer(pattern, line, re.IGNORECASE):
                    entities['Lab Values'].append({
                        'text': match.group(0).strip(),
                        'test': match.group(1) if match.groups() else "",
                        'value': match.group(2) if len(match.groups()) > 1 else match.group(0).strip(),
                        'line': line_idx,
                        'confidence': 0.9,
                        'type': 'lab_value'
                    })

        # Post-process to remove duplicates and improve quality
        for entity_type in entities:
            entities[entity_type] = self._clean_extracted_entities(entities[entity_type])

        return entities

    def _clean_extracted_entities(self, entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Clean and deduplicate extracted entities"""
        if not entities:
            return []

        # Remove duplicates based on text content
        seen_texts = set()
        cleaned = []

        for entity in entities:
            text_key = entity['text'].lower().strip()
            if text_key not in seen_texts and len(text_key) > 1:
                seen_texts.add(text_key)
                cleaned.append(entity)

        # Sort by confidence
        cleaned.sort(key=lambda x: x['confidence'], reverse=True)

        return cleaned

    def extract_structured_prescription(self, text: str) -> Dict[str, Any]:
        """
        Extract structured prescription data with enhanced logic

        Args:
            text: OCR extracted text

        Returns:
            Structured prescription data
        """
        entities = self.extract_prescription_entities(text)

        # Structure the data into a more organized format
        structured_data = {
            'patient': {
                'name': self._extract_best_match(entities.get('Patient Information', []), 'patient_name'),
                'age': self._extract_age_from_entities(entities.get('Patient Information', [])),
                'gender': self._extract_gender_from_entities(entities.get('Patient Information', []))
            },
            'prescriber': {
                'name': self._extract_best_match(entities.get('Prescriber', []), 'doctor_name'),
                'registration': self._extract_registration_from_entities(entities.get('Prescriber', []))
            },
            'medications': self._structure_medications(entities.get('Medication', []), entities.get('Dosage', []), entities.get('Timing', [])),
            'dates': {
                'prescription_date': self._extract_prescription_date(entities.get('Dates', [])),
                'next_review': self._extract_next_review_date(entities.get('Dates', []))
            },
            'lab_values': entities.get('Lab Values', []),
            'raw_entities': entities
        }

        return structured_data

    def _extract_best_match(self, entities: List[Dict[str, Any]], match_type: str) -> str:
        """Extract the best match for a specific entity type"""
        if not entities:
            return ""

        # Return the highest confidence match
        best = max(entities, key=lambda x: x.get('confidence', 0))
        return best.get('name', best.get('value', best.get('text', '')))

    def _extract_age_from_entities(self, entities: List[Dict[str, Any]]) -> str:
        """Extract age from patient information entities"""
        for entity in entities:
            text = entity.get('text', '').upper()
            if 'YEAR' in text or 'AGE' in text:
                # Extract numeric value
                numbers = re.findall(r'\d+', text)
                if numbers:
                    return f"{numbers[0]} years"
        return ""

    def _extract_gender_from_entities(self, entities: List[Dict[str, Any]]) -> str:
        """Extract gender from patient information entities"""
        for entity in entities:
            text = entity.get('text', '').upper()
            if 'MALE' in text:
                return 'MALE' if 'FEMALE' not in text else 'MALE'
            elif 'FEMALE' in text:
                return 'FEMALE'
        return ""

    def _extract_registration_from_entities(self, entities: List[Dict[str, Any]]) -> str:
        """Extract registration number from prescriber entities"""
        for entity in entities:
            text = entity.get('text', '').upper()
            if 'REG' in text:
                numbers = re.findall(r'\d+', text)
                if numbers:
                    return numbers[0]
        return ""

    def _structure_medications(self, medications: List[Dict[str, Any]], dosages: List[Dict[str, Any]], timings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Structure medications with their associated dosages and timings"""
        structured_meds = []

        for med in medications:
            med_data = {
                'name': med.get('name', ''),
                'dosage': med.get('dosage', ''),
                'line': med.get('line', 0),
                'confidence': med.get('confidence', 0),
                'timing_instructions': []
            }

            # Find related dosages and timings from nearby lines
            med_line = med.get('line', 0)

            # Look for dosages within 2 lines
            for dosage in dosages:
                if abs(dosage.get('line', 0) - med_line) <= 2:
                    med_data['additional_dosage'] = dosage.get('text', '')
                    break

            # Look for timing instructions within 2 lines
            for timing in timings:
                if abs(timing.get('line', 0) - med_line) <= 2:
                    med_data['timing_instructions'].append(timing.get('instruction', ''))

            structured_meds.append(med_data)

        return structured_meds

    def _extract_prescription_date(self, date_entities: List[Dict[str, Any]]) -> str:
        """Extract the main prescription date"""
        for entity in date_entities:
            text = entity.get('text', '').upper()
            if 'NEXT' not in text and 'REVIEW' not in text:
                return entity.get('date', entity.get('text', ''))
        return ""

    def _extract_next_review_date(self, date_entities: List[Dict[str, Any]]) -> str:
        """Extract the next review date"""
        for entity in date_entities:
            text = entity.get('text', '').upper()
            if 'NEXT' in text or 'REVIEW' in text:
                return entity.get('date', entity.get('text', ''))
        return ""


# ---------------------------------------------------------------------------
# MedicalEntityExtractor -- advanced extractor using medspaCy / scispaCy
# ---------------------------------------------------------------------------

class MedicalEntityExtractor(EntityExtractor):
    """
    Advanced medical entity extraction system using medspaCy/scispaCy

    Inherits from EntityExtractor for basic regex-based extraction and adds
    comprehensive NER capabilities for healthcare documents with support for
    multiple medical models, entity linking, and context analysis.
    """

    def __init__(self,
                 model_name: str = "en_core_sci_sm",
                 confidence_threshold: float = 0.7,
                 enable_entity_linking: bool = True,
                 enable_context_analysis: bool = True,
                 enable_section_detection: bool = True,
                 custom_patterns_file: Optional[str] = None):
        """
        Initialize medical entity extractor

        Args:
            model_name: spaCy model name to use
            confidence_threshold: Minimum confidence for entity extraction
            enable_entity_linking: Enable linking to medical ontologies
            enable_context_analysis: Enable context and negation detection
            enable_section_detection: Enable document section detection
            custom_patterns_file: Path to custom entity patterns file
        """
        # Initialize the base EntityExtractor (loads regex patterns)
        super().__init__()

        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.enable_entity_linking = enable_entity_linking
        self.enable_context_analysis = enable_context_analysis
        self.enable_section_detection = enable_section_detection
        self._lock = threading.Lock()

        # Initialize models
        self.nlp = None
        self.matcher = None
        self.phrase_matcher = None
        self.sectionizer = None

        # Entity patterns and rules
        self.custom_patterns = {}
        self.target_rules = []
        self.context_rules = []

        # Medical terminologies
        self.medication_terms = set()
        self.condition_terms = set()
        self.procedure_terms = set()
        self.anatomy_terms = set()
        self.lab_terms = set()

        # Statistics tracking
        self.stats = {
            'documents_processed': 0,
            'entities_extracted': 0,
            'entities_linked': 0,
            'sections_detected': 0,
            'processing_time_total': 0.0,
            'by_entity_type': defaultdict(int),
            'by_section': defaultdict(int)
        }

        # Initialize components
        self._initialize_nlp_models()
        self._load_medical_terminologies()
        self._setup_custom_patterns(custom_patterns_file)
        self._configure_medspacy_components()

        logging.info(f"MedicalEntityExtractor initialized with {self.model_name}")

    def _initialize_nlp_models(self) -> None:
        """Initialize spaCy and related NLP models"""
        if not SPACY_AVAILABLE:
            logging.error("spaCy not available. Cannot initialize NLP models.")
            return

        try:
            # Try to load specified model
            model_priority = [
                self.model_name,
                "en_core_sci_md",
                "en_core_sci_sm",
                "en_core_web_md",
                "en_core_web_sm"
            ]

            for model in model_priority:
                try:
                    self.nlp = spacy.load(model)
                    self.model_name = model
                    logging.info(f"Loaded spaCy model: {model}")
                    break
                except OSError:
                    continue

            if not self.nlp:
                raise RuntimeError("No suitable spaCy model found")

            # Initialize matchers
            self.matcher = Matcher(self.nlp.vocab)
            self.phrase_matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")

        except Exception as e:
            logging.error(f"Failed to initialize NLP models: {e}")

    def _load_medical_terminologies(self) -> None:
        """Load medical terminologies and vocabularies"""
        # Default medical terms
        default_terms = {
            'medications': [
                'aspirin', 'ibuprofen', 'acetaminophen', 'lisinopril', 'metformin',
                'amlodipine', 'metoprolol', 'omeprazole', 'atorvastatin', 'albuterol',
                'hydrochlorothiazide', 'gabapentin', 'tramadol', 'warfarin', 'furosemide'
            ],
            'conditions': [
                'hypertension', 'diabetes', 'asthma', 'copd', 'pneumonia', 'angina',
                'myocardial infarction', 'heart failure', 'stroke', 'depression',
                'anxiety', 'obesity', 'arthritis', 'osteoporosis', 'hyperlipidemia'
            ],
            'procedures': [
                'echocardiogram', 'electrocardiogram', 'colonoscopy', 'endoscopy',
                'angioplasty', 'catheterization', 'biopsy', 'ultrasound', 'ct scan',
                'mri scan', 'x-ray', 'mammography', 'bronchoscopy', 'surgery'
            ],
            'anatomy': [
                'heart', 'lung', 'liver', 'kidney', 'brain', 'stomach', 'intestine',
                'bladder', 'pancreas', 'spleen', 'thyroid', 'prostate', 'uterus',
                'ovary', 'breast', 'skin', 'bone', 'muscle', 'nerve', 'blood'
            ],
            'lab_tests': [
                'glucose', 'hemoglobin', 'cholesterol', 'creatinine', 'sodium',
                'potassium', 'chloride', 'bun', 'albumin', 'protein', 'bilirubin',
                'ast', 'alt', 'alkaline phosphatase', 'tsh', 'free t4', 'psa'
            ]
        }

        # Convert to sets for faster lookup
        self.medication_terms = set(term.lower() for term in default_terms['medications'])
        self.condition_terms = set(term.lower() for term in default_terms['conditions'])
        self.procedure_terms = set(term.lower() for term in default_terms['procedures'])
        self.anatomy_terms = set(term.lower() for term in default_terms['anatomy'])
        self.lab_terms = set(term.lower() for term in default_terms['lab_tests'])

        logging.info(f"Loaded {sum(len(terms) for terms in [self.medication_terms, self.condition_terms, self.procedure_terms, self.anatomy_terms, self.lab_terms])} medical terms")

    def _setup_custom_patterns(self, patterns_file: Optional[str]) -> None:
        """Setup custom entity patterns"""
        # Default patterns
        default_patterns = {
            MedicalEntityType.MEDICATION: [
                [{"LOWER": {"IN": list(self.medication_terms)}}],
                [{"LOWER": {"REGEX": r".*mg$|.*ml$|.*mcg$"}}],  # Dosage patterns
            ],
            MedicalEntityType.CONDITION: [
                [{"LOWER": {"IN": list(self.condition_terms)}}],
                [{"LOWER": {"REGEX": r".*itis$|.*osis$|.*pathy$"}}],  # Disease suffixes
            ],
            MedicalEntityType.PROCEDURE: [
                [{"LOWER": {"IN": list(self.procedure_terms)}}],
                [{"LOWER": {"REGEX": r".*scopy$|.*graphy$|.*tomy$"}}],  # Procedure suffixes
            ],
            MedicalEntityType.LAB_VALUE: [
                [{"LIKE_NUM": True}, {"LOWER": {"IN": ["mg/dl", "mmol/l", "u/l", "ng/ml"]}}],
                [{"LIKE_NUM": True}, {"TEXT": "/"}, {"LIKE_NUM": True}],  # Blood pressure pattern
            ],
            MedicalEntityType.DOSAGE: [
                [{"LIKE_NUM": True}, {"LOWER": {"IN": ["mg", "ml", "mcg", "units", "tablets"]}}],
                [{"LOWER": {"IN": ["one", "two", "three", "four", "five"]}}, {"LOWER": {"IN": ["tablet", "capsule"]}}],
            ],
            MedicalEntityType.FREQUENCY: [
                [{"LOWER": {"IN": ["daily", "twice", "three", "four"]}}, {"LOWER": "daily"}],
                [{"LOWER": {"IN": ["bid", "tid", "qid", "qd", "prn"]}}],
                [{"LOWER": "every"}, {"LIKE_NUM": True}, {"LOWER": {"IN": ["hours", "days", "weeks"]}}],
            ]
        }

        # Load custom patterns from file if provided
        if patterns_file and Path(patterns_file).exists():
            try:
                with open(patterns_file, 'r', encoding='utf-8') as f:
                    custom_patterns = json.load(f)
                    for entity_type, patterns in custom_patterns.items():
                        if entity_type in default_patterns:
                            default_patterns[entity_type].extend(patterns)
                        else:
                            default_patterns[entity_type] = patterns
                logging.info(f"Loaded custom patterns from {patterns_file}")
            except Exception as e:
                logging.error(f"Failed to load custom patterns: {e}")

        self.custom_patterns = default_patterns

        # Add patterns to matcher
        if self.matcher:
            for entity_type, patterns in self.custom_patterns.items():
                for i, pattern in enumerate(patterns):
                    pattern_name = f"{entity_type}_{i}"
                    self.matcher.add(pattern_name, [pattern])

    def _configure_medspacy_components(self) -> None:
        """Configure medspaCy components if available"""
        if not MEDSPACY_AVAILABLE or not self.nlp:
            logging.warning("medspaCy not available. Advanced medical NER features disabled.")
            return

        try:
            # Add medspaCy components to pipeline
            if self.enable_context_analysis:
                # Add context component for negation/uncertainty detection
                context = self.nlp.add_pipe("medspacy_context")

                # Add custom context rules
                custom_context_rules = [
                    ConTextRule("no evidence of", "NEGATED_EXISTENCE"),
                    ConTextRule("denies", "NEGATED_EXISTENCE"),
                    ConTextRule("rule out", "POSSIBLE_EXISTENCE"),
                    ConTextRule("possible", "POSSIBLE_EXISTENCE"),
                    ConTextRule("family history of", "FAMILY"),
                    ConTextRule("mother has", "FAMILY"),
                    ConTextRule("father has", "FAMILY"),
                ]

                context.add(custom_context_rules)

            if self.enable_section_detection:
                # Add section detection
                self.sectionizer = self.nlp.add_pipe("medspacy_sectionizer")

                # Define section patterns
                section_patterns = [
                    {"section_title": "chief complaint", "pattern": "chief complaint"},
                    {"section_title": "history of present illness", "pattern": "history of present illness"},
                    {"section_title": "past medical history", "pattern": "past medical history"},
                    {"section_title": "medications", "pattern": "medications"},
                    {"section_title": "allergies", "pattern": "allergies"},
                    {"section_title": "social history", "pattern": "social history"},
                    {"section_title": "family history", "pattern": "family history"},
                    {"section_title": "review of systems", "pattern": "review of systems"},
                    {"section_title": "physical exam", "pattern": "physical exam"},
                    {"section_title": "assessment and plan", "pattern": "assessment and plan"},
                    {"section_title": "lab results", "pattern": "laboratory results"},
                    {"section_title": "imaging", "pattern": "imaging"},
                ]

                self.sectionizer.add(section_patterns)

            # Add target matcher for custom entities
            target_matcher = self.nlp.add_pipe("medspacy_target_matcher")

            # Create target rules from terminologies
            target_rules = []
            for term in self.medication_terms:
                target_rules.append(TargetRule(term, MedicalEntityType.MEDICATION))
            for term in self.condition_terms:
                target_rules.append(TargetRule(term, MedicalEntityType.CONDITION))
            for term in self.procedure_terms:
                target_rules.append(TargetRule(term, MedicalEntityType.PROCEDURE))

            target_matcher.add(target_rules)
            self.target_rules = target_rules

            logging.info("medspaCy components configured successfully")

        except Exception as e:
            logging.error(f"Failed to configure medspaCy components: {e}")

    def extract_entities(self, text: str,
                        document_type: str = "clinical_note") -> EntityExtractionResult:
        """
        Extract medical entities from text

        Args:
            text: Input text to process
            document_type: Type of medical document

        Returns:
            EntityExtractionResult with extracted entities and metadata
        """
        start_time = datetime.now()

        if not text or not text.strip():
            return EntityExtractionResult(
                text=text,
                entities=[],
                sections={},
                processing_time=0.0,
                model_used=self.model_name,
                confidence_threshold=self.confidence_threshold
            )

        try:
            # Process text with spaCy
            doc = self.nlp(text)

            # Extract entities from different sources
            entities = []

            # Get entities from named entity recognition
            entities.extend(self._extract_ner_entities(doc))

            # Get entities from custom patterns
            entities.extend(self._extract_pattern_entities_spacy(doc))

            # Get entities from medspaCy components
            if MEDSPACY_AVAILABLE:
                entities.extend(self._extract_medspacy_entities(doc))

            # Remove duplicates and overlapping entities
            entities = self._resolve_entity_conflicts(entities)

            # Filter by confidence threshold
            entities = [e for e in entities if e.confidence >= self.confidence_threshold]

            # Extract sections
            sections = self._extract_sections(doc, entities)

            # Update statistics
            self.stats['documents_processed'] += 1
            self.stats['entities_extracted'] += len(entities)
            self.stats['sections_detected'] += len(sections)

            for entity in entities:
                self.stats['by_entity_type'][entity.label] += 1
                if entity.section:
                    self.stats['by_section'][entity.section] += 1

        except Exception as e:
            logging.error(f"Error in entity extraction: {e}")
            entities = []
            sections = {}

        processing_time = (datetime.now() - start_time).total_seconds()
        self.stats['processing_time_total'] += processing_time

        return EntityExtractionResult(
            text=text,
            entities=entities,
            sections=sections,
            processing_time=processing_time,
            model_used=self.model_name,
            confidence_threshold=self.confidence_threshold,
            metadata={
                'document_type': document_type,
                'total_entities': len(entities),
                'total_sections': len(sections)
            }
        )

    def _extract_ner_entities(self, doc: Doc) -> List[MedicalEntity]:
        """Extract entities using spaCy's built-in NER"""
        entities = []

        for ent in doc.ents:
            # Map spaCy labels to our entity types
            entity_type = self._map_spacy_label_to_entity_type(ent.label_)

            # Determine confidence (simplified approach)
            confidence = 0.8  # Default confidence for NER entities

            # Create entity span
            span = EntitySpan(start=ent.start_char, end=ent.end_char, text=ent.text)

            entity = MedicalEntity(
                text=ent.text,
                label=entity_type,
                span=span,
                confidence=confidence,
                semantic_type=self._get_semantic_type(entity_type),
                attributes={'spacy_label': ent.label_}
            )

            entities.append(entity)

        return entities

    def _extract_pattern_entities_spacy(self, doc: Doc) -> List[MedicalEntity]:
        """Extract entities using custom spaCy patterns"""
        entities = []

        if not self.matcher:
            return entities

        matches = self.matcher(doc)

        for match_id, start, end in matches:
            # Get pattern name and entity type
            pattern_name = self.nlp.vocab.strings[match_id]
            entity_type = pattern_name.split('_')[0]

            # Get matched span
            span_obj = doc[start:end]
            span = EntitySpan(
                start=span_obj.start_char,
                end=span_obj.end_char,
                text=span_obj.text
            )

            # Calculate confidence based on pattern specificity
            confidence = self._calculate_pattern_confidence(pattern_name, span_obj.text)

            entity = MedicalEntity(
                text=span_obj.text,
                label=entity_type,
                span=span,
                confidence=confidence,
                semantic_type=self._get_semantic_type(entity_type),
                attributes={'pattern_match': pattern_name}
            )

            entities.append(entity)

        return entities

    def _extract_medspacy_entities(self, doc: Doc) -> List[MedicalEntity]:
        """Extract entities using medspaCy components"""
        entities = []

        # Process target entities
        for ent in doc.ents:
            if hasattr(ent, 'label_') and ent.label_ in [
                MedicalEntityType.MEDICATION, MedicalEntityType.CONDITION, MedicalEntityType.PROCEDURE
            ]:
                # Check for context modifiers
                negated = hasattr(ent, 'context') and any(
                    ctx.category == 'NEGATED_EXISTENCE' for ctx in ent.context
                ) if hasattr(ent, 'context') else False

                uncertain = hasattr(ent, 'context') and any(
                    ctx.category == 'POSSIBLE_EXISTENCE' for ctx in ent.context
                ) if hasattr(ent, 'context') else False

                # Get section information
                section = None
                if hasattr(ent, 'section'):
                    section = ent.section.title if ent.section else None

                span = EntitySpan(start=ent.start_char, end=ent.end_char, text=ent.text)

                entity = MedicalEntity(
                    text=ent.text,
                    label=ent.label_,
                    span=span,
                    confidence=0.9,  # High confidence for medspaCy entities
                    semantic_type=self._get_semantic_type(ent.label_),
                    negated=negated,
                    uncertain=uncertain,
                    section=section,
                    attributes={'medspacy_entity': True}
                )

                entities.append(entity)

        return entities

    def _map_spacy_label_to_entity_type(self, spacy_label: str) -> str:
        """Map spaCy entity labels to our entity types"""
        label_mapping = {
            'PERSON': MedicalEntityType.HEALTHCARE_PROVIDER,
            'DATE': MedicalEntityType.DATE,
            'TIME': MedicalEntityType.TIME,
            'MONEY': MedicalEntityType.INSURANCE,
            'ORG': MedicalEntityType.HEALTHCARE_PROVIDER,
            'QUANTITY': MedicalEntityType.LAB_VALUE,
            'CARDINAL': MedicalEntityType.DOSAGE,
            'ORDINAL': MedicalEntityType.AGE,
            # Medical labels (if using medical models)
            'DISEASE': MedicalEntityType.CONDITION,
            'MEDICATION': MedicalEntityType.MEDICATION,
            'SYMPTOM': MedicalEntityType.SYMPTOM,
            'ANATOMY': MedicalEntityType.ANATOMY,
            'PROCEDURE': MedicalEntityType.PROCEDURE,
        }

        return label_mapping.get(spacy_label, MedicalEntityType.CONDITION)

    def _get_semantic_type(self, entity_type: str) -> str:
        """Get UMLS semantic type for entity type"""
        semantic_mapping = {
            MedicalEntityType.MEDICATION: SemanticType.CLINICAL_DRUG,
            MedicalEntityType.CONDITION: SemanticType.DISEASE_SYNDROME,
            MedicalEntityType.PROCEDURE: SemanticType.THERAPEUTIC_PROCEDURE,
            MedicalEntityType.LAB_TEST: SemanticType.LABORATORY_PROCEDURE,
            MedicalEntityType.ANATOMY: SemanticType.ANATOMICAL_STRUCTURE,
            MedicalEntityType.SYMPTOM: SemanticType.SIGN_SYMPTOM,
        }

        return semantic_mapping.get(entity_type, "T184")  # Default to sign/symptom

    def _calculate_pattern_confidence(self, pattern_name: str, text: str) -> float:
        """Calculate confidence for pattern-matched entities"""
        base_confidence = 0.7

        # Boost confidence for exact matches with known terms
        text_lower = text.lower()
        if (text_lower in self.medication_terms or
            text_lower in self.condition_terms or
            text_lower in self.procedure_terms):
            base_confidence += 0.2

        # Boost confidence for longer, more specific terms
        if len(text.split()) > 1:
            base_confidence += 0.1

        return min(1.0, base_confidence)

    def _resolve_entity_conflicts(self, entities: List[MedicalEntity]) -> List[MedicalEntity]:
        """Resolve overlapping and conflicting entities"""
        if not entities:
            return entities

        # Sort by span start position
        entities.sort(key=lambda e: e.span.start)

        # Remove exact duplicates
        unique_entities = []
        seen_spans = set()

        for entity in entities:
            span_key = (entity.span.start, entity.span.end, entity.text)
            if span_key not in seen_spans:
                unique_entities.append(entity)
                seen_spans.add(span_key)

        # Resolve overlapping entities by keeping highest confidence
        resolved_entities = []

        for entity in unique_entities:
            # Check for overlaps with already resolved entities
            conflicts = [
                e for e in resolved_entities
                if entity.span.overlaps(e.span)
            ]

            if not conflicts:
                resolved_entities.append(entity)
            else:
                # Keep entity with highest confidence
                max_confidence_entity = max(
                    conflicts + [entity],
                    key=lambda e: e.confidence
                )

                # Remove lower confidence entities
                resolved_entities = [
                    e for e in resolved_entities
                    if not entity.span.overlaps(e.span) or e == max_confidence_entity
                ]

                if max_confidence_entity == entity:
                    resolved_entities.append(entity)

        return resolved_entities

    def _extract_sections(self, doc: Doc, entities: List[MedicalEntity]) -> Dict[str, List[MedicalEntity]]:
        """Extract document sections and assign entities to sections"""
        sections = defaultdict(list)

        if not self.enable_section_detection:
            # Put all entities in general section
            sections['general'] = entities
            return dict(sections)

        # If using medspaCy sectionizer
        if hasattr(doc, 'sections') and doc.sections:
            for entity in entities:
                # Find which section the entity belongs to
                assigned = False
                for section in doc.sections:
                    if (section.start_char <= entity.span.start and
                        entity.span.end <= section.end_char):
                        entity.section = section.title
                        sections[section.title].append(entity)
                        assigned = True
                        break

                if not assigned:
                    sections['general'].append(entity)
        else:
            # Basic section detection using patterns
            text = doc.text.lower()
            section_patterns = {
                SectionType.CHIEF_COMPLAINT: r'chief complaint|cc:|presenting complaint',
                SectionType.MEDICATIONS: r'medications|drugs|prescriptions',
                SectionType.ALLERGIES: r'allergies|adverse reactions',
                SectionType.PAST_MEDICAL_HISTORY: r'past medical history|pmh|history',
                SectionType.ASSESSMENT_PLAN: r'assessment|plan|impression'
            }

            # Find section boundaries
            section_boundaries = {}
            for section_type, pattern in section_patterns.items():
                match = re.search(pattern, text)
                if match:
                    section_boundaries[section_type] = match.start()

            # Assign entities to sections
            for entity in entities:
                best_section = 'general'
                best_distance = float('inf')

                for section_type, start_pos in section_boundaries.items():
                    if entity.span.start >= start_pos:
                        distance = entity.span.start - start_pos
                        if distance < best_distance:
                            best_distance = distance
                            best_section = section_type

                entity.section = best_section
                sections[best_section].append(entity)

        return dict(sections)

    def visualize_entities(self, result: EntityExtractionResult,
                          output_format: str = "html") -> str:
        """
        Visualize extracted entities

        Args:
            result: Entity extraction result
            output_format: Output format ('html', 'json', 'text')

        Returns:
            Visualization string in requested format
        """
        if output_format == "html" and SPACY_AVAILABLE:
            try:
                doc = self.nlp(result.text)

                # Create visualization data
                ents = []
                for entity in result.entities:
                    ents.append({
                        'start': entity.span.start,
                        'end': entity.span.end,
                        'label': entity.label
                    })

                # Generate HTML visualization
                html = displacy.render({
                    'text': result.text,
                    'ents': ents,
                    'title': 'Medical Entities'
                }, style='ent', manual=True)

                return html

            except Exception as e:
                logging.error(f"Error creating HTML visualization: {e}")

        elif output_format == "json":
            return json.dumps([{
                'text': entity.text,
                'label': entity.label,
                'start': entity.span.start,
                'end': entity.span.end,
                'confidence': entity.confidence,
                'section': entity.section
            } for entity in result.entities], indent=2)

        # Text format (default)
        lines = []
        lines.append("=== EXTRACTED MEDICAL ENTITIES ===\n")

        for entity in result.entities:
            lines.append(f"'{entity.text}' -> {entity.label}")
            lines.append(f"  Position: {entity.span.start}-{entity.span.end}")
            lines.append(f"  Confidence: {entity.confidence:.2f}")
            if entity.section:
                lines.append(f"  Section: {entity.section}")
            if entity.negated:
                lines.append(f"  Status: NEGATED")
            if entity.uncertain:
                lines.append(f"  Status: UNCERTAIN")
            lines.append("")

        return "\n".join(lines)

    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive extraction statistics"""
        stats = self.stats.copy()

        if stats['documents_processed'] > 0:
            stats['avg_entities_per_doc'] = stats['entities_extracted'] / stats['documents_processed']
            stats['avg_processing_time'] = stats['processing_time_total'] / stats['documents_processed']
            stats['avg_sections_per_doc'] = stats['sections_detected'] / stats['documents_processed']

        stats['model_name'] = self.model_name
        stats['confidence_threshold'] = self.confidence_threshold
        stats['medspacy_available'] = MEDSPACY_AVAILABLE
        stats['scispacy_available'] = SCISPACY_AVAILABLE

        return stats


def test_medical_entity_extractor():
    """Test the medical entity extractor with sample medical text"""
    print("=== Medical Entity Extractor Test ===\n")

    # Check availability of required libraries
    print("Library Status:")
    print(f"spaCy: {'available' if SPACY_AVAILABLE else 'not available'}")
    print(f"medspaCy: {'available' if MEDSPACY_AVAILABLE else 'not available'}")
    print(f"scispaCy: {'available' if SCISPACY_AVAILABLE else 'not available'}")
    print()

    if not SPACY_AVAILABLE:
        print("WARNING: spaCy not available. Install with: pip install spacy")
        print("WARNING: Also install medical models: python -m spacy download en_core_web_sm")
        return

    # Initialize extractor
    try:
        extractor = MedicalEntityExtractor(
            model_name="en_core_web_sm",  # Use basic model for testing
            confidence_threshold=0.6
        )
    except Exception as e:
        print(f"Failed to initialize extractor: {e}")
        return

    # Test cases
    test_cases = [
        {
            'text': """
            Chief Complaint: Patient presents with chest pain and shortness of breath.

            Past Medical History: Hypertension, diabetes mellitus type 2, hyperlipidemia.

            Medications: Lisinopril 10mg daily, Metformin 500mg twice daily, Atorvastatin 20mg at bedtime.

            Physical Exam: Blood pressure 140/90, heart rate 85 bpm, temperature 98.6F.

            Lab Results: Glucose 180 mg/dL (elevated), Hemoglobin 12.5 g/dL (normal), Cholesterol 220 mg/dL (high).

            Assessment: Acute coronary syndrome, uncontrolled diabetes, hypertension.

            Plan: Start aspirin 81mg daily, increase Lisinopril to 20mg daily, cardiology consultation.
            """,
            'document_type': 'clinical_note'
        },
        {
            'text': """
            Patient denies chest pain but has possible myocardial infarction based on EKG changes.
            No history of diabetes. Family history of heart disease.
            """,
            'document_type': 'progress_note'
        }
    ]

    for i, test_case in enumerate(test_cases, 1):
        print(f"=== Test Case {i}: {test_case['document_type']} ===")
        print(f"Text length: {len(test_case['text'])} characters")
        print()

        try:
            # Extract entities
            result = extractor.extract_entities(
                test_case['text'],
                test_case['document_type']
            )

            print(f"Processing time: {result.processing_time:.3f} seconds")
            print(f"Total entities: {len(result.entities)}")
            print(f"Sections detected: {len(result.sections)}")
            print()

            # Display entities by type
            entity_types = {}
            for entity in result.entities:
                if entity.label not in entity_types:
                    entity_types[entity.label] = []
                entity_types[entity.label].append(entity)

            print("Entities by type:")
            for entity_type, entities in entity_types.items():
                print(f"  {entity_type}: {len(entities)} entities")
                for entity in entities[:3]:  # Show first 3
                    status_flags = []
                    if entity.negated:
                        status_flags.append("NEGATED")
                    if entity.uncertain:
                        status_flags.append("UNCERTAIN")
                    status_str = f" ({', '.join(status_flags)})" if status_flags else ""

                    print(f"    - '{entity.text}' (conf: {entity.confidence:.2f}){status_str}")
                if len(entities) > 3:
                    print(f"    ... and {len(entities) - 3} more")
                print()

            # Display sections
            if result.sections:
                print("Entities by section:")
                for section_name, section_entities in result.sections.items():
                    if section_entities:
                        print(f"  {section_name}: {len(section_entities)} entities")
                        for entity in section_entities[:2]:  # Show first 2
                            print(f"    - '{entity.text}' ({entity.label})")
                        if len(section_entities) > 2:
                            print(f"    ... and {len(section_entities) - 2} more")
                print()

            # Test visualization
            print("Text visualization:")
            text_viz = extractor.visualize_entities(result, "text")
            print(text_viz[:500] + "..." if len(text_viz) > 500 else text_viz)

        except Exception as e:
            print(f"Error processing test case: {e}")

        print("-" * 80)

    # Display overall statistics
    print("\n=== Extraction Statistics ===")
    stats = extractor.get_statistics()
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value}")
        else:
            print(f"{key}: {value}")

    print(f"\nTest completed. Processed {len(test_cases)} test cases.")


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # Run tests
    test_medical_entity_extractor()
