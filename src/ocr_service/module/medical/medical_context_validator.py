"""
Medical Context Validator for OCR Results
Validates extracted text against medical knowledge bases and clinical patterns
"""

import re
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any, Union
from collections import defaultdict
import math

from ..document_profiler.master_profiler import DocumentProfile


@dataclass
class ValidationIssue:
    """Individual validation issue found in the text"""
    issue_type: str  # 'spelling', 'format', 'medical_term', 'dosage', 'consistency'
    severity: str  # 'critical', 'major', 'minor', 'warning'
    location: Tuple[int, int]  # (start_pos, end_pos) in text
    original_text: str
    suggested_correction: Optional[str]
    confidence: float
    description: str
    medical_context: Optional[str] = None


@dataclass
class ValidationSuggestion:
    """Suggestion for improving OCR results"""
    suggestion_type: str  # 'preprocessing', 'engine_config', 'medical_lookup'
    description: str
    expected_improvement: float
    implementation_difficulty: str  # 'easy', 'medium', 'hard'


@dataclass
class ValidationResult:
    """Complete validation result for OCR output"""
    is_valid: bool
    confidence: float
    overall_score: float
    issues: List[ValidationIssue]
    suggestions: List[ValidationSuggestion]
    medical_entities: Dict[str, List[str]]
    corrected_text: Optional[str] = None
    validation_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MedicalEntity:
    """Medical entity with validation information"""
    entity_type: str  # 'medication', 'dosage', 'frequency', 'route', 'diagnosis', etc.
    text: str
    normalized_form: str
    confidence: float
    source_database: str  # 'rxnorm', 'snomed', 'icd10', 'custom'
    alternatives: List[str] = field(default_factory=list)


class MedicalKnowledgeBase:
    """Medical knowledge base for validation"""
    
    def __init__(self, data_dir: Optional[str] = None):
        """Initialize medical knowledge base"""
        self.data_dir = Path(data_dir) if data_dir else Path("medical_data")
        self.data_dir.mkdir(exist_ok=True, parents=True)
        
        # Medical dictionaries
        self.medications: Set[str] = set()
        self.generic_names: Dict[str, str] = {}  # brand -> generic mapping
        self.dosage_units: Set[str] = set()
        self.frequencies: Set[str] = set()
        self.routes: Set[str] = set()
        self.diagnoses: Set[str] = set()
        self.medical_abbreviations: Dict[str, str] = {}
        self.contraindications: Dict[str, List[str]] = {}
        
        # Pattern dictionaries for OCR error correction
        self.common_ocr_errors: Dict[str, str] = {}
        self.medical_spell_corrections: Dict[str, str] = {}
        
        # Load knowledge bases
        self._load_knowledge_bases()
        
        # Setup logging
        self.logger = logging.getLogger("MedicalKnowledgeBase")

    def _load_knowledge_bases(self):
        """Load medical knowledge bases from files"""
        try:
            # Load medications (simplified - in real implementation would use RxNorm)
            self._load_medications()
            self._load_dosage_units()
            self._load_frequencies()
            self._load_routes()
            self._load_diagnoses()
            self._load_abbreviations()
            self._load_ocr_corrections()
            
        except Exception as e:
            self.logger.error(f"Failed to load knowledge bases: {e}")

    def _load_medications(self):
        """Load medication names and mappings"""
        # Common medications (in real implementation, load from RxNorm database)
        medications = [
            'paracetamol', 'ibuprofen', 'aspirin', 'metformin', 'amlodipine',
            'atorvastatin', 'omeprazole', 'losartan', 'metoprolol', 'lisinopril',
            'simvastatin', 'clopidogrel', 'warfarin', 'furosemide', 'digoxin',
            'insulin', 'amoxicillin', 'azithromycin', 'ciprofloxacin', 'doxycycline',
            'prednisone', 'gabapentin', 'tramadol', 'morphine', 'codeine',
            'acetaminophen', 'tylenol', 'advil', 'motrin', 'glucophage',
            'norvasc', 'lipitor', 'prilosec', 'cozaar', 'lopressor',
            'zestril', 'prinivil', 'zocor', 'plavix', 'coumadin',
            'lasix', 'lanoxin', 'humulin', 'novolog', 'lantus'
        ]
        
        self.medications.update(med.lower() for med in medications)
        
        # Brand to generic mappings
        brand_generic_mapping = {
            'tylenol': 'acetaminophen',
            'advil': 'ibuprofen',
            'motrin': 'ibuprofen',
            'glucophage': 'metformin',
            'norvasc': 'amlodipine',
            'lipitor': 'atorvastatin',
            'prilosec': 'omeprazole',
            'cozaar': 'losartan',
            'lopressor': 'metoprolol',
            'zestril': 'lisinopril',
            'prinivil': 'lisinopril',
            'zocor': 'simvastatin',
            'plavix': 'clopidogrel',
            'coumadin': 'warfarin',
            'lasix': 'furosemide',
            'lanoxin': 'digoxin'
        }
        
        self.generic_names.update(brand_generic_mapping)

    def _load_dosage_units(self):
        """Load valid dosage units"""
        units = [
            'mg', 'g', 'kg', 'mcg', 'μg', 'ml', 'l', 'cc',
            'iu', 'units', 'tablet', 'tablets', 'capsule', 'capsules',
            'drops', 'teaspoon', 'tablespoon', 'mg/kg', 'mg/ml',
            'percentage', '%', 'ppm', 'mmol', 'mEq'
        ]
        self.dosage_units.update(unit.lower() for unit in units)

    def _load_frequencies(self):
        """Load valid frequency patterns"""
        frequencies = [
            'once daily', 'twice daily', 'three times daily', 'four times daily',
            'bid', 'tid', 'qid', 'od', 'bd', 'tds', 'qds',
            'every 4 hours', 'every 6 hours', 'every 8 hours', 'every 12 hours',
            'q4h', 'q6h', 'q8h', 'q12h', 'qam', 'qpm', 'qhs',
            'as needed', 'prn', 'when required', 'sos',
            'before meals', 'after meals', 'with food', 'on empty stomach',
            'ac', 'pc', 'hs', 'stat', 'immediately'
        ]
        self.frequencies.update(freq.lower() for freq in frequencies)

    def _load_routes(self):
        """Load valid administration routes"""
        routes = [
            'oral', 'po', 'sublingual', 'sl', 'buccal',
            'intravenous', 'iv', 'intramuscular', 'im', 'subcutaneous', 'sc', 'sq',
            'topical', 'transdermal', 'inhalation', 'inhaled', 'nebulized',
            'rectal', 'pr', 'vaginal', 'pv', 'nasal', 'ophthalmic', 'otic',
            'intrathecal', 'epidural', 'intraperitoneal', 'ip',
            'by mouth', 'by injection', 'apply to skin', 'into eye', 'into ear'
        ]
        self.routes.update(route.lower() for route in routes)

    def _load_diagnoses(self):
        """Load common diagnoses and conditions"""
        diagnoses = [
            'hypertension', 'diabetes', 'asthma', 'copd', 'pneumonia',
            'heart failure', 'myocardial infarction', 'stroke', 'angina',
            'atrial fibrillation', 'depression', 'anxiety', 'migraine',
            'arthritis', 'osteoporosis', 'hyperlipidemia', 'obesity',
            'chronic kidney disease', 'liver disease', 'thyroid disorder',
            'epilepsy', 'parkinson disease', 'alzheimer disease',
            'cancer', 'infection', 'allergy', 'anemia', 'blood pressure',
            'chest pain', 'shortness of breath', 'fever', 'pain'
        ]
        self.diagnoses.update(diag.lower() for diag in diagnoses)

    def _load_abbreviations(self):
        """Load medical abbreviations"""
        abbreviations = {
            'bp': 'blood pressure',
            'hr': 'heart rate',
            'rr': 'respiratory rate',
            'temp': 'temperature',
            'wt': 'weight',
            'ht': 'height',
            'bmi': 'body mass index',
            'bs': 'blood sugar',
            'hba1c': 'hemoglobin a1c',
            'ldl': 'low density lipoprotein',
            'hdl': 'high density lipoprotein',
            'tsh': 'thyroid stimulating hormone',
            'pt': 'patient',
            'dx': 'diagnosis',
            'tx': 'treatment',
            'rx': 'prescription',
            'hx': 'history',
            'sx': 'symptoms',
            'fhx': 'family history',
            'pmh': 'past medical history',
            'nkda': 'no known drug allergies',
            'nkfa': 'no known food allergies'
        }
        self.medical_abbreviations.update(abbreviations)

    def _load_ocr_corrections(self):
        """Load common OCR errors and corrections"""
        ocr_corrections = {
            # Common OCR character confusions
            '0': 'o',  # Zero to letter O
            'o': '0',  # Letter O to zero
            '1': 'l',  # One to letter l
            'l': '1',  # Letter l to one
            '5': 's',  # Five to letter s
            's': '5',  # Letter s to five
            '8': 'b',  # Eight to letter b
            'b': '8',  # Letter b to eight
            'cl': 'd',  # cl to d
            'rn': 'm',  # rn to m
            'vv': 'w',  # vv to w
            
            # Medical-specific corrections
            'rnl': 'ml',  # Common confusion
            'rng': 'mg',  # Common confusion
            'rnc9': 'mcg',  # Common confusion
            'acetarninophen': 'acetaminophen',
            'ibuprolen': 'ibuprofen',
            'rnetforrnin': 'metformin',
            'arnlodipine': 'amlodipine'
        }
        
        self.common_ocr_errors.update(ocr_corrections)
        
        # Medical spell corrections
        spell_corrections = {
            'panadol': 'paracetamol',
            'paracetmol': 'paracetamol',
            'ibuprofin': 'ibuprofen',
            'aspirine': 'aspirin',
            'metforrnin': 'metformin',
            'amlodapine': 'amlodipine',
            'atorvastatm': 'atorvastatin',
            'orneprazole': 'omeprazole',
            'losarthan': 'losartan',
            'rnetoprolol': 'metoprolol'
        }
        
        self.medical_spell_corrections.update(spell_corrections)


class MedicalContextValidator:
    """
    Medical context validator for OCR results
    Validates extracted text against medical knowledge and patterns
    """
    
    def __init__(self, knowledge_base: Optional[MedicalKnowledgeBase] = None):
        """Initialize medical context validator"""
        self.knowledge_base = knowledge_base or MedicalKnowledgeBase()
        
        # Validation thresholds
        self.min_confidence_threshold = 0.6
        self.critical_error_threshold = 0.3
        self.major_error_threshold = 0.5
        
        # Regex patterns for medical validation
        self._compile_medical_patterns()
        
        # Setup logging
        self.logger = logging.getLogger("MedicalContextValidator")
        self.logger.setLevel(logging.INFO)

    def _compile_medical_patterns(self):
        """Compile regex patterns for medical text validation"""
        
        # Dosage patterns
        self.dosage_pattern = re.compile(
            r'(\d+(?:\.\d+)?)\s*([a-zA-Z/]+)',
            re.IGNORECASE
        )
        
        # Frequency patterns
        self.frequency_pattern = re.compile(
            r'\b(once|twice|three\s+times|four\s+times|daily|bid|tid|qid|od|bd|tds|qds|q\d+h|prn|sos)\b',
            re.IGNORECASE
        )
        
        # Route patterns
        self.route_pattern = re.compile(
            r'\b(oral|po|iv|im|sc|sq|topical|inhaled|by\s+mouth|by\s+injection)\b',
            re.IGNORECASE
        )
        
        # Date patterns
        self.date_pattern = re.compile(
            r'\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{1,2}\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+\d{2,4})\b',
            re.IGNORECASE
        )
        
        # Time patterns
        self.time_pattern = re.compile(
            r'\b(\d{1,2}:\d{2}(?:\s*[ap]m)?)\b',
            re.IGNORECASE
        )
        
        # Vital signs patterns
        self.vitals_pattern = re.compile(
            r'\b(bp|blood\s+pressure)\s*:?\s*(\d{2,3}\/\d{2,3})|'
            r'\b(hr|heart\s+rate)\s*:?\s*(\d{2,3})|'
            r'\b(temp|temperature)\s*:?\s*(\d{2,3}(?:\.\d)?)',
            re.IGNORECASE
        )

    def validate_text(
        self,
        text: str,
        document_profile: Optional[DocumentProfile] = None,
        expected_content_type: str = 'prescription'
    ) -> ValidationResult:
        """
        Validate OCR extracted text for medical accuracy
        
        Args:
            text: OCR extracted text to validate
            document_profile: Profile of the source document
            expected_content_type: Expected type of medical content
            
        Returns:
            Comprehensive validation result
        """
        start_time = datetime.now()
        
        try:
            # Initialize validation result
            issues = []
            suggestions = []
            medical_entities = defaultdict(list)
            
            # Validate text is not empty or too short
            if not text or len(text.strip()) < 10:
                issues.append(ValidationIssue(
                    issue_type='content',
                    severity='critical',
                    location=(0, len(text)),
                    original_text=text,
                    suggested_correction=None,
                    confidence=1.0,
                    description='Text too short or empty for medical content'
                ))
            
            if text and len(text.strip()) >= 10:
                # Extract and validate medical entities
                self._extract_medical_entities(text, medical_entities)
                
                # Validate medications
                med_issues = self._validate_medications(text, medical_entities)
                issues.extend(med_issues)
                
                # Validate dosages
                dosage_issues = self._validate_dosages(text)
                issues.extend(dosage_issues)
                
                # Validate frequencies
                freq_issues = self._validate_frequencies(text)
                issues.extend(freq_issues)
                
                # Validate routes
                route_issues = self._validate_routes(text)
                issues.extend(route_issues)
                
                # Validate medical abbreviations
                abbrev_issues = self._validate_abbreviations(text)
                issues.extend(abbrev_issues)
                
                # Validate formatting and structure
                format_issues = self._validate_formatting(text, expected_content_type)
                issues.extend(format_issues)
                
                # Check for OCR-specific errors
                ocr_issues = self._detect_ocr_errors(text)
                issues.extend(ocr_issues)
                
                # Generate improvement suggestions
                suggestions = self._generate_suggestions(issues, document_profile, text)
            
            # Calculate overall validation metrics
            validation_metrics = self._calculate_validation_metrics(issues, text)
            
            # Generate corrected text if possible
            corrected_text = self._generate_corrected_text(text, issues) if text else None
            
            # Create validation result
            result = ValidationResult(
                is_valid=validation_metrics['is_valid'],
                confidence=validation_metrics['confidence'],
                overall_score=validation_metrics['overall_score'],
                issues=issues,
                suggestions=suggestions,
                medical_entities=dict(medical_entities),
                corrected_text=corrected_text,
                validation_time=(datetime.now() - start_time).total_seconds(),
                metadata={
                    'total_issues': len(issues),
                    'critical_issues': len([i for i in issues if i.severity == 'critical']),
                    'major_issues': len([i for i in issues if i.severity == 'major']),
                    'minor_issues': len([i for i in issues if i.severity == 'minor']),
                    'entities_found': sum(len(entities) for entities in medical_entities.values()),
                    'expected_content_type': expected_content_type
                }
            )
            
            self.logger.info(f"Validation completed: valid={result.is_valid}, "
                           f"confidence={result.confidence:.3f}, "
                           f"issues={len(issues)}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Validation failed: {str(e)}")
            
            # Return failed validation result
            return ValidationResult(
                is_valid=False,
                confidence=0.0,
                overall_score=0.0,
                issues=[ValidationIssue(
                    issue_type='validation_error',
                    severity='critical',
                    location=(0, len(text) if text else 0),
                    original_text=text or '',
                    suggested_correction=None,
                    confidence=1.0,
                    description=f'Validation process failed: {str(e)}'
                )],
                suggestions=[],
                medical_entities={},
                validation_time=(datetime.now() - start_time).total_seconds()
            )

    def _extract_medical_entities(self, text: str, entities: Dict[str, List[str]]):
        """Extract medical entities from text"""
        
        # Extract medications
        words = re.findall(r'\b\w+\b', text.lower())
        for word in words:
            if word in self.knowledge_base.medications:
                entities['medications'].append(word)
            elif word in self.knowledge_base.generic_names:
                entities['medications'].append(self.knowledge_base.generic_names[word])
        
        # Extract dosages
        dosage_matches = self.dosage_pattern.findall(text)
        for amount, unit in dosage_matches:
            if unit.lower() in self.knowledge_base.dosage_units:
                entities['dosages'].append(f"{amount} {unit}")
        
        # Extract frequencies
        freq_matches = self.frequency_pattern.findall(text)
        entities['frequencies'].extend(freq_matches)
        
        # Extract routes
        route_matches = self.route_pattern.findall(text)
        entities['routes'].extend(route_matches)
        
        # Extract dates
        date_matches = self.date_pattern.findall(text)
        entities['dates'].extend(date_matches)
        
        # Extract vital signs
        vitals_matches = self.vitals_pattern.findall(text)
        for match in vitals_matches:
            # Extract non-empty groups
            vital_info = [group for group in match if group]
            if len(vital_info) >= 2:
                entities['vitals'].append(' '.join(vital_info))

    def _validate_medications(self, text: str, entities: Dict[str, List[str]]) -> List[ValidationIssue]:
        """Validate medication names and spellings"""
        issues = []
        
        # Check for potential medication names that aren't recognized
        words = re.finditer(r'\b[a-zA-Z]{4,}\b', text)
        for match in words:
            word = match.group().lower()
            start, end = match.span()
            
            # Skip if already recognized as valid medication
            if word in self.knowledge_base.medications:
                continue
            
            # Check for potential spelling errors in medications
            for med in self.knowledge_base.medications:
                if self._calculate_similarity(word, med) > 0.8 and len(word) > 4:
                    issues.append(ValidationIssue(
                        issue_type='spelling',
                        severity='major',
                        location=(start, end),
                        original_text=match.group(),
                        suggested_correction=med,
                        confidence=self._calculate_similarity(word, med),
                        description=f'Possible misspelled medication name',
                        medical_context='medication'
                    ))
                    break
        
        # Check for brand/generic consistency
        medications_found = entities.get('medications', [])
        for med in medications_found:
            if med in self.knowledge_base.generic_names:
                generic = self.knowledge_base.generic_names[med]
                if generic not in medications_found:
                    # Find the medication in text
                    pattern = re.compile(rf'\b{re.escape(med)}\b', re.IGNORECASE)
                    match = pattern.search(text)
                    if match:
                        start, end = match.span()
                        issues.append(ValidationIssue(
                            issue_type='medical_term',
                            severity='minor',
                            location=(start, end),
                            original_text=match.group(),
                            suggested_correction=f'{match.group()} ({generic})',
                            confidence=0.9,
                            description=f'Brand name used; generic is {generic}',
                            medical_context='medication'
                        ))
        
        return issues

    def _validate_dosages(self, text: str) -> List[ValidationIssue]:
        """Validate dosage formats and units"""
        issues = []
        
        dosage_matches = list(self.dosage_pattern.finditer(text))
        for match in dosage_matches:
            amount, unit = match.groups()
            start, end = match.span()
            
            # Validate unit
            if unit.lower() not in self.knowledge_base.dosage_units:
                # Check for common OCR errors in units
                corrected_unit = self._correct_ocr_errors(unit)
                if corrected_unit.lower() in self.knowledge_base.dosage_units:
                    issues.append(ValidationIssue(
                        issue_type='format',
                        severity='major',
                        location=(start, end),
                        original_text=match.group(),
                        suggested_correction=f'{amount} {corrected_unit}',
                        confidence=0.8,
                        description='Dosage unit appears to have OCR error',
                        medical_context='dosage'
                    ))
                else:
                    issues.append(ValidationIssue(
                        issue_type='format',
                        severity='major',
                        location=(start, end),
                        original_text=match.group(),
                        suggested_correction=None,
                        confidence=0.9,
                        description='Unknown dosage unit',
                        medical_context='dosage'
                    ))
            
            # Validate amount reasonableness
            try:
                numeric_amount = float(amount)
                if numeric_amount <= 0:
                    issues.append(ValidationIssue(
                        issue_type='format',
                        severity='critical',
                        location=(start, start + len(amount)),
                        original_text=amount,
                        suggested_correction=None,
                        confidence=1.0,
                        description='Dosage amount must be positive',
                        medical_context='dosage'
                    ))
                elif numeric_amount > 10000:  # Arbitrary upper limit
                    issues.append(ValidationIssue(
                        issue_type='format',
                        severity='major',
                        location=(start, start + len(amount)),
                        original_text=amount,
                        suggested_correction=None,
                        confidence=0.8,
                        description='Unusually high dosage amount',
                        medical_context='dosage'
                    ))
            except ValueError:
                issues.append(ValidationIssue(
                    issue_type='format',
                    severity='critical',
                    location=(start, start + len(amount)),
                    original_text=amount,
                    suggested_correction=None,
                    confidence=1.0,
                    description='Invalid numeric dosage amount',
                    medical_context='dosage'
                ))
        
        return issues

    def _validate_frequencies(self, text: str) -> List[ValidationIssue]:
        """Validate frequency patterns"""
        issues = []
        
        # Look for potential frequency patterns
        words = text.lower().split()
        for i, word in enumerate(words):
            if word in ['times', 'time'] and i > 0:
                prev_word = words[i-1]
                if prev_word.isdigit():
                    frequency_phrase = f"{prev_word} {word}"
                    if i + 1 < len(words) and words[i+1] in ['daily', 'day', 'a', 'per']:
                        full_phrase = f"{frequency_phrase} {words[i+1]}"
                        if full_phrase not in [freq.lower() for freq in self.knowledge_base.frequencies]:
                            # Find position in original text
                            pattern = re.compile(re.escape(full_phrase), re.IGNORECASE)
                            match = pattern.search(text)
                            if match:
                                start, end = match.span()
                                # Suggest standard format
                                if prev_word == '1':
                                    suggestion = 'once daily'
                                elif prev_word == '2':
                                    suggestion = 'twice daily'
                                else:
                                    suggestion = f'{prev_word} times daily'
                                
                                issues.append(ValidationIssue(
                                    issue_type='format',
                                    severity='minor',
                                    location=(start, end),
                                    original_text=match.group(),
                                    suggested_correction=suggestion,
                                    confidence=0.8,
                                    description='Non-standard frequency format',
                                    medical_context='frequency'
                                ))
        
        return issues

    def _validate_routes(self, text: str) -> List[ValidationIssue]:
        """Validate administration routes"""
        issues = []
        
        route_matches = list(self.route_pattern.finditer(text))
        for match in route_matches:
            route = match.group().lower()
            if route not in self.knowledge_base.routes:
                # Check for similar valid routes
                best_match = None
                best_similarity = 0.0
                for valid_route in self.knowledge_base.routes:
                    similarity = self._calculate_similarity(route, valid_route)
                    if similarity > best_similarity and similarity > 0.7:
                        best_similarity = similarity
                        best_match = valid_route
                
                if best_match:
                    start, end = match.span()
                    issues.append(ValidationIssue(
                        issue_type='spelling',
                        severity='minor',
                        location=(start, end),
                        original_text=match.group(),
                        suggested_correction=best_match,
                        confidence=best_similarity,
                        description='Possible misspelled administration route',
                        medical_context='route'
                    ))
        
        return issues

    def _validate_abbreviations(self, text: str) -> List[ValidationIssue]:
        """Validate medical abbreviations"""
        issues = []
        
        # Find potential abbreviations (2-5 uppercase letters)
        abbrev_pattern = re.compile(r'\b[A-Z]{2,5}\b')
        abbrev_matches = list(abbrev_pattern.finditer(text))
        
        for match in abbrev_matches:
            abbrev = match.group().lower()
            start, end = match.span()
            
            if abbrev not in self.knowledge_base.medical_abbreviations:
                # Check for common OCR errors
                corrected = self._correct_ocr_errors(abbrev)
                if corrected in self.knowledge_base.medical_abbreviations:
                    full_form = self.knowledge_base.medical_abbreviations[corrected]
                    issues.append(ValidationIssue(
                        issue_type='format',
                        severity='minor',
                        location=(start, end),
                        original_text=match.group(),
                        suggested_correction=f'{corrected.upper()} ({full_form})',
                        confidence=0.8,
                        description='OCR error in medical abbreviation',
                        medical_context='abbreviation'
                    ))
        
        return issues

    def _validate_formatting(self, text: str, expected_content_type: str) -> List[ValidationIssue]:
        """Validate overall formatting and structure"""
        issues = []
        
        # Check for expected structure based on content type
        if expected_content_type == 'prescription':
            required_elements = ['patient', 'medication', 'dosage']
            found_elements = []
            
            # Check for patient information
            if re.search(r'\b(patient|name|mr|mrs|ms)\b', text, re.IGNORECASE):
                found_elements.append('patient')
            
            # Check for medication
            if any(med in text.lower() for med in self.knowledge_base.medications):
                found_elements.append('medication')
            
            # Check for dosage
            if self.dosage_pattern.search(text):
                found_elements.append('dosage')
            
            missing_elements = set(required_elements) - set(found_elements)
            if missing_elements:
                issues.append(ValidationIssue(
                    issue_type='content',
                    severity='major',
                    location=(0, len(text)),
                    original_text=text[:50] + '...' if len(text) > 50 else text,
                    suggested_correction=None,
                    confidence=0.9,
                    description=f'Missing expected elements: {", ".join(missing_elements)}',
                    medical_context='structure'
                ))
        
        return issues

    def _detect_ocr_errors(self, text: str) -> List[ValidationIssue]:
        """Detect common OCR-specific errors"""
        issues = []
        
        # Check for common OCR character confusions in medical context
        for error_pattern, correction in self.knowledge_base.common_ocr_errors.items():
            pattern = re.compile(re.escape(error_pattern), re.IGNORECASE)
            for match in pattern.finditer(text):
                start, end = match.span()
                context_start = max(0, start - 10)
                context_end = min(len(text), end + 10)
                context = text[context_start:context_end]
                
                # Only flag if it seems like a medical context
                if any(med in context.lower() for med in self.knowledge_base.medications) or \
                   any(unit in context.lower() for unit in self.knowledge_base.dosage_units):
                    issues.append(ValidationIssue(
                        issue_type='format',
                        severity='minor',
                        location=(start, end),
                        original_text=match.group(),
                        suggested_correction=correction,
                        confidence=0.7,
                        description='Possible OCR character confusion',
                        medical_context='ocr_error'
                    ))
        
        return issues

    def _generate_suggestions(
        self, 
        issues: List[ValidationIssue],
        document_profile: Optional[DocumentProfile],
        text: str
    ) -> List[ValidationSuggestion]:
        """Generate suggestions for improving OCR results"""
        suggestions = []
        
        # Analyze issue patterns
        issue_types = [issue.issue_type for issue in issues]
        critical_issues = [issue for issue in issues if issue.severity == 'critical']
        
        # Preprocessing suggestions
        if document_profile:
            if document_profile.quality.overall_score < 0.7:
                suggestions.append(ValidationSuggestion(
                    suggestion_type='preprocessing',
                    description='Apply image enhancement to improve OCR quality',
                    expected_improvement=0.2,
                    implementation_difficulty='easy'
                ))
            
            if abs(document_profile.geometry.skew_angle) > 2.0:
                suggestions.append(ValidationSuggestion(
                    suggestion_type='preprocessing',
                    description='Apply skew correction before OCR',
                    expected_improvement=0.15,
                    implementation_difficulty='easy'
                ))
        
        # Engine configuration suggestions
        if 'spelling' in issue_types:
            suggestions.append(ValidationSuggestion(
                suggestion_type='engine_config',
                description='Use medical dictionary for spell checking',
                expected_improvement=0.3,
                implementation_difficulty='medium'
            ))
        
        if 'format' in issue_types and len([i for i in issues if i.issue_type == 'format']) > 3:
            suggestions.append(ValidationSuggestion(
                suggestion_type='engine_config',
                description='Try different OCR engine or PSM mode',
                expected_improvement=0.25,
                implementation_difficulty='medium'
            ))
        
        # Medical lookup suggestions
        if critical_issues:
            suggestions.append(ValidationSuggestion(
                suggestion_type='medical_lookup',
                description='Manual review required due to critical validation issues',
                expected_improvement=0.8,
                implementation_difficulty='hard'
            ))
        
        return suggestions

    def _calculate_validation_metrics(self, issues: List[ValidationIssue], text: str) -> Dict[str, float]:
        """Calculate overall validation metrics"""
        
        if not text or len(text.strip()) < 10:
            return {
                'is_valid': False,
                'confidence': 0.0,
                'overall_score': 0.0
            }
        
        # Count issues by severity
        critical_count = len([i for i in issues if i.severity == 'critical'])
        major_count = len([i for i in issues if i.severity == 'major'])
        minor_count = len([i for i in issues if i.severity == 'minor'])
        
        # Calculate score penalties
        critical_penalty = critical_count * 0.3
        major_penalty = major_count * 0.1
        minor_penalty = minor_count * 0.02
        
        total_penalty = critical_penalty + major_penalty + minor_penalty
        overall_score = max(0.0, 1.0 - total_penalty)
        
        # Determine validity
        is_valid = critical_count == 0 and overall_score >= self.min_confidence_threshold
        
        # Calculate confidence based on issue severity and text quality
        base_confidence = overall_score
        
        # Adjust confidence based on text characteristics
        word_count = len(text.split())
        if word_count > 10:  # Reasonable amount of text
            base_confidence = min(base_confidence + 0.1, 1.0)
        
        return {
            'is_valid': is_valid,
            'confidence': base_confidence,
            'overall_score': overall_score
        }

    def _generate_corrected_text(self, text: str, issues: List[ValidationIssue]) -> str:
        """Generate corrected text based on validation issues"""
        corrected = text
        
        # Sort issues by position (reverse order to avoid index shifting)
        sortable_issues = [
            issue for issue in issues 
            if issue.suggested_correction and issue.location
        ]
        sortable_issues.sort(key=lambda x: x.location[0], reverse=True)
        
        # Apply corrections
        for issue in sortable_issues:
            start, end = issue.location
            if 0 <= start < len(corrected) and start < end <= len(corrected):
                corrected = (
                    corrected[:start] + 
                    issue.suggested_correction + 
                    corrected[end:]
                )
        
        return corrected

    def _calculate_similarity(self, str1: str, str2: str) -> float:
        """Calculate similarity between two strings using simple edit distance"""
        if not str1 or not str2:
            return 0.0
        
        # Levenshtein distance
        len1, len2 = len(str1), len(str2)
        
        if len1 == 0:
            return 0.0
        if len2 == 0:
            return 0.0
        
        # Create matrix
        matrix = [[0] * (len2 + 1) for _ in range(len1 + 1)]
        
        # Initialize first row and column
        for i in range(len1 + 1):
            matrix[i][0] = i
        for j in range(len2 + 1):
            matrix[0][j] = j
        
        # Fill matrix
        for i in range(1, len1 + 1):
            for j in range(1, len2 + 1):
                if str1[i-1] == str2[j-1]:
                    cost = 0
                else:
                    cost = 1
                
                matrix[i][j] = min(
                    matrix[i-1][j] + 1,      # deletion
                    matrix[i][j-1] + 1,      # insertion
                    matrix[i-1][j-1] + cost  # substitution
                )
        
        # Calculate similarity
        max_len = max(len1, len2)
        distance = matrix[len1][len2]
        return 1.0 - (distance / max_len)

    def _correct_ocr_errors(self, text: str) -> str:
        """Apply common OCR error corrections"""
        corrected = text.lower()
        
        # Apply medical spell corrections
        if corrected in self.knowledge_base.medical_spell_corrections:
            return self.knowledge_base.medical_spell_corrections[corrected]
        
        # Apply common OCR character corrections
        for error, correction in self.knowledge_base.common_ocr_errors.items():
            corrected = corrected.replace(error, correction)
        
        return corrected

    def get_medical_entity_suggestions(self, partial_text: str, entity_type: str = 'medication') -> List[str]:
        """Get suggestions for medical entities based on partial text"""
        suggestions = []
        partial_lower = partial_text.lower()
        
        if entity_type == 'medication':
            source_set = self.knowledge_base.medications
        elif entity_type == 'dosage_unit':
            source_set = self.knowledge_base.dosage_units
        elif entity_type == 'frequency':
            source_set = self.knowledge_base.frequencies
        elif entity_type == 'route':
            source_set = self.knowledge_base.routes
        else:
            return suggestions
        
        # Find matches
        for item in source_set:
            if item.startswith(partial_lower):
                suggestions.append(item)
            elif partial_lower in item:
                suggestions.append(item)
        
        # Sort by relevance (exact prefix matches first)
        suggestions.sort(key=lambda x: (not x.startswith(partial_lower), len(x)))
        
        return suggestions[:10]  # Return top 10 suggestions