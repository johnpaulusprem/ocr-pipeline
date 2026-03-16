"""
Medical Lexicon Integration for Healthcare OCR.
Provides comprehensive medical vocabulary, spell correction, and terminology normalization.
"""

import logging
import json
import os
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Set, Union
import re
from difflib import SequenceMatcher

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

class MedicalVocabularyType(Enum):
    """Types of medical vocabulary."""
    MEDICATION = "medication"
    DIAGNOSIS = "diagnosis"
    PROCEDURE = "procedure"
    ANATOMY = "anatomy"
    LAB_TEST = "lab_test"
    UNIT = "unit"
    SYMPTOM = "symptom"
    SPECIALTY = "specialty"
    GENERAL = "general"

class TerminologySystem(Enum):
    """Medical terminology systems."""
    RXNORM = "rxnorm"
    SNOMED_CT = "snomed_ct"
    ICD10 = "icd10"
    ICD10_PCS = "icd10_pcs"
    LOINC = "loinc"
    CPT = "cpt"
    HCPCS = "hcpcs"
    CUSTOM = "custom"

@dataclass
class MedicalTerm:
    """Represents a medical term with metadata."""
    term: str
    category: MedicalVocabularyType
    terminology_system: TerminologySystem
    code: Optional[str] = None
    synonyms: List[str] = None
    confidence: float = 1.0
    frequency: int = 1
    
    def __post_init__(self):
        if self.synonyms is None:
            self.synonyms = []

@dataclass
class SpellCorrectionResult:
    """Result of medical spell correction."""
    original_text: str
    corrected_text: str
    corrections: List[Dict[str, Any]]
    confidence: float
    correction_count: int
    
    def __post_init__(self):
        self.correction_count = len(self.corrections)

class MedicalLexicon:
    """Comprehensive medical lexicon with spell correction capabilities."""
    
    def __init__(self, data_dir: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        self.data_dir = data_dir or os.path.join(os.path.dirname(__file__), "data")
        
        # Medical vocabulary storage
        self.vocabulary: Dict[MedicalVocabularyType, Dict[str, MedicalTerm]] = {}
        
        # Terminology mappings
        self.terminology_mappings: Dict[TerminologySystem, Dict[str, str]] = {}
        
        # Common OCR error patterns
        self.ocr_error_patterns = self._initialize_ocr_patterns()
        
        # Medical abbreviations
        self.abbreviations = self._initialize_abbreviations()
        
        # Initialize vocabulary
        self._initialize_vocabulary()
    
    def _initialize_vocabulary(self):
        """Initialize medical vocabulary from built-in and external sources."""
        
        # Initialize vocabulary categories
        for vocab_type in MedicalVocabularyType:
            self.vocabulary[vocab_type] = {}
        
        # Load built-in vocabulary
        self._load_builtin_vocabulary()
        
        # Load custom vocabulary if available
        self._load_custom_vocabulary()
        
        # Build terminology mappings
        self._build_terminology_mappings()
        
        self.logger.info(f"Loaded medical vocabulary: {sum(len(v) for v in self.vocabulary.values())} terms")
    
    def _load_builtin_vocabulary(self):
        """Load built-in medical vocabulary."""
        
        # Medications (common generic names)
        medications = [
            "acetaminophen", "ibuprofen", "aspirin", "amoxicillin", "azithromycin",
            "lisinopril", "metformin", "amlodipine", "metoprolol", "omeprazole",
            "simvastatin", "losartan", "albuterol", "furosemide", "prednisone",
            "tramadol", "gabapentin", "sertraline", "trazodone", "pantoprazole",
            "warfarin", "clopidogrel", "atorvastatin", "levothyroxine", "insulin",
            "morphine", "oxycodone", "hydrocodone", "codeine", "fentanyl",
            "ciprofloxacin", "doxycycline", "clindamycin", "vancomycin", "penicillin"
        ]
        
        # Diagnoses (ICD-10 common conditions)
        diagnoses = [
            "hypertension", "diabetes mellitus", "pneumonia", "bronchitis", "asthma",
            "arthritis", "osteoarthritis", "rheumatoid arthritis", "depression", "anxiety",
            "migraine", "osteoporosis", "hyperlipidemia", "gastroesophageal reflux",
            "chronic kidney disease", "coronary artery disease", "congestive heart failure",
            "atrial fibrillation", "stroke", "myocardial infarction", "angina",
            "chronic obstructive pulmonary disease", "emphysema", "cancer", "tumor",
            "fracture", "sprain", "strain", "laceration", "contusion", "infection"
        ]
        
        # Procedures (CPT/ICD-10-PCS common)
        procedures = [
            "colonoscopy", "endoscopy", "biopsy", "angiography", "ultrasound",
            "mammography", "echocardiogram", "electrocardiogram", "mri", "ct scan",
            "x-ray", "pet scan", "bone scan", "blood test", "urinalysis",
            "spirometry", "stress test", "holter monitor", "surgery", "appendectomy",
            "cholecystectomy", "hysterectomy", "cataract surgery", "knee replacement",
            "hip replacement", "coronary bypass", "angioplasty", "stent placement"
        ]
        
        # Anatomy
        anatomy = [
            "heart", "lung", "liver", "kidney", "brain", "stomach", "intestine",
            "pancreas", "spleen", "bladder", "prostate", "uterus", "ovary", "testis",
            "thyroid", "adrenal", "pituitary", "spine", "vertebra", "femur", "tibia",
            "humerus", "radius", "ulna", "skull", "ribs", "sternum", "pelvis",
            "shoulder", "elbow", "wrist", "hip", "knee", "ankle", "neck", "chest",
            "abdomen", "back", "head", "face", "eye", "ear", "nose", "mouth", "throat"
        ]
        
        # Lab tests (LOINC common)
        lab_tests = [
            "hemoglobin", "hematocrit", "white blood cell count", "platelet count",
            "glucose", "hemoglobin a1c", "creatinine", "blood urea nitrogen",
            "sodium", "potassium", "chloride", "carbon dioxide", "anion gap",
            "total protein", "albumin", "bilirubin", "alkaline phosphatase",
            "alanine transaminase", "aspartate transaminase", "lactate dehydrogenase",
            "troponin", "creatine kinase", "lipid panel", "cholesterol", "triglycerides",
            "thyroid stimulating hormone", "free thyroxine", "prostate specific antigen"
        ]
        
        # Units
        units = [
            "mg/dl", "mmol/l", "g/dl", "mg/l", "mcg/ml", "ng/ml", "pg/ml",
            "miu/ml", "iu/l", "u/l", "meq/l", "mmhg", "bpm", "kg", "lbs",
            "cm", "inches", "ml", "liters", "celsius", "fahrenheit", "percent"
        ]
        
        # Symptoms
        symptoms = [
            "pain", "fever", "nausea", "vomiting", "diarrhea", "constipation",
            "fatigue", "weakness", "dizziness", "headache", "shortness of breath",
            "chest pain", "abdominal pain", "back pain", "joint pain", "swelling",
            "rash", "itching", "cough", "sore throat", "runny nose", "congestion",
            "blurred vision", "hearing loss", "numbness", "tingling", "confusion"
        ]
        
        # Medical specialties
        specialties = [
            "cardiology", "pulmonology", "gastroenterology", "nephrology", "neurology",
            "oncology", "hematology", "endocrinology", "rheumatology", "dermatology",
            "ophthalmology", "otolaryngology", "urology", "gynecology", "obstetrics",
            "pediatrics", "geriatrics", "psychiatry", "radiology", "pathology",
            "anesthesiology", "emergency medicine", "family medicine", "internal medicine"
        ]
        
        # Load into vocabulary
        vocab_data = [
            (medications, MedicalVocabularyType.MEDICATION),
            (diagnoses, MedicalVocabularyType.DIAGNOSIS),
            (procedures, MedicalVocabularyType.PROCEDURE),
            (anatomy, MedicalVocabularyType.ANATOMY),
            (lab_tests, MedicalVocabularyType.LAB_TEST),
            (units, MedicalVocabularyType.UNIT),
            (symptoms, MedicalVocabularyType.SYMPTOM),
            (specialties, MedicalVocabularyType.SPECIALTY)
        ]
        
        for terms, category in vocab_data:
            for term in terms:
                medical_term = MedicalTerm(
                    term=term.lower(),
                    category=category,
                    terminology_system=TerminologySystem.CUSTOM,
                    frequency=100  # Higher frequency for built-in terms
                )
                self.vocabulary[category][term.lower()] = medical_term
    
    def _load_custom_vocabulary(self):
        """Load custom vocabulary from data files."""
        if not os.path.exists(self.data_dir):
            os.makedirs(self.data_dir, exist_ok=True)
            return
        
        # Look for vocabulary files
        vocab_files = {
            'medications.json': MedicalVocabularyType.MEDICATION,
            'diagnoses.json': MedicalVocabularyType.DIAGNOSIS,
            'procedures.json': MedicalVocabularyType.PROCEDURE,
            'anatomy.json': MedicalVocabularyType.ANATOMY,
            'lab_tests.json': MedicalVocabularyType.LAB_TEST
        }
        
        for filename, category in vocab_files.items():
            filepath = os.path.join(self.data_dir, filename)
            if os.path.exists(filepath):
                try:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        self._load_vocabulary_data(data, category)
                        self.logger.info(f"Loaded custom vocabulary from {filename}")
                except Exception as e:
                    self.logger.warning(f"Failed to load {filename}: {e}")
    
    def _load_vocabulary_data(self, data: Dict[str, Any], category: MedicalVocabularyType):
        """Load vocabulary data from dictionary."""
        for term_data in data.get('terms', []):
            if isinstance(term_data, str):
                term = MedicalTerm(
                    term=term_data.lower(),
                    category=category,
                    terminology_system=TerminologySystem.CUSTOM
                )
            else:
                term = MedicalTerm(
                    term=term_data.get('term', '').lower(),
                    category=category,
                    terminology_system=TerminologySystem(term_data.get('system', 'custom')),
                    code=term_data.get('code'),
                    synonyms=[s.lower() for s in term_data.get('synonyms', [])],
                    frequency=term_data.get('frequency', 1)
                )
            
            if term.term:
                self.vocabulary[category][term.term] = term
                
                # Add synonyms
                for synonym in term.synonyms:
                    if synonym and synonym not in self.vocabulary[category]:
                        synonym_term = MedicalTerm(
                            term=synonym,
                            category=category,
                            terminology_system=term.terminology_system,
                            code=term.code,
                            frequency=term.frequency // 2  # Lower frequency for synonyms
                        )
                        self.vocabulary[category][synonym] = synonym_term
    
    def _initialize_ocr_patterns(self) -> Dict[str, str]:
        """Initialize common OCR error patterns."""
        return {
            # Common character confusions
            'O': '0',  '0': 'O',
            'I': '1',  '1': 'I',  'l': '1',
            'S': '5',  '5': 'S',
            'B': '8',  '8': 'B',
            'G': '6',  '6': 'G',
            'Z': '2',  '2': 'Z',
            
            # Medical-specific patterns
            'rn': 'm',  'ri': 'n',  'vv': 'w',
            'ii': 'n',  'nn': 'u',  'oo': 'a',
            
            # Unit confusions
            'μ': 'u',   'mcg': 'μg',
            'mEq': 'meq', 'IU': 'iu'
        }
    
    def _initialize_abbreviations(self) -> Dict[str, str]:
        """Initialize medical abbreviations dictionary."""
        return {
            # Common medical abbreviations
            'bp': 'blood pressure',
            'hr': 'heart rate',
            'rr': 'respiratory rate',
            'temp': 'temperature',
            'wt': 'weight',
            'ht': 'height',
            'bmi': 'body mass index',
            'dob': 'date of birth',
            'mrn': 'medical record number',
            'dx': 'diagnosis',
            'tx': 'treatment',
            'rx': 'prescription',
            'hx': 'history',
            'sx': 'symptoms',
            'pe': 'physical exam',
            'lab': 'laboratory',
            'cbc': 'complete blood count',
            'bmp': 'basic metabolic panel',
            'cmp': 'comprehensive metabolic panel',
            'pt': 'patient',
            'md': 'medical doctor',
            'rn': 'registered nurse',
            'np': 'nurse practitioner',
            'pa': 'physician assistant'
        }
    
    def _build_terminology_mappings(self):
        """Build mappings between different terminology systems."""
        # This would typically load from external terminology databases
        # For now, we'll create basic mappings
        
        for system in TerminologySystem:
            self.terminology_mappings[system] = {}
        
        # Example mappings (in production, these would come from UMLS/terminology services)
        example_mappings = {
            TerminologySystem.ICD10: {
                'hypertension': 'I10',
                'diabetes mellitus': 'E11.9',
                'pneumonia': 'J18.9'
            },
            TerminologySystem.RXNORM: {
                'acetaminophen': '161',
                'ibuprofen': '5640',
                'aspirin': '1191'
            }
        }
        
        self.terminology_mappings.update(example_mappings)
    
    def correct_text(self, text: str, 
                    categories: Optional[List[MedicalVocabularyType]] = None,
                    min_confidence: float = 0.7) -> SpellCorrectionResult:
        """
        Perform medical spell correction on text.
        
        Args:
            text: Input text to correct
            categories: Specific vocabulary categories to use
            min_confidence: Minimum confidence threshold for corrections
            
        Returns:
            SpellCorrectionResult with corrections and metadata
        """
        if not text.strip():
            return SpellCorrectionResult(
                original_text=text,
                corrected_text=text,
                corrections=[],
                confidence=1.0
            )
        
        # Use all categories if none specified
        if categories is None:
            categories = list(MedicalVocabularyType)
        
        # Prepare text
        words = self._tokenize_medical_text(text)
        corrected_words = []
        corrections = []
        total_confidence = 0.0
        
        for word_info in words:
            word = word_info['word']
            original_word = word
            
            # Skip if word is too short or looks like a number/code
            if len(word) < 2 or word.isdigit() or self._is_medical_code(word):
                corrected_words.append(word_info)
                continue
            
            # Apply OCR error correction first
            word = self._apply_ocr_corrections(word)
            
            # Expand abbreviations
            expanded_word = self.abbreviations.get(word.lower(), word)
            if expanded_word != word:
                word_info['word'] = expanded_word
                corrections.append({
                    'original': original_word,
                    'corrected': expanded_word,
                    'type': 'abbreviation_expansion',
                    'confidence': 0.9
                })
                corrected_words.append(word_info)
                total_confidence += 0.9
                continue
            
            # Find best medical term match
            best_match, confidence = self._find_best_match(word, categories)
            
            if best_match and confidence >= min_confidence and best_match != word.lower():
                word_info['word'] = best_match
                corrections.append({
                    'original': original_word,
                    'corrected': best_match,
                    'type': 'medical_correction',
                    'confidence': confidence,
                    'category': self._get_term_category(best_match, categories)
                })
                total_confidence += confidence
            else:
                total_confidence += 1.0 if not best_match else confidence
            
            corrected_words.append(word_info)
        
        # Rebuild text
        corrected_text = self._rebuild_text(corrected_words)
        
        # Calculate overall confidence
        avg_confidence = total_confidence / len(words) if words else 1.0
        
        return SpellCorrectionResult(
            original_text=text,
            corrected_text=corrected_text,
            corrections=corrections,
            confidence=min(avg_confidence, 1.0)
        )
    
    def _tokenize_medical_text(self, text: str) -> List[Dict[str, Any]]:
        """Tokenize text while preserving medical formatting."""
        # Pattern to match words, numbers, punctuation
        pattern = r'\b\w+(?:[./]\w+)*\b|\S'
        
        tokens = []
        for match in re.finditer(pattern, text):
            word = match.group(0)
            
            tokens.append({
                'word': word,
                'start': match.start(),
                'end': match.end(),
                'is_word': word.isalpha() or any(c.isalpha() for c in word)
            })
        
        return tokens
    
    def _apply_ocr_corrections(self, word: str) -> str:
        """Apply common OCR error corrections."""
        corrected = word
        
        # Apply character-level corrections
        for wrong, right in self.ocr_error_patterns.items():
            if len(wrong) == 1 and len(right) == 1:
                corrected = corrected.replace(wrong, right)
            else:
                # Pattern-based corrections
                corrected = re.sub(wrong, right, corrected)
        
        return corrected
    
    def _is_medical_code(self, word: str) -> bool:
        """Check if word looks like a medical code."""
        # Common medical code patterns
        patterns = [
            r'^[A-Z]\d{2}(\.\d+)?$',  # ICD-10 codes
            r'^\d{5}$',               # CPT codes
            r'^[A-Z]{1,2}\d{4}[A-Z]?$',  # HCPCS codes
            r'^\d{1,6}-\d{1,6}-\d{1,2}$'  # RxNorm codes
        ]
        
        return any(re.match(pattern, word.upper()) for pattern in patterns)
    
    def _find_best_match(self, word: str, 
                        categories: List[MedicalVocabularyType]) -> Tuple[Optional[str], float]:
        """Find best matching medical term."""
        word_lower = word.lower()
        best_match = None
        best_score = 0.0
        
        # Direct match first
        for category in categories:
            if word_lower in self.vocabulary[category]:
                return word_lower, 1.0
        
        # Fuzzy matching
        for category in categories:
            for term, term_obj in self.vocabulary[category].items():
                # Calculate similarity
                similarity = self._calculate_similarity(word_lower, term)
                
                # Weight by term frequency
                weighted_score = similarity * (1 + (term_obj.frequency / 1000))
                
                if weighted_score > best_score:
                    best_match = term
                    best_score = weighted_score
        
        return best_match, min(best_score, 1.0)
    
    def _calculate_similarity(self, word1: str, word2: str) -> float:
        """Calculate string similarity using multiple methods."""
        # SequenceMatcher for basic similarity
        seq_similarity = SequenceMatcher(None, word1, word2).ratio()
        
        # Edit distance similarity
        edit_similarity = self._edit_distance_similarity(word1, word2)
        
        # Phonetic similarity (simplified)
        phonetic_similarity = self._phonetic_similarity(word1, word2)
        
        # Weighted combination
        return (seq_similarity * 0.5 + edit_similarity * 0.3 + phonetic_similarity * 0.2)
    
    def _edit_distance_similarity(self, word1: str, word2: str) -> float:
        """Calculate similarity based on edit distance."""
        def edit_distance(s1, s2):
            if len(s1) < len(s2):
                return edit_distance(s2, s1)
            
            if len(s2) == 0:
                return len(s1)
            
            previous_row = list(range(len(s2) + 1))
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row
            
            return previous_row[-1]
        
        max_len = max(len(word1), len(word2))
        if max_len == 0:
            return 1.0
        
        distance = edit_distance(word1, word2)
        return 1.0 - (distance / max_len)
    
    def _phonetic_similarity(self, word1: str, word2: str) -> float:
        """Simple phonetic similarity check."""
        # Simplified soundex-like algorithm
        def phonetic_key(word):
            word = word.lower()
            # Replace similar sounding letters
            replacements = {
                'c': 'k', 'q': 'k', 'x': 'ks',
                'ph': 'f', 'gh': 'f',
                'tion': 'shun', 'sion': 'shun'
            }
            for old, new in replacements.items():
                word = word.replace(old, new)
            
            # Remove vowels except first character
            if word:
                result = word[0]
                for char in word[1:]:
                    if char not in 'aeiou':
                        result += char
                return result
            return word
        
        key1 = phonetic_key(word1)
        key2 = phonetic_key(word2)
        
        if key1 == key2:
            return 1.0
        
        return SequenceMatcher(None, key1, key2).ratio()
    
    def _get_term_category(self, term: str, 
                          categories: List[MedicalVocabularyType]) -> Optional[str]:
        """Get the category of a medical term."""
        for category in categories:
            if term in self.vocabulary[category]:
                return category.value
        return None
    
    def _rebuild_text(self, tokens: List[Dict[str, Any]]) -> str:
        """Rebuild text from tokens maintaining original spacing."""
        if not tokens:
            return ""
        
        result = ""
        last_end = 0
        
        for token in tokens:
            # Add any whitespace/punctuation between tokens
            if token['start'] > last_end:
                # We can't recover exact spacing, so use single space
                if result and not result.endswith(' '):
                    result += " "
            
            result += token['word']
            last_end = token['end']
        
        return result
    
    def get_term_info(self, term: str) -> Optional[MedicalTerm]:
        """Get information about a medical term."""
        term_lower = term.lower()
        
        for category in MedicalVocabularyType:
            if term_lower in self.vocabulary[category]:
                return self.vocabulary[category][term_lower]
        
        return None
    
    def add_custom_term(self, term: MedicalTerm):
        """Add a custom medical term to the vocabulary."""
        category = term.category
        term_key = term.term.lower()
        
        self.vocabulary[category][term_key] = term
        
        # Add synonyms
        for synonym in term.synonyms:
            synonym_key = synonym.lower()
            if synonym_key not in self.vocabulary[category]:
                synonym_term = MedicalTerm(
                    term=synonym_key,
                    category=category,
                    terminology_system=term.terminology_system,
                    code=term.code,
                    frequency=term.frequency // 2
                )
                self.vocabulary[category][synonym_key] = synonym_term
    
    def get_vocabulary_stats(self) -> Dict[str, Any]:
        """Get statistics about the loaded vocabulary."""
        stats = {
            'total_terms': sum(len(vocab) for vocab in self.vocabulary.values()),
            'categories': {}
        }
        
        for category, vocab in self.vocabulary.items():
            stats['categories'][category.value] = {
                'count': len(vocab),
                'systems': list(set(term.terminology_system.value for term in vocab.values()))
            }
        
        return stats

def test_medical_lexicon():
    """Test function for medical lexicon."""
    lexicon = MedicalLexicon()
    
    # Test spell correction
    test_texts = [
        "Patient has diabetis and hypertention",
        "Prescribed ibuprophen for pian",
        "Lab results: hemoglobln 12.5 g/dl",
        "Diagnosis: pnemonia, rx: amoxicillin"
    ]
    
    print("Testing Medical Lexicon Spell Correction:")
    print("-" * 50)
    
    for text in test_texts:
        result = lexicon.correct_text(text)
        print(f"Original:  {result.original_text}")
        print(f"Corrected: {result.corrected_text}")
        print(f"Confidence: {result.confidence:.3f}")
        
        if result.corrections:
            print("Corrections:")
            for correction in result.corrections:
                print(f"  {correction['original']} → {correction['corrected']} "
                      f"({correction['type']}, confidence: {correction['confidence']:.3f})")
        
        print()
    
    # Test vocabulary stats
    stats = lexicon.get_vocabulary_stats()
    print(f"Vocabulary Statistics:")
    print(f"Total terms: {stats['total_terms']}")
    
    for category, info in stats['categories'].items():
        print(f"  {category}: {info['count']} terms")
    
    return lexicon

if __name__ == "__main__":
    test_medical_lexicon()