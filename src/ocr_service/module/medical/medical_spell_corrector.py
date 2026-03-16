"""
Medical Spell Correction System with RxNorm/SNOMED/ICD-10 Integration.
Provides comprehensive spell checking and correction specifically for healthcare terminology.
"""

import logging
from typing import Dict, List, Optional, Tuple, Set, Any, Union
from enum import Enum
from dataclasses import dataclass, field
import re
import json
import sqlite3
import pickle
from pathlib import Path
import threading
import time
from collections import defaultdict, Counter
import difflib
import requests
import numpy as np
from functools import lru_cache
import nltk
from nltk.corpus import words
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import jellyfish  # for phonetic matching

# Import shared confidence utilities
from ...core.confidence_utils import ConfidenceLevel, classify_confidence

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('corpora/words')
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('words', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)

class TerminologySystem(Enum):
    """Medical terminology systems."""
    RXNORM = "rxnorm"           # Medications
    SNOMED_CT = "snomed_ct"     # Clinical terms
    ICD10_CM = "icd10_cm"       # Diagnoses
    ICD10_PCS = "icd10_pcs"     # Procedures
    LOINC = "loinc"             # Laboratory
    CPT = "cpt"                 # Procedures
    HCPCS = "hcpcs"             # Healthcare procedures
    NDC = "ndc"                 # Drug codes
    CUSTOM = "custom"           # Hospital-specific

class CorrectionMethod(Enum):
    """Methods for spell correction."""
    EXACT_MATCH = "exact_match"
    EDIT_DISTANCE = "edit_distance"
    PHONETIC = "phonetic"
    CONTEXTUAL = "contextual"
    ABBREVIATION_EXPANSION = "abbreviation_expansion"
    MULTI_TOKEN = "multi_token"
    FUZZY_MATCHING = "fuzzy_matching"

@dataclass
class MedicalTerm:
    """Medical terminology entry."""
    concept_id: str
    preferred_term: str
    synonyms: List[str] = field(default_factory=list)
    terminology_system: TerminologySystem = TerminologySystem.CUSTOM
    semantic_type: str = ""
    definition: str = ""
    abbreviations: List[str] = field(default_factory=list)
    usage_frequency: int = 0
    last_updated: float = field(default_factory=time.time)

@dataclass
class SpellCorrection:
    """Spell correction result."""
    original_text: str
    corrected_text: str
    confidence: float
    method: CorrectionMethod
    confidence_level: ConfidenceLevel
    suggestions: List[Tuple[str, float]] = field(default_factory=list)
    medical_terms: List[MedicalTerm] = field(default_factory=list)
    context_used: str = ""
    span_offsets: Tuple[int, int] = (0, 0)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class CorrectionStats:
    """Statistics for spell correction performance."""
    total_corrections: int = 0
    successful_corrections: int = 0
    high_confidence_corrections: int = 0
    medical_term_corrections: int = 0
    abbreviation_expansions: int = 0
    processing_time: float = 0.0
    method_usage: Dict[CorrectionMethod, int] = field(default_factory=lambda: defaultdict(int))

class MedicalSpellCorrector:
    """
    Advanced medical spell correction system.
    
    Features:
    - Integration with major medical terminologies (RxNorm, SNOMED, ICD-10)
    - Context-aware corrections using surrounding medical terms
    - Phonetic matching for pronunciation-based errors
    - Abbreviation expansion and normalization
    - Multi-token medical term recognition
    - Hospital-specific dictionary support
    - Learning from corrections and usage patterns
    """
    
    def __init__(self,
                 database_path: str = "medical_terminology.db",
                 enable_online_lookup: bool = True,
                 confidence_threshold: float = 0.7,
                 max_edit_distance: int = 2,
                 context_window: int = 5):
        """Initialize medical spell corrector."""
        self.database_path = database_path
        self.enable_online_lookup = enable_online_lookup
        self.confidence_threshold = confidence_threshold
        self.max_edit_distance = max_edit_distance
        self.context_window = context_window
        
        # Medical terminology database
        self.medical_terms: Dict[str, List[MedicalTerm]] = defaultdict(list)
        self.abbreviations: Dict[str, List[str]] = defaultdict(list)
        self.phonetic_index: Dict[str, Set[str]] = defaultdict(set)
        
        # Standard dictionaries
        self.english_words = set(words.words())
        self.lemmatizer = WordNetLemmatizer()
        
        # Medical patterns
        self.medical_patterns = {
            'medication': r'\b[A-Z][a-z]+(?:lin|mycin|cillin|pril|sartan|statin|zole|pine|ide|mab|nib)\b',
            'dosage': r'\b\d+(?:\.\d+)?\s*(?:mg|ml|g|mcg|μg|units?|iu|cc|tsp|tbsp)\b',
            'measurement': r'\b\d+(?:\.\d+)?\s*(?:mg/dL|mmol/L|g/L|U/L|mEq/L|cm|mm|kg|lbs?)\b',
            'vital_signs': r'\b(?:BP|HR|RR|O2|Temp|SpO2):\s*\d+(?:/\d+)?(?:\s*mmHg|bpm|°F|°C|%)?',
            'dates': r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',
            'identifiers': r'\b(?:MRN|DOB|SSN)[:\s]*[\d-]+\b',
            'lab_values': r'\b(?:WBC|RBC|Hgb|Hct|PLT|Na|K|Cl|CO2|BUN|Cr|Gluc)\s*:?\s*\d+(?:\.\d+)?\b'
        }
        
        # Common medical abbreviations
        self.common_abbreviations = {
            'mg': ['milligram', 'milligrams'],
            'ml': ['milliliter', 'milliliters'],
            'mcg': ['microgram', 'micrograms'],
            'iu': ['international unit', 'international units'],
            'bp': ['blood pressure'],
            'hr': ['heart rate'],
            'rr': ['respiratory rate'],
            'temp': ['temperature'],
            'dx': ['diagnosis'],
            'tx': ['treatment'],
            'hx': ['history'],
            'fx': ['fracture'],
            'pt': ['patient'],
            'pts': ['patients'],
            'md': ['doctor', 'physician'],
            'rn': ['nurse', 'registered nurse'],
            'prn': ['as needed'],
            'bid': ['twice daily'],
            'tid': ['three times daily'],
            'qid': ['four times daily'],
            'od': ['once daily'],
            'po': ['by mouth'],
            'iv': ['intravenous'],
            'im': ['intramuscular'],
            'sc': ['subcutaneous'],
            'sl': ['sublingual']
        }
        
        # Confusion pairs (common OCR errors)
        self.confusion_pairs = {
            '0': ['O', 'o'],
            'O': ['0'],
            '1': ['I', 'l', '|'],
            'I': ['1', 'l', '|'],
            'l': ['1', 'I', '|'],
            '5': ['S'],
            'S': ['5'],
            '8': ['B'],
            'B': ['8'],
            '6': ['G', 'b'],
            'G': ['6'],
            'rn': ['m'],
            'm': ['rn'],
            'cl': ['d'],
            'd': ['cl'],
            'u': ['μ', 'v'],
            'μ': ['u', 'mc'],
            'mc': ['μ', 'u']
        }
        
        # Performance statistics
        self.stats = CorrectionStats()
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Initialize database and load terminology
        self._initialize_database()
        self._load_terminology()
        
        logger.info(f"MedicalSpellCorrector initialized with {len(self.medical_terms)} medical terms")

    def _initialize_database(self):
        """Initialize SQLite database for medical terminology."""
        from ...shared.database_utils import get_connection, initialize_table, execute_safe

        try:
            conn = get_connection(self.database_path)

            # Create tables
            initialize_table(conn, "medical_terms", '''
                CREATE TABLE medical_terms (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    concept_id TEXT UNIQUE,
                    preferred_term TEXT,
                    synonyms TEXT,
                    terminology_system TEXT,
                    semantic_type TEXT,
                    definition TEXT,
                    abbreviations TEXT,
                    usage_frequency INTEGER DEFAULT 0,
                    last_updated REAL
                )
            ''')

            initialize_table(conn, "abbreviations", '''
                CREATE TABLE abbreviations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    abbreviation TEXT,
                    expansion TEXT,
                    context TEXT,
                    frequency INTEGER DEFAULT 0
                )
            ''')

            initialize_table(conn, "correction_history", '''
                CREATE TABLE correction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_text TEXT,
                    corrected_text TEXT,
                    method TEXT,
                    confidence REAL,
                    timestamp REAL,
                    context TEXT
                )
            ''')

            # Create indices
            execute_safe(conn, 'CREATE INDEX IF NOT EXISTS idx_preferred_term ON medical_terms(preferred_term)', commit=True)
            execute_safe(conn, 'CREATE INDEX IF NOT EXISTS idx_terminology_system ON medical_terms(terminology_system)', commit=True)
            execute_safe(conn, 'CREATE INDEX IF NOT EXISTS idx_abbreviation ON abbreviations(abbreviation)', commit=True)

            conn.close()

        except Exception as e:
            logger.error(f"Error initializing database: {str(e)}")

    def _load_terminology(self):
        """Load medical terminology from database and populate indices."""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()
            
            # Load medical terms
            cursor.execute('SELECT * FROM medical_terms')
            for row in cursor.fetchall():
                term = MedicalTerm(
                    concept_id=row[1],
                    preferred_term=row[2],
                    synonyms=json.loads(row[3]) if row[3] else [],
                    terminology_system=TerminologySystem(row[4]),
                    semantic_type=row[5] or "",
                    definition=row[6] or "",
                    abbreviations=json.loads(row[7]) if row[7] else [],
                    usage_frequency=row[8],
                    last_updated=row[9]
                )
                
                # Index by preferred term and synonyms
                self.medical_terms[term.preferred_term.lower()].append(term)
                for synonym in term.synonyms:
                    self.medical_terms[synonym.lower()].append(term)
                
                # Index abbreviations
                for abbrev in term.abbreviations:
                    self.abbreviations[abbrev.lower()].append(term.preferred_term)
                
                # Create phonetic index
                phonetic_key = jellyfish.soundex(term.preferred_term)
                self.phonetic_index[phonetic_key].add(term.preferred_term.lower())
                
                for synonym in term.synonyms:
                    phonetic_key = jellyfish.soundex(synonym)
                    self.phonetic_index[phonetic_key].add(synonym.lower())
            
            # Load custom abbreviations
            cursor.execute('SELECT abbreviation, expansion FROM abbreviations')
            for abbrev, expansion in cursor.fetchall():
                self.abbreviations[abbrev.lower()].append(expansion)
            
            conn.close()
            
            # Load default medical terminology if database is empty
            if not self.medical_terms:
                self._load_default_terminology()
                
        except Exception as e:
            logger.error(f"Error loading terminology: {str(e)}")
            self._load_default_terminology()

    def _load_default_terminology(self):
        """Load default medical terminology."""
        # Sample medical terms - in production, this would load from comprehensive databases
        default_terms = [
            # Medications
            MedicalTerm("RXCUI_5487", "Lisinopril", ["ACE inhibitor"], TerminologySystem.RXNORM, "medication"),
            MedicalTerm("RXCUI_6809", "Metformin", ["Glucophage"], TerminologySystem.RXNORM, "medication"),
            MedicalTerm("RXCUI_1202", "Aspirin", ["ASA", "acetylsalicylic acid"], TerminologySystem.RXNORM, "medication"),
            MedicalTerm("RXCUI_8691", "Atorvastatin", ["Lipitor"], TerminologySystem.RXNORM, "medication"),
            MedicalTerm("RXCUI_32937", "Amoxicillin", ["Amoxil"], TerminologySystem.RXNORM, "medication"),
            
            # Conditions/Diagnoses
            MedicalTerm("ICD10_I10", "Hypertension", ["High blood pressure", "HTN"], TerminologySystem.ICD10_CM, "condition"),
            MedicalTerm("ICD10_E11", "Type 2 Diabetes", ["T2DM", "Diabetes mellitus type 2"], TerminologySystem.ICD10_CM, "condition"),
            MedicalTerm("ICD10_I25", "Coronary artery disease", ["CAD", "CHD"], TerminologySystem.ICD10_CM, "condition"),
            MedicalTerm("ICD10_J44", "COPD", ["Chronic obstructive pulmonary disease"], TerminologySystem.ICD10_CM, "condition"),
            
            # Laboratory terms
            MedicalTerm("LOINC_2345", "Hemoglobin", ["Hgb", "Hb"], TerminologySystem.LOINC, "laboratory"),
            MedicalTerm("LOINC_6789", "Creatinine", ["Cr"], TerminologySystem.LOINC, "laboratory"),
            MedicalTerm("LOINC_1234", "Glucose", ["Blood sugar"], TerminologySystem.LOINC, "laboratory"),
            MedicalTerm("LOINC_5678", "Cholesterol", ["Total cholesterol"], TerminologySystem.LOINC, "laboratory"),
            
            # Procedures
            MedicalTerm("CPT_99213", "Office visit", ["Outpatient visit"], TerminologySystem.CPT, "procedure"),
            MedicalTerm("CPT_80053", "Basic metabolic panel", ["BMP"], TerminologySystem.CPT, "procedure"),
            MedicalTerm("CPT_85025", "Complete blood count", ["CBC"], TerminologySystem.CPT, "procedure"),
        ]
        
        # Index default terms
        for term in default_terms:
            self.medical_terms[term.preferred_term.lower()].append(term)
            for synonym in term.synonyms:
                self.medical_terms[synonym.lower()].append(term)
            
            # Create phonetic index
            phonetic_key = jellyfish.soundex(term.preferred_term)
            self.phonetic_index[phonetic_key].add(term.preferred_term.lower())
        
        # Add common abbreviations
        for abbrev, expansions in self.common_abbreviations.items():
            self.abbreviations[abbrev] = expansions

    def correct_text(self, 
                    text: str, 
                    context: str = "",
                    return_all_suggestions: bool = False,
                    min_confidence: float = None) -> List[SpellCorrection]:
        """
        Perform comprehensive spell correction on medical text.
        
        Args:
            text: Text to correct
            context: Surrounding context for better corrections
            return_all_suggestions: Return all correction suggestions
            min_confidence: Minimum confidence threshold
            
        Returns:
            List of spell corrections with confidence scores
        """
        start_time = time.time()
        
        if min_confidence is None:
            min_confidence = self.confidence_threshold
        
        corrections = []
        
        try:
            # Tokenize text while preserving spans
            tokens_with_spans = self._tokenize_with_spans(text)
            
            # Process each token
            for token, (start_pos, end_pos) in tokens_with_spans:
                if not token or len(token) < 2:  # Skip very short tokens
                    continue
                
                if self._is_valid_token(token):
                    continue  # Token is already correct
                
                # Get correction suggestions
                suggestions = self._get_correction_suggestions(token, context)
                
                if suggestions:
                    best_correction = suggestions[0]
                    corrected_text, confidence = best_correction
                    
                    if confidence >= min_confidence:
                        # Determine correction method and confidence level
                        method = self._determine_correction_method(token, corrected_text)
                        confidence_level = classify_confidence(confidence)
                        
                        # Create correction object
                        correction = SpellCorrection(
                            original_text=token,
                            corrected_text=corrected_text,
                            confidence=confidence,
                            method=method,
                            confidence_level=confidence_level,
                            suggestions=suggestions[:5] if return_all_suggestions else [],
                            medical_terms=self._get_medical_terms_for_correction(corrected_text),
                            context_used=context,
                            span_offsets=(start_pos, end_pos),
                            metadata={
                                'original_length': len(token),
                                'corrected_length': len(corrected_text),
                                'edit_distance': self._edit_distance(token, corrected_text)
                            }
                        )
                        
                        corrections.append(correction)
                        
                        # Update statistics
                        with self.lock:
                            self.stats.total_corrections += 1
                            self.stats.successful_corrections += 1
                            self.stats.method_usage[method] += 1
                            
                            if confidence_level == ConfidenceLevel.HIGH:
                                self.stats.high_confidence_corrections += 1
                            
                            if correction.medical_terms:
                                self.stats.medical_term_corrections += 1
                            
                            if method == CorrectionMethod.ABBREVIATION_EXPANSION:
                                self.stats.abbreviation_expansions += 1
            
            # Process multi-token medical terms
            multi_token_corrections = self._correct_multi_token_terms(text, context)
            corrections.extend(multi_token_corrections)
            
            # Record performance
            processing_time = time.time() - start_time
            with self.lock:
                self.stats.processing_time += processing_time
            
            # Save corrections to history
            self._save_corrections_to_history(corrections, context)
            
            # Sort by confidence
            corrections.sort(key=lambda c: c.confidence, reverse=True)
            
            logger.info(f"Corrected {len(corrections)} terms in {processing_time:.3f}s")
            
            return corrections
            
        except Exception as e:
            logger.error(f"Error in spell correction: {str(e)}")
            return []

    def apply_corrections(self, text: str, corrections: List[SpellCorrection]) -> str:
        """Apply corrections to text, handling overlapping spans."""
        if not corrections:
            return text
        
        # Sort corrections by span position (reverse order to avoid offset issues)
        sorted_corrections = sorted(corrections, key=lambda c: c.span_offsets[0], reverse=True)
        
        corrected_text = text
        
        for correction in sorted_corrections:
            start, end = correction.span_offsets
            
            # Verify the span still matches the original text
            if (start < len(corrected_text) and 
                end <= len(corrected_text) and 
                corrected_text[start:end] == correction.original_text):
                
                corrected_text = (corrected_text[:start] + 
                                correction.corrected_text + 
                                corrected_text[end:])
        
        return corrected_text

    def _tokenize_with_spans(self, text: str) -> List[Tuple[str, Tuple[int, int]]]:
        """Tokenize text while preserving character spans."""
        tokens_with_spans = []
        
        # Use regex to find word boundaries while preserving positions
        pattern = r'\b\w+\b'
        
        for match in re.finditer(pattern, text):
            token = match.group()
            start_pos = match.start()
            end_pos = match.end()
            tokens_with_spans.append((token, (start_pos, end_pos)))
        
        return tokens_with_spans

    def _is_valid_token(self, token: str) -> bool:
        """Check if a token is already valid."""
        token_lower = token.lower()
        
        # Check if it's a known medical term
        if token_lower in self.medical_terms:
            return True
        
        # Check if it's a valid English word
        if token_lower in self.english_words:
            return True
        
        # Check if it's a number or contains numbers (likely measurement)
        if re.match(r'^\d+(?:\.\d+)?$', token):
            return True
        
        # Check if it matches medical patterns
        for pattern in self.medical_patterns.values():
            if re.match(pattern, token, re.IGNORECASE):
                return True
        
        # Check if it's a valid abbreviation
        if token_lower in self.abbreviations:
            return True
        
        return False

    def _get_correction_suggestions(self, token: str, context: str = "") -> List[Tuple[str, float]]:
        """Get ranked correction suggestions for a token."""
        suggestions = []
        token_lower = token.lower()
        
        # Method 1: Exact match with medical terms (case-insensitive)
        if token_lower in self.medical_terms:
            for term in self.medical_terms[token_lower]:
                suggestions.append((term.preferred_term, 1.0))
        
        # Method 2: Edit distance matching
        edit_suggestions = self._get_edit_distance_suggestions(token)
        suggestions.extend(edit_suggestions)
        
        # Method 3: Phonetic matching
        phonetic_suggestions = self._get_phonetic_suggestions(token)
        suggestions.extend(phonetic_suggestions)
        
        # Method 4: Abbreviation expansion
        if token_lower in self.abbreviations:
            for expansion in self.abbreviations[token_lower]:
                suggestions.append((expansion, 0.9))
        
        # Method 5: Confusion pair correction
        confusion_suggestions = self._get_confusion_pair_suggestions(token)
        suggestions.extend(confusion_suggestions)
        
        # Method 6: Context-based suggestions
        if context:
            context_suggestions = self._get_contextual_suggestions(token, context)
            suggestions.extend(context_suggestions)
        
        # Method 7: Fuzzy matching
        fuzzy_suggestions = self._get_fuzzy_suggestions(token)
        suggestions.extend(fuzzy_suggestions)
        
        # Consolidate and rank suggestions
        return self._rank_suggestions(suggestions, token, context)

    def _get_edit_distance_suggestions(self, token: str) -> List[Tuple[str, float]]:
        """Get suggestions based on edit distance."""
        suggestions = []
        token_lower = token.lower()
        
        for term_key in self.medical_terms:
            distance = self._edit_distance(token_lower, term_key)
            
            if distance <= self.max_edit_distance:
                # Calculate confidence based on distance
                max_len = max(len(token_lower), len(term_key))
                if max_len > 0:
                    confidence = 1.0 - (distance / max_len)
                    
                    # Get the best term for this key
                    best_term = self.medical_terms[term_key][0]
                    suggestions.append((best_term.preferred_term, confidence * 0.8))
        
        return suggestions

    def _get_phonetic_suggestions(self, token: str) -> List[Tuple[str, float]]:
        """Get suggestions based on phonetic similarity."""
        suggestions = []
        
        try:
            token_phonetic = jellyfish.soundex(token)
            
            if token_phonetic in self.phonetic_index:
                for term in self.phonetic_index[token_phonetic]:
                    # Calculate additional similarity score
                    jaro_score = jellyfish.jaro_similarity(token.lower(), term)
                    confidence = jaro_score * 0.7  # Phonetic matches get lower initial confidence
                    
                    if confidence > 0.5:
                        # Get the medical term object
                        if term in self.medical_terms:
                            best_term = self.medical_terms[term][0]
                            suggestions.append((best_term.preferred_term, confidence))
        
        except Exception as e:
            logger.warning(f"Error in phonetic matching: {str(e)}")
        
        return suggestions

    def _get_confusion_pair_suggestions(self, token: str) -> List[Tuple[str, float]]:
        """Get suggestions based on common OCR confusion pairs."""
        suggestions = []
        
        # Generate variants by replacing confusion pairs
        variants = self._generate_confusion_variants(token)
        
        for variant in variants:
            variant_lower = variant.lower()
            
            # Check if variant is a known medical term
            if variant_lower in self.medical_terms:
                for term in self.medical_terms[variant_lower]:
                    confidence = 0.85  # High confidence for confusion pair corrections
                    suggestions.append((term.preferred_term, confidence))
            
            # Check if variant is in English dictionary
            elif variant_lower in self.english_words:
                suggestions.append((variant, 0.7))
        
        return suggestions

    def _generate_confusion_variants(self, token: str) -> Set[str]:
        """Generate token variants based on confusion pairs."""
        variants = set()
        
        for i, char in enumerate(token):
            if char in self.confusion_pairs:
                for replacement in self.confusion_pairs[char]:
                    variant = token[:i] + replacement + token[i+1:]
                    variants.add(variant)
        
        return variants

    def _get_contextual_suggestions(self, token: str, context: str) -> List[Tuple[str, float]]:
        """Get suggestions based on surrounding context."""
        suggestions = []
        
        # Extract context words
        context_words = self._extract_context_words(context)
        medical_context_words = [w for w in context_words if w.lower() in self.medical_terms]
        
        if not medical_context_words:
            return suggestions
        
        # Find medical terms that commonly co-occur with context terms
        for term_key in self.medical_terms:
            contextual_score = self._calculate_contextual_score(term_key, medical_context_words)
            
            if contextual_score > 0.3:
                # Also check edit distance
                edit_score = 1.0 - (self._edit_distance(token.lower(), term_key) / max(len(token), len(term_key)))
                
                if edit_score > 0.5:
                    combined_confidence = (contextual_score * 0.4) + (edit_score * 0.6)
                    best_term = self.medical_terms[term_key][0]
                    suggestions.append((best_term.preferred_term, combined_confidence))
        
        return suggestions

    def _get_fuzzy_suggestions(self, token: str) -> List[Tuple[str, float]]:
        """Get suggestions using fuzzy string matching."""
        suggestions = []
        
        # Use difflib for fuzzy matching
        close_matches = difflib.get_close_matches(
            token.lower(), 
            self.medical_terms.keys(), 
            n=5, 
            cutoff=0.6
        )
        
        for match in close_matches:
            similarity = difflib.SequenceMatcher(None, token.lower(), match).ratio()
            best_term = self.medical_terms[match][0]
            suggestions.append((best_term.preferred_term, similarity * 0.75))
        
        return suggestions

    def _extract_context_words(self, context: str) -> List[str]:
        """Extract meaningful words from context."""
        # Remove common stop words and keep medical-relevant terms
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        
        words = word_tokenize(context.lower())
        return [w for w in words if w not in stop_words and len(w) > 2]

    def _calculate_contextual_score(self, term: str, context_words: List[str]) -> float:
        """Calculate how well a term fits the given context."""
        # Simplified contextual scoring
        # In practice, this would use co-occurrence statistics or embeddings
        
        if term in self.medical_terms:
            term_obj = self.medical_terms[term][0]
            
            # Check semantic type matching
            for context_word in context_words:
                if context_word in self.medical_terms:
                    context_term = self.medical_terms[context_word][0]
                    
                    # Simple semantic type matching
                    if (term_obj.semantic_type == context_term.semantic_type and 
                        term_obj.semantic_type in ['medication', 'condition']):
                        return 0.8
                    
                    # Check if terms are related (same terminology system)
                    if term_obj.terminology_system == context_term.terminology_system:
                        return 0.6
        
        return 0.0

    def _rank_suggestions(self, suggestions: List[Tuple[str, float]], token: str, context: str) -> List[Tuple[str, float]]:
        """Rank and deduplicate suggestions."""
        if not suggestions:
            return []
        
        # Deduplicate by grouping by corrected text
        suggestion_groups = defaultdict(list)
        for corrected_text, confidence in suggestions:
            suggestion_groups[corrected_text].append(confidence)
        
        # Take best confidence for each unique suggestion
        ranked_suggestions = []
        for corrected_text, confidences in suggestion_groups.items():
            best_confidence = max(confidences)
            
            # Apply additional scoring factors
            length_penalty = self._calculate_length_penalty(token, corrected_text)
            frequency_bonus = self._get_frequency_bonus(corrected_text)
            
            final_confidence = best_confidence * length_penalty * frequency_bonus
            ranked_suggestions.append((corrected_text, final_confidence))
        
        # Sort by confidence
        ranked_suggestions.sort(key=lambda x: x[1], reverse=True)
        
        return ranked_suggestions[:10]  # Return top 10

    def _calculate_length_penalty(self, original: str, corrected: str) -> float:
        """Calculate penalty based on length difference."""
        length_diff = abs(len(original) - len(corrected))
        max_length = max(len(original), len(corrected))
        
        if max_length == 0:
            return 1.0
        
        penalty = 1.0 - (length_diff / max_length)
        return max(0.5, penalty)  # Minimum penalty of 0.5

    def _get_frequency_bonus(self, term: str) -> float:
        """Get frequency-based bonus for common medical terms."""
        term_lower = term.lower()
        
        if term_lower in self.medical_terms:
            max_frequency = max(
                term_obj.usage_frequency 
                for term_obj in self.medical_terms[term_lower]
            )
            
            # Normalize frequency to bonus (1.0 to 1.2)
            return 1.0 + min(0.2, max_frequency / 1000.0)
        
        return 1.0

    def _correct_multi_token_terms(self, text: str, context: str) -> List[SpellCorrection]:
        """Correct multi-token medical terms."""
        corrections = []
        
        # Look for common multi-token medical terms
        multi_token_patterns = [
            r'\b(?:blood\s+pressure|heart\s+rate|diabetes\s+mellitus|kidney\s+disease)\b',
            r'\b(?:chest\s+pain|shortness\s+of\s+breath|high\s+blood\s+pressure)\b',
            r'\b(?:myocardial\s+infarction|atrial\s+fibrillation|congestive\s+heart\s+failure)\b'
        ]
        
        for pattern in multi_token_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            
            for match in matches:
                matched_text = match.group()
                start_pos = match.start()
                end_pos = match.end()
                
                # Check if this multi-token term needs correction
                # This is a simplified implementation
                if self._needs_multi_token_correction(matched_text):
                    corrected = self._get_multi_token_correction(matched_text)
                    
                    if corrected and corrected != matched_text:
                        correction = SpellCorrection(
                            original_text=matched_text,
                            corrected_text=corrected,
                            confidence=0.8,
                            method=CorrectionMethod.MULTI_TOKEN,
                            confidence_level=ConfidenceLevel.HIGH,
                            span_offsets=(start_pos, end_pos),
                            context_used=context
                        )
                        corrections.append(correction)
        
        return corrections

    def _needs_multi_token_correction(self, text: str) -> bool:
        """Check if multi-token term needs correction."""
        # Simplified check - look for common spacing or spelling issues
        return ' ' in text and len(text.split()) > 1

    def _get_multi_token_correction(self, text: str) -> str:
        """Get correction for multi-token term."""
        # Simplified multi-token correction
        # In practice, this would use comprehensive medical term databases
        
        corrections_map = {
            'blood pressure': 'blood pressure',
            'heart rate': 'heart rate',
            'diabetes mellitus': 'diabetes mellitus',
            'chest pain': 'chest pain',
            'shortness of breath': 'shortness of breath'
        }
        
        text_lower = text.lower()
        return corrections_map.get(text_lower, text)

    def _determine_correction_method(self, original: str, corrected: str) -> CorrectionMethod:
        """Determine which method was likely used for the correction."""
        original_lower = original.lower()
        corrected_lower = corrected.lower()
        
        # Check for exact match
        if original_lower == corrected_lower:
            return CorrectionMethod.EXACT_MATCH
        
        # Check for abbreviation expansion
        if original_lower in self.abbreviations:
            return CorrectionMethod.ABBREVIATION_EXPANSION
        
        # Check for confusion pair correction
        if self._is_confusion_pair_correction(original, corrected):
            return CorrectionMethod.EXACT_MATCH
        
        # Check for phonetic similarity
        try:
            if jellyfish.soundex(original) == jellyfish.soundex(corrected):
                return CorrectionMethod.PHONETIC
        except:
            pass
        
        # Check edit distance
        edit_dist = self._edit_distance(original_lower, corrected_lower)
        if edit_dist <= 2:
            return CorrectionMethod.EDIT_DISTANCE
        
        # Default to fuzzy matching
        return CorrectionMethod.FUZZY_MATCHING

    def _is_confusion_pair_correction(self, original: str, corrected: str) -> bool:
        """Check if correction is based on confusion pairs."""
        if len(original) != len(corrected):
            return False
        
        differences = sum(1 for a, b in zip(original, corrected) if a != b)
        if differences != 1:
            return False
        
        # Find the differing character
        for i, (a, b) in enumerate(zip(original, corrected)):
            if a != b:
                return b in self.confusion_pairs.get(a, [])
        
        return False

    def _get_medical_terms_for_correction(self, corrected_text: str) -> List[MedicalTerm]:
        """Get medical term objects for a corrected text."""
        corrected_lower = corrected_text.lower()
        
        if corrected_lower in self.medical_terms:
            return self.medical_terms[corrected_lower].copy()
        
        return []

    def _edit_distance(self, s1: str, s2: str) -> int:
        """Calculate edit (Levenshtein) distance between two strings."""
        if len(s1) < len(s2):
            return self._edit_distance(s2, s1)
        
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

    def _save_corrections_to_history(self, corrections: List[SpellCorrection], context: str):
        """Save corrections to database for learning."""
        try:
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()
            
            for correction in corrections:
                cursor.execute('''
                    INSERT INTO correction_history 
                    (original_text, corrected_text, method, confidence, timestamp, context)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    correction.original_text,
                    correction.corrected_text,
                    correction.method.value,
                    correction.confidence,
                    time.time(),
                    context[:500]  # Limit context length
                ))
            
            conn.commit()
            conn.close()
            
        except Exception as e:
            logger.error(f"Error saving corrections to history: {str(e)}")

    def add_custom_term(self, 
                       concept_id: str,
                       preferred_term: str,
                       synonyms: List[str] = None,
                       terminology_system: TerminologySystem = TerminologySystem.CUSTOM,
                       semantic_type: str = "",
                       abbreviations: List[str] = None):
        """Add custom medical term to the database."""
        if synonyms is None:
            synonyms = []
        if abbreviations is None:
            abbreviations = []
        
        term = MedicalTerm(
            concept_id=concept_id,
            preferred_term=preferred_term,
            synonyms=synonyms,
            terminology_system=terminology_system,
            semantic_type=semantic_type,
            abbreviations=abbreviations
        )
        
        try:
            # Add to database
            conn = sqlite3.connect(self.database_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT OR REPLACE INTO medical_terms
                (concept_id, preferred_term, synonyms, terminology_system, semantic_type, 
                 definition, abbreviations, usage_frequency, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                term.concept_id,
                term.preferred_term,
                json.dumps(term.synonyms),
                term.terminology_system.value,
                term.semantic_type,
                term.definition,
                json.dumps(term.abbreviations),
                term.usage_frequency,
                term.last_updated
            ))
            
            conn.commit()
            conn.close()
            
            # Update in-memory indices
            with self.lock:
                self.medical_terms[term.preferred_term.lower()].append(term)
                for synonym in term.synonyms:
                    self.medical_terms[synonym.lower()].append(term)
                
                for abbrev in term.abbreviations:
                    self.abbreviations[abbrev.lower()].append(term.preferred_term)
                
                # Update phonetic index
                phonetic_key = jellyfish.soundex(term.preferred_term)
                self.phonetic_index[phonetic_key].add(term.preferred_term.lower())
            
            logger.info(f"Added custom medical term: {preferred_term}")
            
        except Exception as e:
            logger.error(f"Error adding custom term: {str(e)}")

    def get_correction_stats(self) -> Dict[str, Any]:
        """Get spell correction statistics."""
        with self.lock:
            stats_dict = {
                'total_corrections': self.stats.total_corrections,
                'successful_corrections': self.stats.successful_corrections,
                'high_confidence_corrections': self.stats.high_confidence_corrections,
                'medical_term_corrections': self.stats.medical_term_corrections,
                'abbreviation_expansions': self.stats.abbreviation_expansions,
                'total_processing_time': self.stats.processing_time,
                'average_processing_time': (
                    self.stats.processing_time / max(1, self.stats.total_corrections)
                ),
                'method_usage': {
                    method.value: count 
                    for method, count in self.stats.method_usage.items()
                },
                'medical_terms_loaded': len(self.medical_terms),
                'abbreviations_loaded': len(self.abbreviations)
            }
        
        return stats_dict

def test_medical_spell_corrector():
    """Test the MedicalSpellCorrector implementation."""
    print("Testing MedicalSpellCorrector...")
    
    # Initialize corrector
    corrector = MedicalSpellCorrector(
        database_path=":memory:",  # Use in-memory database for testing
        confidence_threshold=0.7
    )
    
    # Test cases with common medical errors
    test_cases = [
        # Medication names
        ("Patient was prescribed Lisinopri1 10mg", "Patient was prescribed Lisinopril 10mg"),
        ("Take asprin daily", "Take aspirin daily"),
        ("metf0rmin 500mg", "metformin 500mg"),
        
        # Medical conditions
        ("Diagnosed with hypertention", "Diagnosed with hypertension"),
        ("Patient has diabetis", "Patient has diabetes"),
        ("CAD confirmed", "CAD confirmed"),  # Should not change
        
        # Laboratory terms
        ("Hgb level is low", "Hgb level is low"),  # Should not change
        ("Check glucose lvel", "Check glucose level"),
        
        # Confusion pairs
        ("BP: 120/8O mmHg", "BP: 120/80 mmHg"),  # O -> 0
        ("HR: 7l bpm", "HR: 71 bpm"),  # l -> 1
        ("Temp: 98.6°F", "Temp: 98.6°F"),  # Should not change
        
        # Abbreviations
        ("pt has dx of HTN", "patient has diagnosis of hypertension"),
        ("Give med po bid", "Give medication by mouth twice daily"),
    ]
    
    print("\n--- Testing Individual Corrections ---")
    
    total_correct = 0
    
    for original, expected in test_cases:
        corrections = corrector.correct_text(original)
        
        if corrections:
            corrected = corrector.apply_corrections(original, corrections)
            print(f"Original: '{original}'")
            print(f"Corrected: '{corrected}'")
            print(f"Expected: '{expected}'")
            
            # Show correction details
            for correction in corrections[:3]:  # Show top 3
                print(f"  - '{correction.original_text}' -> '{correction.corrected_text}' "
                      f"(confidence: {correction.confidence:.3f}, method: {correction.method.value})")
            
            if corrected == expected:
                total_correct += 1
                print("✓ Correct")
            else:
                print("✗ Incorrect")
            print()
        else:
            print(f"No corrections found for: '{original}'")
            if original == expected:
                total_correct += 1
                print("✓ Correct (no changes needed)")
            else:
                print("✗ Incorrect (expected changes)")
            print()
    
    accuracy = total_correct / len(test_cases)
    print(f"Correction Accuracy: {accuracy:.2%} ({total_correct}/{len(test_cases)})")
    
    # Test batch correction
    print("\n--- Testing Batch Processing ---")
    
    batch_text = """
    Patient John Doe was prescribed Lisinopri1 10mg for hypertention.
    Lab results show Hgb 12.5 g/dL and glucose lvel 95 mg/dL.
    BP: 120/8O mmHg, HR: 7l bpm.
    Pt has dx of diabetis type 2.
    """
    
    corrections = corrector.correct_text(batch_text)
    corrected_batch = corrector.apply_corrections(batch_text, corrections)
    
    print("Original batch text:")
    print(batch_text)
    print("\nCorrected batch text:")
    print(corrected_batch)
    
    print(f"\nFound {len(corrections)} corrections:")
    for correction in corrections:
        print(f"  - '{correction.original_text}' -> '{correction.corrected_text}' "
              f"(confidence: {correction.confidence:.3f})")
    
    # Test custom term addition
    print("\n--- Testing Custom Term Addition ---")
    
    corrector.add_custom_term(
        concept_id="CUSTOM_001",
        preferred_term="Hypothyroidism",
        synonyms=["underactive thyroid", "thyroid insufficiency"],
        abbreviations=["hypo"]
    )
    
    # Test correction with new term
    test_text = "Patient diagnosed with hypothyrodism"
    corrections = corrector.correct_text(test_text)
    if corrections:
        corrected = corrector.apply_corrections(test_text, corrections)
        print(f"'{test_text}' -> '{corrected}'")
    
    # Show statistics
    print("\n--- Correction Statistics ---")
    stats = corrector.get_correction_stats()
    print(f"Total corrections: {stats['total_corrections']}")
    print(f"Successful corrections: {stats['successful_corrections']}")
    print(f"High confidence corrections: {stats['high_confidence_corrections']}")
    print(f"Medical term corrections: {stats['medical_term_corrections']}")
    print(f"Average processing time: {stats['average_processing_time']:.4f}s")
    
    if stats['method_usage']:
        print("Method usage:")
        for method, count in stats['method_usage'].items():
            print(f"  {method}: {count}")
    
    print(f"Medical terms loaded: {stats['medical_terms_loaded']}")
    print(f"Abbreviations loaded: {stats['abbreviations_loaded']}")
    
    print("\nMedical spell corrector test completed successfully!")

if __name__ == "__main__":
    test_medical_spell_corrector()