"""
Advanced OCR Confusion Pair Correction for Healthcare Documents

This module provides specialized correction of common OCR confusion pairs that occur
in medical documents, particularly focusing on character-level misrecognitions that
impact medical information accuracy.

Features:
- Character-level confusion pair correction (0/O, 1/I/l, 5/S, 8/B, etc.)
- Context-aware correction using medical terminology
- Statistical confidence scoring for corrections
- Field-specific correction rules for MRN, dosages, measurements
- Training data collection from correction history
- Performance analytics and false positive detection
"""

import re
import json
import sqlite3
import logging
from typing import Dict, List, Tuple, Optional, Set, NamedTuple, Union
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter
import threading
from contextlib import contextmanager


class ConfusionPair(NamedTuple):
    """Represents a character confusion pair with metadata"""
    wrong_char: str
    correct_char: str
    confidence: float
    context_type: str  # 'numeric', 'alpha', 'mixed', 'medical'
    frequency: int


@dataclass
class CorrectionCandidate:
    """Represents a potential character correction"""
    original_char: str
    corrected_char: str
    position: int
    confidence: float
    context: str
    field_type: Optional[str] = None
    medical_term: Optional[str] = None


@dataclass
class ConfusionCorrectionResult:
    """Result of confusion pair correction process"""
    original_text: str
    corrected_text: str
    corrections: List[CorrectionCandidate]
    confidence: float
    field_type: Optional[str] = None
    processing_time: float = 0.0


class ContextType:
    """Context types for confusion pair analysis"""
    NUMERIC = "numeric"
    ALPHABETIC = "alphabetic" 
    MIXED = "mixed"
    MEDICAL_TERM = "medical"
    IDENTIFIER = "identifier"
    MEASUREMENT = "measurement"
    DATE = "date"
    PHONE = "phone"


class ConfusionPairCorrector:
    """
    Advanced OCR confusion pair correction system for healthcare documents
    
    Handles common OCR errors like:
    - 0 ↔ O (zero vs letter O)
    - 1 ↔ I ↔ l (one vs uppercase i vs lowercase L)
    - 5 ↔ S (five vs letter S)
    - 8 ↔ B (eight vs letter B)
    - 6 ↔ G (six vs letter G)
    - 2 ↔ Z (two vs letter Z)
    - And many more medical-specific patterns
    """
    
    def __init__(self, database_path: str = "confusion_corrections.db",
                 confidence_threshold: float = 0.7,
                 enable_learning: bool = True,
                 medical_terms_file: Optional[str] = None):
        """
        Initialize confusion pair corrector
        
        Args:
            database_path: Path to SQLite database for storing corrections
            confidence_threshold: Minimum confidence for applying corrections
            enable_learning: Whether to learn from correction patterns
            medical_terms_file: Optional file with medical terminology
        """
        self.database_path = database_path
        self.confidence_threshold = confidence_threshold
        self.enable_learning = enable_learning
        self.medical_terms = set()
        self._lock = threading.Lock()
        
        # Initialize confusion pair rules
        self.confusion_pairs = self._initialize_confusion_pairs()
        
        # Context patterns for different field types
        self.context_patterns = {
            ContextType.NUMERIC: re.compile(r'^\d+$'),
            ContextType.ALPHABETIC: re.compile(r'^[a-zA-Z]+$'),
            ContextType.MIXED: re.compile(r'^[a-zA-Z0-9]+$'),
            ContextType.MEDICAL_TERM: re.compile(r'^[a-zA-Z][a-zA-Z\-\.]*$'),
            ContextType.IDENTIFIER: re.compile(r'^[A-Z0-9\-]+$'),
            ContextType.MEASUREMENT: re.compile(r'^\d+\.?\d*\s*[a-zA-Z]+$'),
            ContextType.DATE: re.compile(r'^\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}$'),
            ContextType.PHONE: re.compile(r'^[\(\)\d\-\s\.]+$')
        }
        
        # Field-specific correction rules
        self.field_rules = {
            'mrn': {'prefer_numeric': True, 'length_range': (6, 12)},
            'dosage': {'preserve_decimal': True, 'units_required': True},
            'date': {'date_format': True, 'numeric_separators': True},
            'phone': {'numeric_only': True, 'length_check': True},
            'name': {'alphabetic_preferred': True, 'capitalization': True}
        }
        
        # Statistics tracking
        self.stats = {
            'corrections_applied': 0,
            'false_positives': 0,
            'true_positives': 0,
            'skipped_low_confidence': 0,
            'by_confusion_pair': defaultdict(int),
            'by_context_type': defaultdict(int)
        }
        
        # Load medical terms if provided
        if medical_terms_file and Path(medical_terms_file).exists():
            self._load_medical_terms(medical_terms_file)
        
        # Initialize database
        self._initialize_database()
        
        logging.info(f"ConfusionPairCorrector initialized with {len(self.confusion_pairs)} confusion pairs")
    
    def _initialize_confusion_pairs(self) -> Dict[str, List[ConfusionPair]]:
        """Initialize comprehensive confusion pair database"""
        pairs = defaultdict(list)
        
        # Common OCR confusion pairs with context-specific rules
        confusion_data = [
            # Digit confusions
            ('0', 'O', 0.85, ContextType.NUMERIC, 1000),
            ('O', '0', 0.80, ContextType.IDENTIFIER, 800),
            ('1', 'I', 0.90, ContextType.NUMERIC, 1200),
            ('I', '1', 0.85, ContextType.IDENTIFIER, 900),
            ('1', 'l', 0.75, ContextType.NUMERIC, 600),
            ('l', '1', 0.70, ContextType.MIXED, 500),
            ('5', 'S', 0.80, ContextType.NUMERIC, 700),
            ('S', '5', 0.75, ContextType.MIXED, 600),
            ('8', 'B', 0.85, ContextType.NUMERIC, 800),
            ('B', '8', 0.80, ContextType.MIXED, 700),
            ('6', 'G', 0.75, ContextType.NUMERIC, 400),
            ('G', '6', 0.70, ContextType.MIXED, 350),
            ('2', 'Z', 0.70, ContextType.NUMERIC, 300),
            ('Z', '2', 0.65, ContextType.MIXED, 250),
            ('9', 'g', 0.65, ContextType.NUMERIC, 200),
            ('g', '9', 0.60, ContextType.MIXED, 180),
            
            # Letter confusions
            ('rn', 'm', 0.85, ContextType.MEDICAL_TERM, 500),  # 'rn' often misread as 'm'
            ('m', 'rn', 0.80, ContextType.MEDICAL_TERM, 450),
            ('cl', 'd', 0.75, ContextType.MEDICAL_TERM, 300),  # 'cl' misread as 'd'
            ('d', 'cl', 0.70, ContextType.MEDICAL_TERM, 280),
            ('vv', 'w', 0.80, ContextType.MEDICAL_TERM, 200),
            ('w', 'vv', 0.75, ContextType.MEDICAL_TERM, 180),
            ('u', 'μ', 0.90, ContextType.MEASUREMENT, 400),    # Micro symbol
            ('μ', 'u', 0.85, ContextType.MEASUREMENT, 350),
            ('mc', 'μ', 0.85, ContextType.MEASUREMENT, 300),
            ('ug', 'μg', 0.90, ContextType.MEASUREMENT, 350),
            
            # Punctuation and symbols
            ('.', ',', 0.60, ContextType.NUMERIC, 100),
            (',', '.', 0.55, ContextType.NUMERIC, 90),
            ('°', '0', 0.75, ContextType.MEASUREMENT, 150),
            ('0', '°', 0.70, ContextType.MEASUREMENT, 140),
            
            # Medical-specific confusions
            ('Cl', 'CI', 0.80, ContextType.MEDICAL_TERM, 200),  # Chloride
            ('CI', 'Cl', 0.75, ContextType.MEDICAL_TERM, 180),
            ('H+', 'H1', 0.85, ContextType.MEDICAL_TERM, 100),
            ('mg', 'rng', 0.90, ContextType.MEASUREMENT, 250),
            ('rng', 'mg', 0.95, ContextType.MEASUREMENT, 300),
            ('ml', 'rnl', 0.90, ContextType.MEASUREMENT, 200),
            ('rnl', 'ml', 0.95, ContextType.MEASUREMENT, 250),
        ]
        
        for wrong, correct, confidence, context, freq in confusion_data:
            pairs[wrong].append(ConfusionPair(wrong, correct, confidence, context, freq))
        
        return pairs
    
    def _load_medical_terms(self, filepath: str) -> None:
        """Load medical terms from file for context validation"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    term = line.strip().lower()
                    if term and len(term) > 2:
                        self.medical_terms.add(term)
            logging.info(f"Loaded {len(self.medical_terms)} medical terms")
        except Exception as e:
            logging.error(f"Failed to load medical terms: {e}")
    
    def _initialize_database(self) -> None:
        """Initialize SQLite database for tracking corrections"""
        from ...shared.database_utils import get_connection, initialize_table, execute_safe

        conn = get_connection(self.database_path)

        initialize_table(conn, "confusion_corrections", '''
            CREATE TABLE confusion_corrections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                original_text TEXT NOT NULL,
                corrected_text TEXT NOT NULL,
                confusion_pair TEXT NOT NULL,
                position INTEGER NOT NULL,
                context_type TEXT NOT NULL,
                field_type TEXT,
                confidence REAL NOT NULL,
                timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                validated BOOLEAN DEFAULT FALSE,
                false_positive BOOLEAN DEFAULT FALSE
            )
        ''')

        initialize_table(conn, "confusion_pair_stats", '''
            CREATE TABLE confusion_pair_stats (
                pair TEXT PRIMARY KEY,
                total_corrections INTEGER DEFAULT 0,
                true_positives INTEGER DEFAULT 0,
                false_positives INTEGER DEFAULT 0,
                last_updated DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        execute_safe(conn, "CREATE INDEX IF NOT EXISTS idx_confusion_pair ON confusion_corrections(confusion_pair)", commit=True)
        execute_safe(conn, "CREATE INDEX IF NOT EXISTS idx_timestamp ON confusion_corrections(timestamp)", commit=True)

        conn.close()
    
    def correct_confusion_pairs(self, text: str, field_type: Optional[str] = None,
                               context: str = "") -> ConfusionCorrectionResult:
        """
        Correct OCR confusion pairs in text
        
        Args:
            text: Input text to correct
            field_type: Type of field (mrn, dosage, name, etc.)
            context: Additional context for better correction decisions
            
        Returns:
            ConfusionCorrectionResult with corrections applied
        """
        start_time = datetime.now()
        
        if not text or not text.strip():
            return ConfusionCorrectionResult(text, text, [], 1.0, field_type)
        
        original_text = text
        corrections = []
        current_text = text
        
        # Analyze context type
        context_type = self._determine_context_type(text, field_type)
        
        # Find all potential corrections
        candidates = self._find_correction_candidates(current_text, context_type, field_type)
        
        # Apply high-confidence corrections
        applied_corrections = []
        for candidate in sorted(candidates, key=lambda x: x.confidence, reverse=True):
            if candidate.confidence >= self.confidence_threshold:
                # Apply correction
                char_list = list(current_text)
                if candidate.position < len(char_list):
                    char_list[candidate.position] = candidate.corrected_char
                    new_text = ''.join(char_list)
                    
                    # Validate correction makes sense
                    if self._validate_correction(original_text, new_text, candidate, field_type):
                        current_text = new_text
                        applied_corrections.append(candidate)
                        self.stats['corrections_applied'] += 1
                        self.stats['by_confusion_pair'][f"{candidate.original_char}→{candidate.corrected_char}"] += 1
                        
                        # Store in database if learning enabled
                        if self.enable_learning:
                            self._store_correction(original_text, current_text, candidate, context_type, field_type)
        
        # Calculate overall confidence
        overall_confidence = self._calculate_overall_confidence(applied_corrections, original_text)
        
        processing_time = (datetime.now() - start_time).total_seconds()
        
        return ConfusionCorrectionResult(
            original_text=original_text,
            corrected_text=current_text,
            corrections=applied_corrections,
            confidence=overall_confidence,
            field_type=field_type,
            processing_time=processing_time
        )
    
    def _determine_context_type(self, text: str, field_type: Optional[str]) -> str:
        """Determine the context type of the text"""
        if field_type:
            if field_type in ['mrn', 'patient_id']:
                return ContextType.IDENTIFIER
            elif field_type in ['dosage', 'measurement']:
                return ContextType.MEASUREMENT
            elif field_type == 'date':
                return ContextType.DATE
            elif field_type == 'phone':
                return ContextType.PHONE
            elif field_type == 'name':
                return ContextType.ALPHABETIC
        
        # Pattern-based detection
        for context_type, pattern in self.context_patterns.items():
            if pattern.match(text.strip()):
                return context_type
        
        # Check if it's a medical term
        if text.lower().strip() in self.medical_terms:
            return ContextType.MEDICAL_TERM
        
        # Default to mixed
        return ContextType.MIXED
    
    def _find_correction_candidates(self, text: str, context_type: str, 
                                  field_type: Optional[str]) -> List[CorrectionCandidate]:
        """Find all potential character corrections in the text"""
        candidates = []
        
        for i, char in enumerate(text):
            if char in self.confusion_pairs:
                for pair in self.confusion_pairs[char]:
                    # Check if this confusion pair applies to current context
                    if self._is_pair_applicable(pair, context_type, field_type):
                        # Calculate context-specific confidence
                        confidence = self._calculate_context_confidence(
                            pair, text, i, context_type, field_type
                        )
                        
                        candidate = CorrectionCandidate(
                            original_char=char,
                            corrected_char=pair.correct_char,
                            position=i,
                            confidence=confidence,
                            context=text[max(0, i-3):i+4],
                            field_type=field_type
                        )
                        
                        candidates.append(candidate)
        
        return candidates
    
    def _is_pair_applicable(self, pair: ConfusionPair, context_type: str, 
                           field_type: Optional[str]) -> bool:
        """Check if confusion pair applies to current context"""
        # Context type matching
        if pair.context_type == context_type:
            return True
        
        # Field-specific rules
        if field_type:
            rules = self.field_rules.get(field_type, {})
            
            if field_type == 'mrn' and rules.get('prefer_numeric'):
                return pair.context_type == ContextType.NUMERIC or context_type == ContextType.IDENTIFIER
            
            if field_type == 'dosage' and rules.get('units_required'):
                return pair.context_type == ContextType.MEASUREMENT
            
            if field_type == 'name' and rules.get('alphabetic_preferred'):
                return pair.context_type == ContextType.ALPHABETIC
        
        # General applicability
        return pair.context_type in [ContextType.MIXED, context_type]
    
    def _calculate_context_confidence(self, pair: ConfusionPair, text: str, position: int,
                                    context_type: str, field_type: Optional[str]) -> float:
        """Calculate confidence based on context analysis"""
        base_confidence = pair.confidence
        
        # Get surrounding context
        context_window = 5
        start = max(0, position - context_window)
        end = min(len(text), position + context_window + 1)
        context = text[start:end]
        
        # Context type boost
        if pair.context_type == context_type:
            base_confidence *= 1.2
        
        # Field-specific adjustments
        if field_type:
            if field_type == 'mrn':
                # In MRN, prefer digits
                if pair.correct_char.isdigit():
                    base_confidence *= 1.3
            elif field_type == 'dosage':
                # In dosage, prefer proper units
                if pair.wrong_char in ['rng', 'rnl'] and pair.correct_char in ['mg', 'ml']:
                    base_confidence *= 1.4
            elif field_type == 'name':
                # In names, prefer letters
                if pair.correct_char.isalpha():
                    base_confidence *= 1.2
        
        # Medical term validation
        if context_type == ContextType.MEDICAL_TERM:
            # Create test correction
            test_chars = list(text)
            if position < len(test_chars):
                test_chars[position] = pair.correct_char
                test_word = ''.join(test_chars).lower()
                if test_word in self.medical_terms:
                    base_confidence *= 1.5
        
        # Frequency-based adjustment
        if pair.frequency > 500:
            base_confidence *= 1.1
        elif pair.frequency < 100:
            base_confidence *= 0.9
        
        # Ensure confidence stays within bounds
        return min(1.0, max(0.0, base_confidence))
    
    def _validate_correction(self, original: str, corrected: str, 
                           candidate: CorrectionCandidate, field_type: Optional[str]) -> bool:
        """Validate that correction improves the text"""
        # Basic validation
        if original == corrected:
            return False
        
        # Field-specific validation
        if field_type:
            rules = self.field_rules.get(field_type, {})
            
            if field_type == 'mrn' and rules.get('length_range'):
                min_len, max_len = rules['length_range']
                if not (min_len <= len(corrected) <= max_len):
                    return False
            
            if field_type == 'date' and rules.get('date_format'):
                # Ensure correction maintains date-like format
                if not re.match(r'^\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}$', corrected):
                    return False
        
        # Check if correction creates valid medical term
        if corrected.lower() in self.medical_terms:
            return True
        
        # Pattern consistency check
        if candidate.field_type == 'phone':
            # Ensure phone numbers remain numeric-compatible
            phone_pattern = re.compile(r'^[\(\)\d\-\s\.]+$')
            return phone_pattern.match(corrected)
        
        return True
    
    def _calculate_overall_confidence(self, corrections: List[CorrectionCandidate], 
                                    original_text: str) -> float:
        """Calculate overall confidence in the correction process"""
        if not corrections:
            return 1.0  # No corrections needed
        
        # Weighted average of correction confidences
        total_weight = 0
        weighted_confidence = 0
        
        for correction in corrections:
            weight = 1.0
            if correction.field_type:
                weight = 1.5  # Higher weight for field-specific corrections
            
            weighted_confidence += correction.confidence * weight
            total_weight += weight
        
        if total_weight > 0:
            avg_confidence = weighted_confidence / total_weight
        else:
            avg_confidence = 0.5
        
        # Adjust based on number of corrections relative to text length
        correction_ratio = len(corrections) / len(original_text) if original_text else 0
        if correction_ratio > 0.3:  # Too many corrections might indicate false positives
            avg_confidence *= 0.8
        
        return min(1.0, max(0.0, avg_confidence))
    
    def _store_correction(self, original: str, corrected: str, candidate: CorrectionCandidate,
                         context_type: str, field_type: Optional[str]) -> None:
        """Store correction in database for learning"""
        try:
            with sqlite3.connect(self.database_path) as conn:
                conn.execute('''
                    INSERT INTO confusion_corrections 
                    (original_text, corrected_text, confusion_pair, position, 
                     context_type, field_type, confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                ''', (original, corrected, f"{candidate.original_char}→{candidate.corrected_char}",
                     candidate.position, context_type, field_type, candidate.confidence))
                
                # Update statistics
                conn.execute('''
                    INSERT OR REPLACE INTO confusion_pair_stats (pair, total_corrections, last_updated)
                    VALUES (?, COALESCE((SELECT total_corrections FROM confusion_pair_stats WHERE pair = ?) + 1, 1), ?)
                ''', (f"{candidate.original_char}→{candidate.corrected_char}",
                     f"{candidate.original_char}→{candidate.corrected_char}", datetime.now()))
        except Exception as e:
            logging.error(f"Failed to store correction: {e}")
    
    def get_correction_statistics(self) -> Dict:
        """Get comprehensive correction statistics"""
        with self._lock:
            stats = self.stats.copy()
            
            # Add database statistics
            try:
                with sqlite3.connect(self.database_path) as conn:
                    cursor = conn.cursor()
                    
                    # Total corrections in database
                    cursor.execute("SELECT COUNT(*) FROM confusion_corrections")
                    stats['total_corrections_stored'] = cursor.fetchone()[0]
                    
                    # Top confusion pairs
                    cursor.execute('''
                        SELECT confusion_pair, COUNT(*) as count 
                        FROM confusion_corrections 
                        GROUP BY confusion_pair 
                        ORDER BY count DESC 
                        LIMIT 10
                    ''')
                    stats['top_confusion_pairs'] = dict(cursor.fetchall())
                    
                    # Accuracy metrics
                    cursor.execute('''
                        SELECT 
                            SUM(CASE WHEN validated AND NOT false_positive THEN 1 ELSE 0 END) as true_positives,
                            SUM(CASE WHEN false_positive THEN 1 ELSE 0 END) as false_positives,
                            COUNT(*) as total
                        FROM confusion_corrections 
                        WHERE validated IS NOT NULL
                    ''')
                    accuracy_data = cursor.fetchone()
                    if accuracy_data and accuracy_data[2] > 0:
                        stats['precision'] = accuracy_data[0] / accuracy_data[2]
                        stats['false_positive_rate'] = accuracy_data[1] / accuracy_data[2]
            
            except Exception as e:
                logging.error(f"Failed to get database statistics: {e}")
            
            return stats
    
    def train_from_corrections(self, validated_corrections: List[Tuple[str, str, bool]]) -> None:
        """
        Train the corrector from validated corrections
        
        Args:
            validated_corrections: List of (original, corrected, is_correct) tuples
        """
        if not self.enable_learning:
            return
        
        for original, corrected, is_correct in validated_corrections:
            try:
                with sqlite3.connect(self.database_path) as conn:
                    # Find matching correction in database
                    cursor = conn.cursor()
                    cursor.execute('''
                        UPDATE confusion_corrections 
                        SET validated = TRUE, false_positive = ?
                        WHERE original_text = ? AND corrected_text = ?
                    ''', (not is_correct, original, corrected))
                    
                    # Update pair statistics
                    if is_correct:
                        self.stats['true_positives'] += 1
                    else:
                        self.stats['false_positives'] += 1
                        
            except Exception as e:
                logging.error(f"Failed to update validation: {e}")
    
    def export_corrections_for_review(self, limit: int = 100) -> List[Dict]:
        """Export recent corrections for human review"""
        corrections = []
        
        try:
            with sqlite3.connect(self.database_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT original_text, corrected_text, confusion_pair, 
                           context_type, field_type, confidence, timestamp
                    FROM confusion_corrections 
                    WHERE validated IS NULL
                    ORDER BY timestamp DESC 
                    LIMIT ?
                ''', (limit,))
                
                for row in cursor.fetchall():
                    corrections.append({
                        'original': row[0],
                        'corrected': row[1],
                        'pair': row[2],
                        'context': row[3],
                        'field_type': row[4],
                        'confidence': row[5],
                        'timestamp': row[6]
                    })
                    
        except Exception as e:
            logging.error(f"Failed to export corrections: {e}")
        
        return corrections


def test_confusion_pair_corrector():
    """Test the confusion pair corrector with medical examples"""
    corrector = ConfusionPairCorrector(database_path=":memory:")
    
    test_cases = [
        # MRN corrections
        ("MRN: l23456O", "mrn", "MRN: 1234560"),  # l→1, O→0
        ("Patient ID: 8l5432l", "mrn", "Patient ID: 8154321"),  # Multiple corrections
        
        # Dosage corrections
        ("Take 5rng twice daily", "dosage", "Take 5mg twice daily"),  # rng→mg
        ("Administer 2Srnl IV", "dosage", "Administer 25ml IV"),  # S→5, rnl→ml
        ("Dose: lOO μg", "dosage", "Dose: 100 μg"),  # l→1, O→0
        
        # Medical terms
        ("Patient has hypertenslon", "medical", "Patient has hypertension"),  # l→i
        ("Dlabetes mellitus", "medical", "Diabetes mellitus"),  # Dl→Di
        
        # Phone numbers
        ("Phone: (5l5) 123-4567", "phone", "Phone: (515) 123-4567"),  # l→1
        
        # Measurements
        ("BP: l2O/8O mmHg", "measurement", "BP: 120/80 mmHg"),  # l→1, O→0
        ("Weight: 7O.5 kg", "measurement", "Weight: 70.5 kg"),  # O→0
        
        # Complex cases
        ("Prescripe lOOrng of Ibuprofn", "medical", "Prescribe 100mg of Ibuprofen")
    ]
    
    print("=== Confusion Pair Corrector Test ===\n")
    
    for original, field_type, expected in test_cases:
        result = corrector.correct_confusion_pairs(original, field_type)
        
        print(f"Original:  {original}")
        print(f"Corrected: {result.corrected_text}")
        print(f"Expected:  {expected}")
        print(f"Field Type: {field_type}")
        print(f"Confidence: {result.confidence:.2f}")
        print(f"Corrections Applied: {len(result.corrections)}")
        
        if result.corrections:
            print("Corrections:")
            for correction in result.corrections:
                print(f"  Position {correction.position}: '{correction.original_char}' → '{correction.corrected_char}' (conf: {correction.confidence:.2f})")
        
        print(f"Match Expected: {'✓' if result.corrected_text == expected else '✗'}")
        print("-" * 50)
    
    # Test statistics
    print("\n=== Correction Statistics ===")
    stats = corrector.get_correction_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print(f"\nTest completed. Processed {len(test_cases)} test cases.")


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Run tests
    test_confusion_pair_corrector()