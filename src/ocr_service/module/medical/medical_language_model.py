"""
Medical Language Model Integration for Context-Aware OCR Corrections

This module integrates medical language models for intelligent, context-aware correction
of OCR errors in healthcare documents. It combines multiple approaches including
transformer-based models, medical vocabulary validation, and contextual analysis.

Features:
- Transformer-based medical language models (BioBERT, ClinicalBERT, etc.)
- Context-aware spell correction using medical terminology
- Semantic similarity analysis for correction validation
- Medical entity recognition for context understanding
- Confidence scoring based on medical knowledge
- Integration with existing OCR correction pipeline
"""

import re
import json
import logging
import sqlite3
from typing import Dict, List, Tuple, Optional, Set, NamedTuple, Union, Any
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter
import threading
import numpy as np
from contextlib import contextmanager

try:
    from transformers import (
        AutoTokenizer, AutoModel, AutoModelForMaskedLM,
        pipeline, BertTokenizer, BertForMaskedLM
    )
    import torch
    import torch.nn.functional as F
    from sklearn.metrics.pairwise import cosine_similarity
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers library not available. Medical LM features will be limited.")

try:
    import spacy
    from spacy import displacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logging.warning("spaCy not available. NER features will be limited.")


@dataclass
class MedicalContext:
    """Medical context information for language model processing"""
    document_type: str  # 'lab_report', 'prescription', 'discharge_summary', etc.
    section: str  # 'diagnosis', 'medications', 'vitals', etc.
    entities: List[str]  # Medical entities found in surrounding text
    terminology_domain: str  # 'cardiology', 'oncology', 'general', etc.
    confidence: float = 0.0


@dataclass
class LanguageModelCorrection:
    """Result from medical language model correction"""
    original_word: str
    corrected_word: str
    position: int
    confidence: float
    reasoning: str  # Explanation of why correction was suggested
    alternatives: List[str]  # Alternative corrections
    medical_context: Optional[MedicalContext] = None


@dataclass
class ContextualCorrectionResult:
    """Complete result from contextual correction process"""
    original_text: str
    corrected_text: str
    corrections: List[LanguageModelCorrection]
    overall_confidence: float
    processing_time: float = 0.0
    model_used: str = ""


class ModelType:
    """Available medical language model types"""
    BIOBERT = "biobert"
    CLINICALBERT = "clinical-bert"
    BLUEBERT = "bluebert"
    SCIBERT = "scibert"
    BERT_BASE = "bert-base"
    CUSTOM = "custom"


class SectionType:
    """Medical document sections"""
    DIAGNOSIS = "diagnosis"
    MEDICATIONS = "medications"
    ALLERGIES = "allergies"
    VITALS = "vitals"
    LAB_RESULTS = "lab_results"
    PROCEDURES = "procedures"
    HISTORY = "history"
    CHIEF_COMPLAINT = "chief_complaint"
    ASSESSMENT = "assessment"
    PLAN = "plan"


class MedicalLanguageModel:
    """
    Medical language model for context-aware OCR corrections
    
    Integrates transformer-based models with medical knowledge for intelligent
    correction of OCR errors in healthcare documents.
    """
    
    def __init__(self, 
                 model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
                 device: str = "auto",
                 confidence_threshold: float = 0.75,
                 max_sequence_length: int = 512,
                 medical_vocab_file: Optional[str] = None,
                 enable_gpu: bool = True):
        """
        Initialize medical language model
        
        Args:
            model_name: Name of the transformer model to use
            device: Device to run model on ('cpu', 'cuda', 'auto')
            confidence_threshold: Minimum confidence for corrections
            max_sequence_length: Maximum sequence length for model
            medical_vocab_file: Path to medical vocabulary file
            enable_gpu: Whether to use GPU if available
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.max_sequence_length = max_sequence_length
        self.enable_gpu = enable_gpu
        self._lock = threading.Lock()
        
        # Set device
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() and enable_gpu else "cpu"
        else:
            self.device = device
        
        # Initialize models and tokenizers
        self.tokenizer = None
        self.model = None
        self.masked_lm_model = None
        self.nlp = None
        
        # Medical vocabularies
        self.medical_terms = set()
        self.medical_abbreviations = {}
        self.drug_names = set()
        self.condition_names = set()
        self.procedure_names = set()
        
        # Context patterns
        self.section_patterns = {
            SectionType.DIAGNOSIS: re.compile(r'(diagnosis|impression|assessment):', re.IGNORECASE),
            SectionType.MEDICATIONS: re.compile(r'(medications?|prescriptions?|drugs?):', re.IGNORECASE),
            SectionType.ALLERGIES: re.compile(r'allergies?:', re.IGNORECASE),
            SectionType.VITALS: re.compile(r'(vital signs?|vitals?):', re.IGNORECASE),
            SectionType.LAB_RESULTS: re.compile(r'(lab|laboratory|results?):', re.IGNORECASE),
            SectionType.PROCEDURES: re.compile(r'procedures?:', re.IGNORECASE),
        }
        
        # Statistics
        self.stats = {
            'corrections_made': 0,
            'high_confidence_corrections': 0,
            'low_confidence_skipped': 0,
            'model_calls': 0,
            'cache_hits': 0,
            'processing_time_total': 0.0
        }
        
        # Correction cache
        self.correction_cache = {}
        self.max_cache_size = 10000
        
        # Initialize components
        self._initialize_models()
        self._load_medical_vocabularies(medical_vocab_file)
        
        logging.info(f"MedicalLanguageModel initialized with {self.model_name} on {self.device}")
    
    def _initialize_models(self) -> None:
        """Initialize transformer models and NLP components"""
        if not TRANSFORMERS_AVAILABLE:
            logging.error("Transformers library not available. Cannot initialize language models.")
            return
        
        try:
            # Initialize tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Initialize embedding model
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            
            # Initialize masked language model for corrections
            try:
                self.masked_lm_model = AutoModelForMaskedLM.from_pretrained(self.model_name).to(self.device)
                self.masked_lm_model.eval()
                logging.info("Masked language model loaded successfully")
            except Exception as e:
                logging.warning(f"Could not load masked LM model: {e}")
            
            # Initialize spaCy model for NER
            if SPACY_AVAILABLE:
                try:
                    # Try to load medical spaCy model first, fallback to base model
                    model_names = ["en_core_sci_sm", "en_core_web_sm", "en_core_web_md"]
                    for model_name in model_names:
                        try:
                            self.nlp = spacy.load(model_name)
                            logging.info(f"Loaded spaCy model: {model_name}")
                            break
                        except OSError:
                            continue
                    
                    if not self.nlp:
                        logging.warning("No spaCy models available")
                        
                except Exception as e:
                    logging.warning(f"Could not initialize spaCy: {e}")
            
        except Exception as e:
            logging.error(f"Failed to initialize models: {e}")
    
    def _load_medical_vocabularies(self, vocab_file: Optional[str]) -> None:
        """Load medical vocabularies from file or use defaults"""
        # Default medical terms
        default_terms = {
            'medications': [
                'lisinopril', 'metformin', 'amlodipine', 'metoprolol', 'omeprazole',
                'atorvastatin', 'albuterol', 'hydrochlorothiazide', 'gabapentin', 'tramadol',
                'aspirin', 'ibuprofen', 'acetaminophen', 'warfarin', 'furosemide'
            ],
            'conditions': [
                'hypertension', 'diabetes', 'asthma', 'copd', 'pneumonia', 'angina',
                'myocardial infarction', 'stroke', 'heart failure', 'arrhythmia',
                'depression', 'anxiety', 'obesity', 'arthritis', 'osteoporosis'
            ],
            'procedures': [
                'echocardiogram', 'electrocardiogram', 'colonoscopy', 'endoscopy',
                'angioplasty', 'catheterization', 'biopsy', 'ultrasound', 'ct scan',
                'mri scan', 'x-ray', 'mammography', 'bronchoscopy'
            ],
            'abbreviations': {
                'bp': 'blood pressure', 'hr': 'heart rate', 'rr': 'respiratory rate',
                'temp': 'temperature', 'ecg': 'electrocardiogram', 'ekg': 'electrocardiogram',
                'mi': 'myocardial infarction', 'chf': 'congestive heart failure',
                'copd': 'chronic obstructive pulmonary disease', 'dm': 'diabetes mellitus'
            }
        }
        
        # Load from file if provided
        if vocab_file and Path(vocab_file).exists():
            try:
                with open(vocab_file, 'r', encoding='utf-8') as f:
                    custom_terms = json.load(f)
                    for category, terms in custom_terms.items():
                        if category in default_terms and isinstance(terms, list):
                            default_terms[category].extend(terms)
                        elif category == 'abbreviations' and isinstance(terms, dict):
                            default_terms[category].update(terms)
                logging.info(f"Loaded medical vocabulary from {vocab_file}")
            except Exception as e:
                logging.error(f"Failed to load vocabulary file: {e}")
        
        # Store vocabularies
        self.drug_names = set(term.lower() for term in default_terms['medications'])
        self.condition_names = set(term.lower() for term in default_terms['conditions'])
        self.procedure_names = set(term.lower() for term in default_terms['procedures'])
        self.medical_abbreviations = {k.lower(): v.lower() for k, v in default_terms['abbreviations'].items()}
        
        # Combined medical terms
        self.medical_terms = self.drug_names | self.condition_names | self.procedure_names
        
        logging.info(f"Loaded {len(self.medical_terms)} medical terms and {len(self.medical_abbreviations)} abbreviations")
    
    def correct_with_context(self, text: str, 
                           document_type: str = "general",
                           section: str = "general") -> ContextualCorrectionResult:
        """
        Perform context-aware correction using medical language model
        
        Args:
            text: Input text to correct
            document_type: Type of medical document
            section: Section of the document
            
        Returns:
            ContextualCorrectionResult with corrections and metadata
        """
        start_time = datetime.now()
        
        if not text or not text.strip():
            return ContextualCorrectionResult(text, text, [], 1.0, 0.0, "none")
        
        original_text = text
        corrections = []
        
        try:
            # Extract medical context
            medical_context = self._extract_medical_context(text, document_type, section)
            
            # Tokenize text for analysis
            words = self._tokenize_text(text)
            
            # Find potential corrections
            for i, word in enumerate(words):
                if self._should_check_word(word):
                    # Check cache first
                    cache_key = f"{word.lower()}_{document_type}_{section}"
                    if cache_key in self.correction_cache:
                        cached_result = self.correction_cache[cache_key]
                        if cached_result and cached_result.confidence >= self.confidence_threshold:
                            corrections.append(cached_result)
                            self.stats['cache_hits'] += 1
                            continue
                    
                    # Get corrections from language model
                    word_corrections = self._get_word_corrections(
                        word, text, i, medical_context
                    )
                    
                    # Cache result
                    if len(self.correction_cache) < self.max_cache_size:
                        best_correction = max(word_corrections, key=lambda x: x.confidence) if word_corrections else None
                        self.correction_cache[cache_key] = best_correction
                    
                    # Add high-confidence corrections
                    for correction in word_corrections:
                        if correction.confidence >= self.confidence_threshold:
                            corrections.append(correction)
            
            # Apply corrections to text
            corrected_text = self._apply_corrections(text, corrections)
            
            # Calculate overall confidence
            overall_confidence = self._calculate_overall_confidence(corrections, text)
            
            self.stats['corrections_made'] += len(corrections)
            self.stats['high_confidence_corrections'] += sum(1 for c in corrections if c.confidence >= 0.9)
            self.stats['model_calls'] += 1
            
        except Exception as e:
            logging.error(f"Error in contextual correction: {e}")
            corrected_text = text
            overall_confidence = 0.0
        
        processing_time = (datetime.now() - start_time).total_seconds()
        self.stats['processing_time_total'] += processing_time
        
        return ContextualCorrectionResult(
            original_text=original_text,
            corrected_text=corrected_text,
            corrections=corrections,
            overall_confidence=overall_confidence,
            processing_time=processing_time,
            model_used=self.model_name
        )
    
    def _extract_medical_context(self, text: str, document_type: str, section: str) -> MedicalContext:
        """Extract medical context from text"""
        entities = []
        
        # Extract medical entities using spaCy if available
        if self.nlp:
            try:
                doc = self.nlp(text)
                entities = [ent.text.lower() for ent in doc.ents 
                           if ent.label_ in ['DISEASE', 'MEDICATION', 'SYMPTOM', 'ANATOMY']]
            except Exception as e:
                logging.debug(f"spaCy processing failed: {e}")
        
        # Extract entities using vocabulary matching
        text_lower = text.lower()
        for term in self.medical_terms:
            if term in text_lower:
                entities.append(term)
        
        # Determine terminology domain
        terminology_domain = "general"
        cardiology_terms = ['heart', 'cardiac', 'blood pressure', 'hypertension', 'angina']
        oncology_terms = ['cancer', 'tumor', 'chemotherapy', 'radiation', 'biopsy']
        
        if any(term in text_lower for term in cardiology_terms):
            terminology_domain = "cardiology"
        elif any(term in text_lower for term in oncology_terms):
            terminology_domain = "oncology"
        
        return MedicalContext(
            document_type=document_type,
            section=section,
            entities=entities,
            terminology_domain=terminology_domain,
            confidence=0.8 if entities else 0.5
        )
    
    def _tokenize_text(self, text: str) -> List[str]:
        """Tokenize text while preserving medical terms"""
        # Simple tokenization preserving medical terms
        words = re.findall(r'\b\w+\b', text)
        return words
    
    def _should_check_word(self, word: str) -> bool:
        """Determine if a word should be checked for corrections"""
        if len(word) < 3:  # Skip very short words
            return False
        
        if word.lower() in self.medical_terms:  # Already a known medical term
            return False
        
        # Check if word looks like it might be a corrupted medical term
        # (has common OCR error patterns)
        ocr_patterns = [
            r'\d+[a-zA-Z]+',  # Mixed digits and letters
            r'[a-zA-Z]*[0O1lI][a-zA-Z]*',  # Contains common confusion characters
            r'[a-zA-Z]*rn[a-zA-Z]*',  # Common 'rn' misreading
            r'[a-zA-Z]*cl[a-zA-Z]*',  # Common 'cl' misreading
        ]
        
        return any(re.search(pattern, word) for pattern in ocr_patterns)
    
    def _get_word_corrections(self, word: str, context: str, position: int,
                            medical_context: MedicalContext) -> List[LanguageModelCorrection]:
        """Get corrections for a word using language model"""
        corrections = []
        
        if not TRANSFORMERS_AVAILABLE or not self.masked_lm_model:
            return corrections
        
        try:
            # Create masked version of context
            words = context.split()
            if position < len(words):
                masked_context = context.replace(word, "[MASK]", 1)
                
                # Get predictions from masked language model
                predictions = self._get_masked_lm_predictions(masked_context, word, medical_context)
                
                # Convert predictions to corrections
                for pred_word, confidence in predictions:
                    if pred_word.lower() != word.lower() and confidence > 0.1:
                        correction = LanguageModelCorrection(
                            original_word=word,
                            corrected_word=pred_word,
                            position=position,
                            confidence=confidence,
                            reasoning=f"Language model suggestion based on medical context",
                            alternatives=[],
                            medical_context=medical_context
                        )
                        corrections.append(correction)
            
        except Exception as e:
            logging.debug(f"Error getting word corrections: {e}")
        
        return corrections
    
    def _get_masked_lm_predictions(self, masked_text: str, original_word: str,
                                 medical_context: MedicalContext) -> List[Tuple[str, float]]:
        """Get predictions from masked language model"""
        if not self.tokenizer or not self.masked_lm_model:
            return []
        
        try:
            # Tokenize input
            inputs = self.tokenizer(masked_text, return_tensors="pt", 
                                  truncation=True, max_length=self.max_sequence_length)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Get predictions
            with torch.no_grad():
                outputs = self.masked_lm_model(**inputs)
                predictions = outputs.logits
            
            # Find mask token position
            mask_token_id = self.tokenizer.mask_token_id
            mask_positions = (inputs['input_ids'] == mask_token_id).nonzero(as_tuple=True)[1]
            
            if len(mask_positions) == 0:
                return []
            
            mask_pos = mask_positions[0]
            
            # Get top predictions
            top_predictions = torch.topk(predictions[0, mask_pos], k=20)
            
            results = []
            for score, token_id in zip(top_predictions.values, top_predictions.indices):
                predicted_word = self.tokenizer.decode(token_id, skip_special_tokens=True).strip()
                
                # Filter out non-meaningful predictions
                if (predicted_word and 
                    len(predicted_word) > 1 and 
                    predicted_word.isalpha() and
                    predicted_word.lower() != original_word.lower()):
                    
                    confidence = torch.softmax(predictions[0, mask_pos], dim=0)[token_id].item()
                    
                    # Boost confidence for known medical terms
                    if predicted_word.lower() in self.medical_terms:
                        confidence *= 1.3
                    
                    # Boost confidence for words matching medical context
                    if medical_context.terminology_domain == "cardiology" and any(
                        card_term in predicted_word.lower() 
                        for card_term in ['cardiac', 'heart', 'blood']
                    ):
                        confidence *= 1.2
                    
                    results.append((predicted_word, min(confidence, 1.0)))
            
            # Sort by confidence and return top results
            results.sort(key=lambda x: x[1], reverse=True)
            return results[:5]
            
        except Exception as e:
            logging.debug(f"Error in masked LM prediction: {e}")
            return []
    
    def _apply_corrections(self, text: str, corrections: List[LanguageModelCorrection]) -> str:
        """Apply corrections to text"""
        if not corrections:
            return text
        
        # Sort corrections by position (descending) to avoid position shifts
        corrections = sorted(corrections, key=lambda x: x.position, reverse=True)
        
        words = text.split()
        
        for correction in corrections:
            if correction.position < len(words):
                words[correction.position] = correction.corrected_word
        
        return ' '.join(words)
    
    def _calculate_overall_confidence(self, corrections: List[LanguageModelCorrection], 
                                    original_text: str) -> float:
        """Calculate overall confidence in corrections"""
        if not corrections:
            return 1.0  # Perfect confidence if no corrections needed
        
        # Weighted average of correction confidences
        total_confidence = sum(c.confidence for c in corrections)
        avg_confidence = total_confidence / len(corrections)
        
        # Penalty for too many corrections (might indicate over-correction)
        correction_ratio = len(corrections) / len(original_text.split())
        if correction_ratio > 0.5:
            avg_confidence *= 0.7
        
        return min(1.0, max(0.0, avg_confidence))
    
    def get_medical_similarity(self, word1: str, word2: str) -> float:
        """Calculate semantic similarity between medical terms"""
        if not TRANSFORMERS_AVAILABLE or not self.model or not self.tokenizer:
            # Fallback to simple string similarity
            return 1.0 - (abs(len(word1) - len(word2)) / max(len(word1), len(word2)))
        
        try:
            # Get embeddings for both words
            emb1 = self._get_word_embedding(word1)
            emb2 = self._get_word_embedding(word2)
            
            if emb1 is not None and emb2 is not None:
                # Calculate cosine similarity
                similarity = cosine_similarity([emb1], [emb2])[0][0]
                return float(similarity)
            
        except Exception as e:
            logging.debug(f"Error calculating similarity: {e}")
        
        return 0.0
    
    def _get_word_embedding(self, word: str) -> Optional[np.ndarray]:
        """Get word embedding from the language model"""
        try:
            inputs = self.tokenizer(word, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use the mean of token embeddings
                embedding = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
                return embedding
                
        except Exception as e:
            logging.debug(f"Error getting word embedding: {e}")
            return None
    
    def get_statistics(self) -> Dict:
        """Get processing statistics"""
        stats = self.stats.copy()
        
        if stats['model_calls'] > 0:
            stats['avg_processing_time'] = stats['processing_time_total'] / stats['model_calls']
            stats['cache_hit_rate'] = stats['cache_hits'] / stats['model_calls']
        
        stats['cache_size'] = len(self.correction_cache)
        stats['vocab_size'] = len(self.medical_terms)
        stats['model_name'] = self.model_name
        stats['device'] = self.device
        
        return stats
    
    def clear_cache(self) -> None:
        """Clear correction cache"""
        with self._lock:
            self.correction_cache.clear()
            logging.info("Correction cache cleared")


def test_medical_language_model():
    """Test the medical language model with healthcare examples"""
    print("=== Medical Language Model Test ===\n")
    
    # Check if transformers is available
    if not TRANSFORMERS_AVAILABLE:
        print("⚠️  Transformers library not available. Using fallback mode.")
        print("Install with: pip install transformers torch")
        print()
    
    # Initialize with a smaller model for testing
    model_name = "bert-base-uncased"  # Use base BERT if clinical models unavailable
    try:
        corrector = MedicalLanguageModel(
            model_name=model_name,
            device="cpu",  # Use CPU for testing
            confidence_threshold=0.6
        )
    except Exception as e:
        print(f"Could not initialize language model: {e}")
        print("Testing with limited functionality...")
        corrector = None
    
    test_cases = [
        # Medical terminology corrections
        ("Patient has severe hypertenslon and dlabetes", "discharge_summary", "diagnosis"),
        ("Prescrlbe llsinoprl1 10mg daily", "prescription", "medications"),
        ("BP l20/80, HR 72, Ternp 98.6F", "vitals", "vitals"),
        ("Admlnister morphlne for paln management", "prescription", "medications"),
        ("Patient complalns of chest paln", "notes", "chief_complaint"),
        ("Laboratory results show elevated glucose", "lab_report", "lab_results"),
    ]
    
    for i, (text, doc_type, section) in enumerate(test_cases, 1):
        print(f"Test Case {i}:")
        print(f"Original: {text}")
        print(f"Document: {doc_type}, Section: {section}")
        
        if corrector:
            try:
                result = corrector.correct_with_context(text, doc_type, section)
                
                print(f"Corrected: {result.corrected_text}")
                print(f"Confidence: {result.overall_confidence:.2f}")
                print(f"Processing Time: {result.processing_time:.3f}s")
                print(f"Model: {result.model_used}")
                
                if result.corrections:
                    print("Corrections Applied:")
                    for correction in result.corrections:
                        print(f"  '{correction.original_word}' → '{correction.corrected_word}' "
                              f"(confidence: {correction.confidence:.2f})")
                        print(f"    Reasoning: {correction.reasoning}")
                else:
                    print("No corrections applied")
                    
            except Exception as e:
                print(f"Error processing: {e}")
        else:
            print("Language model not available - skipping correction")
        
        print("-" * 60)
    
    # Test statistics
    if corrector:
        print("\n=== Processing Statistics ===")
        stats = corrector.get_statistics()
        for key, value in stats.items():
            print(f"{key}: {value}")
    
    print(f"\nTest completed. Processed {len(test_cases)} test cases.")


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Run tests
    test_medical_language_model()