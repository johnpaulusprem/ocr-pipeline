"""
Result Consensus Building System for Healthcare OCR.
Provides intelligent merging and validation of results from multiple OCR engines with weighted consensus algorithms.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Set
from enum import Enum
from dataclasses import dataclass, field
import numpy as np
from collections import defaultdict, Counter
import re
import difflib
import statistics
import json
from pathlib import Path
import threading
import time
from scipy.spatial.distance import cosine
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConsensusMethod(Enum):
    """Methods for building consensus from multiple OCR results."""
    MAJORITY_VOTE = "majority_vote"
    CONFIDENCE_WEIGHTED = "confidence_weighted"
    PERFORMANCE_WEIGHTED = "performance_weighted"
    SIMILARITY_BASED = "similarity_based"
    MEDICAL_AWARE = "medical_aware"
    HYBRID_ENSEMBLE = "hybrid_ensemble"
    ADAPTIVE_FUSION = "adaptive_fusion"

class ConflictResolution(Enum):
    """Strategies for resolving conflicts between engines."""
    HIGHEST_CONFIDENCE = "highest_confidence"
    BEST_PERFORMER = "best_performer"
    MAJORITY_RULE = "majority_rule"
    MEDICAL_PRIORITY = "medical_priority"
    HUMAN_REVIEW = "human_review"
    CONTEXTUAL_VALIDATION = "contextual_validation"

class ValidationLevel(Enum):
    """Levels of validation for consensus results."""
    BASIC = "basic"           # Simple text comparison
    SEMANTIC = "semantic"     # Meaning-aware comparison
    MEDICAL = "medical"       # Medical terminology validation
    STRUCTURAL = "structural" # Layout and formatting validation
    COMPREHENSIVE = "comprehensive" # All validation types

@dataclass
class OCRResult:
    """Standardized OCR result structure."""
    engine_name: str
    text: str
    confidence: float
    bounding_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    word_confidences: List[float] = field(default_factory=list)
    line_confidences: List[float] = field(default_factory=list)
    processing_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

@dataclass
class ConsensusResult:
    """Result of consensus building process."""
    final_text: str
    consensus_confidence: float
    method_used: ConsensusMethod
    contributing_engines: List[str]
    engine_weights: Dict[str, float]
    conflict_resolutions: List[Dict[str, Any]] = field(default_factory=list)
    validation_scores: Dict[ValidationLevel, float] = field(default_factory=dict)
    alternative_candidates: List[Tuple[str, float]] = field(default_factory=list)
    processing_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class EnginePerformanceProfile:
    """Performance profile for an OCR engine."""
    engine_name: str
    accuracy_scores: List[float] = field(default_factory=list)
    confidence_correlation: float = 0.0  # How well confidence predicts accuracy
    document_type_performance: Dict[str, float] = field(default_factory=dict)
    region_type_performance: Dict[str, float] = field(default_factory=dict)
    error_patterns: Dict[str, int] = field(default_factory=dict)
    processing_speed: float = 1.0
    reliability_score: float = 0.5
    medical_terminology_accuracy: float = 0.5

@dataclass
class ConflictCase:
    """Individual conflict case between engines."""
    position: Tuple[int, int]  # Start, end position in text
    engine_results: Dict[str, str]  # Engine -> conflicting text
    engine_confidences: Dict[str, float]
    context: str = ""
    resolution_method: ConflictResolution = ConflictResolution.HIGHEST_CONFIDENCE
    resolved_text: str = ""
    resolution_confidence: float = 0.0

class ConsensusBuilder:
    """
    Advanced consensus building system for multiple OCR engine results.
    
    Features:
    - Multiple consensus algorithms
    - Medical terminology awareness
    - Conflict detection and resolution
    - Performance-based weighting
    - Semantic similarity analysis
    - Adaptive learning from corrections
    """
    
    def __init__(self,
                 consensus_method: ConsensusMethod = ConsensusMethod.HYBRID_ENSEMBLE,
                 conflict_resolution: ConflictResolution = ConflictResolution.CONTEXTUAL_VALIDATION,
                 validation_level: ValidationLevel = ValidationLevel.MEDICAL,
                 min_engines_required: int = 2,
                 confidence_threshold: float = 0.7,
                 medical_lexicon: Optional[Any] = None):
        """Initialize consensus builder."""
        self.consensus_method = consensus_method
        self.conflict_resolution = conflict_resolution
        self.validation_level = validation_level
        self.min_engines_required = min_engines_required
        self.confidence_threshold = confidence_threshold
        self.medical_lexicon = medical_lexicon
        
        # Engine performance tracking
        self.engine_profiles: Dict[str, EnginePerformanceProfile] = {}
        
        # Consensus weights
        self.default_weights = {
            'tesseract': 0.25,
            # PaddleOCR inactive — kept for future use
            # 'paddleocr': 0.20,
            'surya': 0.30,
            'easyocr': 0.25
        }
        
        # Medical term patterns
        self.medical_patterns = {
            'medication': r'\b[A-Z][a-z]+(?:lin|mycin|cillin|pril|sartan|statin|zole|pine|ide)\b',
            'dosage': r'\b\d+(?:\.\d+)?\s*(?:mg|ml|g|mcg|μg|units?|iu)\b',
            'vital_signs': r'\b(?:BP|HR|RR|O2|Temp):\s*\d+(?:/\d+)?(?:\s*mmHg|bpm|°F|°C|%)?',
            'lab_values': r'\b\d+(?:\.\d+)?\s*(?:mg/dL|mmol/L|g/L|U/L|mEq/L)\b',
            'dates': r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',
            'mrn': r'\b(?:MRN|ID)[:\s]*\d{6,}\b'
        }
        
        # Text similarity analyzer
        self.tfidf_vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=1000,
            stop_words='english'
        )
        
        # Thread safety
        self.lock = threading.Lock()
        
        logger.info(f"ConsensusBuilder initialized with method: {consensus_method.value}")

    def build_consensus(self,
                       ocr_results: List[OCRResult],
                       document_type: str = None,
                       region_type: str = None,
                       context: Dict[str, Any] = None) -> ConsensusResult:
        """
        Build consensus from multiple OCR engine results.
        
        Args:
            ocr_results: List of OCR results from different engines
            document_type: Type of document being processed
            region_type: Type of region being processed
            context: Additional context for consensus building
            
        Returns:
            ConsensusResult with merged and validated text
        """
        start_time = time.time()
        
        if len(ocr_results) < self.min_engines_required:
            logger.warning(f"Insufficient results for consensus: {len(ocr_results)} < {self.min_engines_required}")
            if ocr_results:
                # Return single result as consensus
                best_result = max(ocr_results, key=lambda r: r.confidence)
                return ConsensusResult(
                    final_text=best_result.text,
                    consensus_confidence=best_result.confidence,
                    method_used=ConsensusMethod.CONFIDENCE_WEIGHTED,
                    contributing_engines=[best_result.engine_name],
                    engine_weights={best_result.engine_name: 1.0},
                    processing_time=time.time() - start_time
                )
            else:
                return ConsensusResult(
                    final_text="",
                    consensus_confidence=0.0,
                    method_used=self.consensus_method,
                    contributing_engines=[],
                    engine_weights={},
                    processing_time=time.time() - start_time
                )
        
        try:
            # Update engine performance profiles
            self._update_engine_profiles(ocr_results, document_type, region_type)
            
            # Apply consensus method
            if self.consensus_method == ConsensusMethod.MAJORITY_VOTE:
                result = self._majority_vote_consensus(ocr_results)
            elif self.consensus_method == ConsensusMethod.CONFIDENCE_WEIGHTED:
                result = self._confidence_weighted_consensus(ocr_results)
            elif self.consensus_method == ConsensusMethod.PERFORMANCE_WEIGHTED:
                result = self._performance_weighted_consensus(ocr_results, document_type, region_type)
            elif self.consensus_method == ConsensusMethod.SIMILARITY_BASED:
                result = self._similarity_based_consensus(ocr_results)
            elif self.consensus_method == ConsensusMethod.MEDICAL_AWARE:
                result = self._medical_aware_consensus(ocr_results)
            elif self.consensus_method == ConsensusMethod.HYBRID_ENSEMBLE:
                result = self._hybrid_ensemble_consensus(ocr_results, document_type, region_type)
            elif self.consensus_method == ConsensusMethod.ADAPTIVE_FUSION:
                result = self._adaptive_fusion_consensus(ocr_results, document_type, region_type, context)
            else:
                result = self._confidence_weighted_consensus(ocr_results)
                
            # Detect and resolve conflicts
            conflicts = self._detect_conflicts(ocr_results)
            if conflicts:
                result = self._resolve_conflicts(result, conflicts, ocr_results)
                
            # Validate consensus result
            validation_scores = self._validate_consensus(result, ocr_results)
            result.validation_scores = validation_scores
            
            # Post-processing
            result = self._post_process_result(result, document_type, region_type)
            
            result.processing_time = time.time() - start_time
            
            logger.info(f"Consensus built: {result.consensus_confidence:.3f} confidence, "
                       f"{len(result.contributing_engines)} engines")
            
            return result
            
        except Exception as e:
            logger.error(f"Error building consensus: {str(e)}")
            # Fallback to highest confidence result
            best_result = max(ocr_results, key=lambda r: r.confidence)
            return ConsensusResult(
                final_text=best_result.text,
                consensus_confidence=best_result.confidence * 0.8,  # Penalty for error
                method_used=ConsensusMethod.CONFIDENCE_WEIGHTED,
                contributing_engines=[best_result.engine_name],
                engine_weights={best_result.engine_name: 1.0},
                processing_time=time.time() - start_time,
                metadata={'error': str(e)}
            )

    def _majority_vote_consensus(self, ocr_results: List[OCRResult]) -> ConsensusResult:
        """Build consensus using majority voting on words."""
        # Tokenize all texts
        all_words = []
        word_positions = {}
        
        for result in ocr_results:
            words = result.text.split()
            for i, word in enumerate(words):
                if i not in word_positions:
                    word_positions[i] = []
                word_positions[i].append((result.engine_name, word, result.confidence))
        
        # Vote on each position
        consensus_words = []
        engine_contributions = defaultdict(int)
        
        for pos in sorted(word_positions.keys()):
            word_votes = word_positions[pos]
            word_counter = Counter([word for _, word, _ in word_votes])
            
            # Get most common word
            most_common_word, vote_count = word_counter.most_common(1)[0]
            consensus_words.append(most_common_word)
            
            # Track engine contributions
            for engine, word, _ in word_votes:
                if word == most_common_word:
                    engine_contributions[engine] += 1
        
        final_text = ' '.join(consensus_words)
        
        # Calculate weights based on contributions
        total_contributions = sum(engine_contributions.values())
        engine_weights = {
            engine: count / total_contributions 
            for engine, count in engine_contributions.items()
        }
        
        # Estimate consensus confidence
        consensus_confidence = np.mean([r.confidence for r in ocr_results]) * 0.9
        
        return ConsensusResult(
            final_text=final_text,
            consensus_confidence=consensus_confidence,
            method_used=ConsensusMethod.MAJORITY_VOTE,
            contributing_engines=list(engine_contributions.keys()),
            engine_weights=engine_weights
        )

    def _confidence_weighted_consensus(self, ocr_results: List[OCRResult]) -> ConsensusResult:
        """Build consensus using confidence-weighted averaging."""
        if not ocr_results:
            return ConsensusResult("", 0.0, ConsensusMethod.CONFIDENCE_WEIGHTED, [], {})
        
        # Sort by confidence
        sorted_results = sorted(ocr_results, key=lambda r: r.confidence, reverse=True)
        
        # Weight by normalized confidence
        total_confidence = sum(r.confidence for r in ocr_results)
        if total_confidence == 0:
            weights = [1.0 / len(ocr_results)] * len(ocr_results)
        else:
            weights = [r.confidence / total_confidence for r in ocr_results]
        
        # For simplicity, use highest confidence result as base
        # In practice, would implement character-level weighted merging
        best_result = sorted_results[0]
        
        engine_weights = {
            r.engine_name: w for r, w in zip(ocr_results, weights)
        }
        
        # Boost confidence based on agreement
        text_similarities = self._calculate_text_similarities([r.text for r in ocr_results])
        agreement_boost = np.mean(text_similarities) * 0.2
        
        consensus_confidence = best_result.confidence + agreement_boost
        consensus_confidence = min(consensus_confidence, 1.0)
        
        return ConsensusResult(
            final_text=best_result.text,
            consensus_confidence=consensus_confidence,
            method_used=ConsensusMethod.CONFIDENCE_WEIGHTED,
            contributing_engines=[r.engine_name for r in ocr_results],
            engine_weights=engine_weights
        )

    def _performance_weighted_consensus(self, 
                                     ocr_results: List[OCRResult],
                                     document_type: str = None,
                                     region_type: str = None) -> ConsensusResult:
        """Build consensus using historical performance weighting."""
        performance_weights = {}
        
        for result in ocr_results:
            engine_name = result.engine_name
            if engine_name in self.engine_profiles:
                profile = self.engine_profiles[engine_name]
                
                # Base weight from overall reliability
                weight = profile.reliability_score
                
                # Adjust for document type
                if document_type and document_type in profile.document_type_performance:
                    weight *= (1 + profile.document_type_performance[document_type] * 0.3)
                
                # Adjust for region type
                if region_type and region_type in profile.region_type_performance:
                    weight *= (1 + profile.region_type_performance[region_type] * 0.3)
                
                # Adjust for confidence correlation
                weight *= (1 + profile.confidence_correlation * 0.2)
                
            else:
                weight = self.default_weights.get(engine_name, 0.25)
                
            performance_weights[engine_name] = weight
        
        # Normalize weights
        total_weight = sum(performance_weights.values())
        if total_weight > 0:
            performance_weights = {k: v/total_weight for k, v in performance_weights.items()}
        
        # Select result from best performing engine
        best_engine = max(performance_weights.keys(), key=lambda x: performance_weights[x])
        best_result = next(r for r in ocr_results if r.engine_name == best_engine)
        
        # Calculate weighted confidence
        weighted_confidence = sum(
            r.confidence * performance_weights.get(r.engine_name, 0)
            for r in ocr_results
        )
        
        return ConsensusResult(
            final_text=best_result.text,
            consensus_confidence=weighted_confidence,
            method_used=ConsensusMethod.PERFORMANCE_WEIGHTED,
            contributing_engines=[r.engine_name for r in ocr_results],
            engine_weights=performance_weights
        )

    def _similarity_based_consensus(self, ocr_results: List[OCRResult]) -> ConsensusResult:
        """Build consensus based on text similarity clustering."""
        texts = [r.text for r in ocr_results]
        
        if len(texts) < 2:
            result = ocr_results[0] if ocr_results else None
            if result:
                return ConsensusResult(
                    final_text=result.text,
                    consensus_confidence=result.confidence,
                    method_used=ConsensusMethod.SIMILARITY_BASED,
                    contributing_engines=[result.engine_name],
                    engine_weights={result.engine_name: 1.0}
                )
            return ConsensusResult("", 0.0, ConsensusMethod.SIMILARITY_BASED, [], {})
        
        try:
            # Calculate similarity matrix
            similarity_matrix = self._calculate_similarity_matrix(texts)
            
            # Find most similar cluster
            similarity_scores = np.sum(similarity_matrix, axis=1)
            best_idx = np.argmax(similarity_scores)
            
            best_result = ocr_results[best_idx]
            
            # Weight engines by similarity to consensus
            engine_weights = {}
            for i, result in enumerate(ocr_results):
                similarity_to_best = similarity_matrix[best_idx][i]
                engine_weights[result.engine_name] = similarity_to_best
                
            # Normalize weights
            total_weight = sum(engine_weights.values())
            if total_weight > 0:
                engine_weights = {k: v/total_weight for k, v in engine_weights.items()}
            
            # Consensus confidence based on agreement level
            avg_similarity = np.mean(similarity_scores)
            consensus_confidence = best_result.confidence * (0.5 + avg_similarity * 0.5)
            
            return ConsensusResult(
                final_text=best_result.text,
                consensus_confidence=consensus_confidence,
                method_used=ConsensusMethod.SIMILARITY_BASED,
                contributing_engines=[r.engine_name for r in ocr_results],
                engine_weights=engine_weights
            )
            
        except Exception as e:
            logger.error(f"Error in similarity-based consensus: {str(e)}")
            # Fallback to confidence-weighted
            return self._confidence_weighted_consensus(ocr_results)

    def _medical_aware_consensus(self, ocr_results: List[OCRResult]) -> ConsensusResult:
        """Build consensus with medical terminology awareness."""
        medical_scores = {}
        
        for result in ocr_results:
            score = 0.0
            text = result.text
            
            # Score based on medical pattern matches
            for pattern_name, pattern in self.medical_patterns.items():
                matches = re.findall(pattern, text, re.IGNORECASE)
                score += len(matches) * 0.1
            
            # Score based on medical lexicon if available
            if self.medical_lexicon:
                words = text.split()
                medical_word_count = 0
                for word in words:
                    if self.medical_lexicon.is_medical_term(word):
                        medical_word_count += 1
                medical_ratio = medical_word_count / max(len(words), 1)
                score += medical_ratio * 0.5
            
            # Combine with confidence score
            total_score = result.confidence * 0.7 + score * 0.3
            medical_scores[result.engine_name] = total_score
        
        # Select best medical-aware result
        best_engine = max(medical_scores.keys(), key=lambda x: medical_scores[x])
        best_result = next(r for r in ocr_results if r.engine_name == best_engine)
        
        # Create weights based on medical scores
        total_medical_score = sum(medical_scores.values())
        if total_medical_score > 0:
            engine_weights = {k: v/total_medical_score for k, v in medical_scores.items()}
        else:
            engine_weights = {r.engine_name: 1.0/len(ocr_results) for r in ocr_results}
        
        return ConsensusResult(
            final_text=best_result.text,
            consensus_confidence=medical_scores[best_engine],
            method_used=ConsensusMethod.MEDICAL_AWARE,
            contributing_engines=[r.engine_name for r in ocr_results],
            engine_weights=engine_weights
        )

    def _hybrid_ensemble_consensus(self,
                                 ocr_results: List[OCRResult],
                                 document_type: str = None,
                                 region_type: str = None) -> ConsensusResult:
        """Build consensus using hybrid ensemble of multiple methods."""
        # Get results from different methods
        confidence_result = self._confidence_weighted_consensus(ocr_results)
        performance_result = self._performance_weighted_consensus(ocr_results, document_type, region_type)
        similarity_result = self._similarity_based_consensus(ocr_results)
        medical_result = self._medical_aware_consensus(ocr_results)
        
        # Score each method's result
        method_results = [
            (confidence_result, 0.25),
            (performance_result, 0.30),
            (similarity_result, 0.20),
            (medical_result, 0.25)
        ]
        
        # Weight by method confidence and method weight
        best_result = None
        best_score = 0.0
        
        for result, method_weight in method_results:
            score = result.consensus_confidence * method_weight
            if score > best_score:
                best_score = score
                best_result = result
        
        if best_result:
            best_result.method_used = ConsensusMethod.HYBRID_ENSEMBLE
            best_result.consensus_confidence = best_score
            
            # Combine alternative candidates
            alternatives = []
            for result, _ in method_results:
                if result != best_result:
                    alternatives.append((result.final_text, result.consensus_confidence))
            best_result.alternative_candidates = alternatives[:3]
            
            return best_result
        else:
            return confidence_result

    def _adaptive_fusion_consensus(self,
                                 ocr_results: List[OCRResult],
                                 document_type: str = None,
                                 region_type: str = None,
                                 context: Dict[str, Any] = None) -> ConsensusResult:
        """Adaptive consensus that learns from context and feedback."""
        # Start with hybrid ensemble
        base_result = self._hybrid_ensemble_consensus(ocr_results, document_type, region_type)
        
        # Adapt based on context
        if context:
            # Adjust confidence based on document quality indicators
            if 'image_quality' in context:
                quality_factor = context['image_quality'] / 100.0
                base_result.consensus_confidence *= (0.5 + quality_factor * 0.5)
            
            # Adjust based on processing urgency
            if context.get('urgent', False):
                # Prefer faster engines for urgent processing
                speed_weights = {}
                for result in ocr_results:
                    if result.engine_name in self.engine_profiles:
                        speed = self.engine_profiles[result.engine_name].processing_speed
                        speed_weights[result.engine_name] = 1.0 / max(speed, 0.1)
                    else:
                        speed_weights[result.engine_name] = 1.0
                
                # Re-weight based on speed
                total_speed_weight = sum(speed_weights.values())
                if total_speed_weight > 0:
                    for engine in base_result.engine_weights:
                        base_result.engine_weights[engine] *= speed_weights.get(engine, 1.0) / total_speed_weight
        
        base_result.method_used = ConsensusMethod.ADAPTIVE_FUSION
        return base_result

    def _detect_conflicts(self, ocr_results: List[OCRResult]) -> List[ConflictCase]:
        """Detect conflicts between OCR engine results."""
        conflicts = []
        
        if len(ocr_results) < 2:
            return conflicts
        
        # Simple word-level conflict detection
        # In practice, would use more sophisticated alignment
        texts = [r.text for r in ocr_results]
        words_by_engine = {r.engine_name: r.text.split() for r in ocr_results}
        
        # Find maximum length for comparison
        max_words = max(len(words) for words in words_by_engine.values())
        
        for pos in range(max_words):
            position_words = {}
            position_confidences = {}
            
            for result in ocr_results:
                words = result.text.split()
                if pos < len(words):
                    position_words[result.engine_name] = words[pos]
                    # Estimate word confidence from overall confidence
                    word_conf = result.confidence
                    if result.word_confidences and pos < len(result.word_confidences):
                        word_conf = result.word_confidences[pos]
                    position_confidences[result.engine_name] = word_conf
            
            # Check for conflicts (different words at same position)
            unique_words = set(position_words.values())
            if len(unique_words) > 1:
                conflict = ConflictCase(
                    position=(pos, pos + 1),
                    engine_results=position_words,
                    engine_confidences=position_confidences
                )
                conflicts.append(conflict)
        
        logger.info(f"Detected {len(conflicts)} conflicts between engines")
        return conflicts

    def _resolve_conflicts(self,
                         consensus_result: ConsensusResult,
                         conflicts: List[ConflictCase],
                         ocr_results: List[OCRResult]) -> ConsensusResult:
        """Resolve conflicts between engine results."""
        resolution_log = []
        
        for conflict in conflicts:
            if self.conflict_resolution == ConflictResolution.HIGHEST_CONFIDENCE:
                best_engine = max(conflict.engine_confidences.keys(),
                                key=lambda x: conflict.engine_confidences[x])
                resolved_text = conflict.engine_results[best_engine]
                resolution_confidence = conflict.engine_confidences[best_engine]
                
            elif self.conflict_resolution == ConflictResolution.BEST_PERFORMER:
                # Use engine with best historical performance
                best_engine = None
                best_score = 0.0
                
                for engine in conflict.engine_results.keys():
                    if engine in self.engine_profiles:
                        score = self.engine_profiles[engine].reliability_score
                        if score > best_score:
                            best_score = score
                            best_engine = engine
                
                if best_engine:
                    resolved_text = conflict.engine_results[best_engine]
                    resolution_confidence = conflict.engine_confidences[best_engine] * best_score
                else:
                    # Fallback to highest confidence
                    best_engine = max(conflict.engine_confidences.keys(),
                                    key=lambda x: conflict.engine_confidences[x])
                    resolved_text = conflict.engine_results[best_engine]
                    resolution_confidence = conflict.engine_confidences[best_engine]
                    
            elif self.conflict_resolution == ConflictResolution.MAJORITY_RULE:
                word_votes = Counter(conflict.engine_results.values())
                resolved_text, vote_count = word_votes.most_common(1)[0]
                resolution_confidence = vote_count / len(conflict.engine_results)
                
            elif self.conflict_resolution == ConflictResolution.MEDICAL_PRIORITY:
                # Prioritize medically relevant terms
                medical_scores = {}
                for engine, word in conflict.engine_results.items():
                    score = 0.0
                    
                    # Check against medical patterns
                    for pattern in self.medical_patterns.values():
                        if re.match(pattern, word, re.IGNORECASE):
                            score += 1.0
                            break
                    
                    # Check medical lexicon
                    if self.medical_lexicon and self.medical_lexicon.is_medical_term(word):
                        score += 0.5
                        
                    medical_scores[engine] = score * conflict.engine_confidences[engine]
                
                if any(score > 0 for score in medical_scores.values()):
                    best_engine = max(medical_scores.keys(), key=lambda x: medical_scores[x])
                    resolved_text = conflict.engine_results[best_engine]
                    resolution_confidence = medical_scores[best_engine]
                else:
                    # Fallback to highest confidence
                    best_engine = max(conflict.engine_confidences.keys(),
                                    key=lambda x: conflict.engine_confidences[x])
                    resolved_text = conflict.engine_results[best_engine]
                    resolution_confidence = conflict.engine_confidences[best_engine]
                    
            else:
                # Default to highest confidence
                best_engine = max(conflict.engine_confidences.keys(),
                                key=lambda x: conflict.engine_confidences[x])
                resolved_text = conflict.engine_results[best_engine]
                resolution_confidence = conflict.engine_confidences[best_engine]
            
            conflict.resolved_text = resolved_text
            conflict.resolution_confidence = resolution_confidence
            
            resolution_log.append({
                'position': conflict.position,
                'method': self.conflict_resolution.value,
                'resolved_to': resolved_text,
                'confidence': resolution_confidence,
                'alternatives': list(conflict.engine_results.values())
            })
        
        consensus_result.conflict_resolutions = resolution_log
        
        # Update final text with conflict resolutions
        # This is simplified - would need proper text reconstruction
        if conflicts:
            conflict_penalty = len(conflicts) * 0.05
            consensus_result.consensus_confidence *= (1 - conflict_penalty)
            
        return consensus_result

    def _validate_consensus(self,
                          consensus_result: ConsensusResult,
                          ocr_results: List[OCRResult]) -> Dict[ValidationLevel, float]:
        """Validate consensus result at different levels."""
        validation_scores = {}
        
        # Basic validation - text length and character diversity
        text = consensus_result.final_text
        if text:
            # Length reasonableness
            avg_length = np.mean([len(r.text) for r in ocr_results])
            length_score = 1.0 - abs(len(text) - avg_length) / max(avg_length, 1)
            length_score = max(0, length_score)
            
            # Character diversity
            unique_chars = len(set(text))
            diversity_score = min(unique_chars / 50.0, 1.0)  # Normalize to 0-1
            
            validation_scores[ValidationLevel.BASIC] = (length_score + diversity_score) / 2
        else:
            validation_scores[ValidationLevel.BASIC] = 0.0
        
        # Semantic validation - consistency across results
        if len(ocr_results) > 1:
            texts = [r.text for r in ocr_results]
            similarities = self._calculate_text_similarities(texts)
            semantic_score = np.mean(similarities)
            validation_scores[ValidationLevel.SEMANTIC] = semantic_score
        else:
            validation_scores[ValidationLevel.SEMANTIC] = 1.0
        
        # Medical validation - medical term presence and correctness
        medical_score = 0.0
        if text:
            medical_matches = 0
            total_patterns = len(self.medical_patterns)
            
            for pattern in self.medical_patterns.values():
                if re.search(pattern, text, re.IGNORECASE):
                    medical_matches += 1
            
            if total_patterns > 0:
                medical_score = medical_matches / total_patterns
            
            # Boost score if medical lexicon validates terms
            if self.medical_lexicon:
                words = text.split()
                medical_words = sum(1 for word in words if self.medical_lexicon.is_medical_term(word))
                if words:
                    lexicon_score = medical_words / len(words)
                    medical_score = (medical_score + lexicon_score) / 2
        
        validation_scores[ValidationLevel.MEDICAL] = medical_score
        
        # Structural validation - format consistency
        structural_score = 1.0  # Placeholder for layout/structure validation
        validation_scores[ValidationLevel.STRUCTURAL] = structural_score
        
        # Comprehensive validation - weighted average
        weights = {
            ValidationLevel.BASIC: 0.2,
            ValidationLevel.SEMANTIC: 0.3,
            ValidationLevel.MEDICAL: 0.4,
            ValidationLevel.STRUCTURAL: 0.1
        }
        
        comprehensive_score = sum(
            validation_scores[level] * weight
            for level, weight in weights.items()
            if level in validation_scores
        )
        validation_scores[ValidationLevel.COMPREHENSIVE] = comprehensive_score
        
        return validation_scores

    def _post_process_result(self,
                           result: ConsensusResult,
                           document_type: str = None,
                           region_type: str = None) -> ConsensusResult:
        """Post-process consensus result for final cleanup."""
        text = result.final_text
        
        # Basic text cleanup using shared utility
        from ...shared.text_utils import normalize_text
        text = normalize_text(text, remove_extra_spaces=True)
        
        # Document-specific post-processing
        if document_type == 'prescription':
            # Ensure medication names are properly capitalized
            words = text.split()
            processed_words = []
            for word in words:
                if re.match(r'^[a-z]+(?:lin|mycin|cillin|pril)$', word, re.IGNORECASE):
                    processed_words.append(word.capitalize())
                else:
                    processed_words.append(word)
            text = ' '.join(processed_words)
        
        elif document_type == 'lab_report':
            # Standardize units
            text = re.sub(r'\bmg/dl\b', 'mg/dL', text, flags=re.IGNORECASE)
            text = re.sub(r'\bmmol/l\b', 'mmol/L', text, flags=re.IGNORECASE)
        
        # Region-specific post-processing
        if region_type == 'date':
            # Standardize date format
            date_pattern = r'\b(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})\b'
            text = re.sub(date_pattern, r'\1/\2/\3', text)
        
        result.final_text = text
        return result

    def _calculate_text_similarities(self, texts: List[str]) -> List[float]:
        """Calculate pairwise text similarities."""
        similarities = []
        
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                sim = difflib.SequenceMatcher(None, texts[i], texts[j]).ratio()
                similarities.append(sim)
        
        return similarities

    def _calculate_similarity_matrix(self, texts: List[str]) -> np.ndarray:
        """Calculate similarity matrix for texts."""
        try:
            # Use TF-IDF for better similarity calculation
            tfidf_matrix = self.tfidf_vectorizer.fit_transform(texts)
            similarity_matrix = cosine_similarity(tfidf_matrix)
            return similarity_matrix
        except:
            # Fallback to simple character-based similarity
            n = len(texts)
            similarity_matrix = np.ones((n, n))
            
            for i in range(n):
                for j in range(n):
                    if i != j:
                        sim = difflib.SequenceMatcher(None, texts[i], texts[j]).ratio()
                        similarity_matrix[i][j] = sim
            
            return similarity_matrix

    def _update_engine_profiles(self,
                              ocr_results: List[OCRResult],
                              document_type: str = None,
                              region_type: str = None):
        """Update engine performance profiles based on current results."""
        with self.lock:
            for result in ocr_results:
                engine_name = result.engine_name
                
                if engine_name not in self.engine_profiles:
                    self.engine_profiles[engine_name] = EnginePerformanceProfile(engine_name)
                
                profile = self.engine_profiles[engine_name]
                
                # Update processing speed
                if result.processing_time > 0:
                    profile.processing_speed = (profile.processing_speed + result.processing_time) / 2
                
                # Update document type performance (would need ground truth for accuracy)
                if document_type:
                    if document_type not in profile.document_type_performance:
                        profile.document_type_performance[document_type] = result.confidence
                    else:
                        current = profile.document_type_performance[document_type]
                        profile.document_type_performance[document_type] = (current + result.confidence) / 2
                
                # Update region type performance
                if region_type:
                    if region_type not in profile.region_type_performance:
                        profile.region_type_performance[region_type] = result.confidence
                    else:
                        current = profile.region_type_performance[region_type]
                        profile.region_type_performance[region_type] = (current + result.confidence) / 2

    def update_performance_feedback(self,
                                  consensus_result: ConsensusResult,
                                  ground_truth: str,
                                  feedback_score: float):
        """Update engine profiles based on ground truth feedback."""
        with self.lock:
            # Calculate accuracy for the consensus
            accuracy = difflib.SequenceMatcher(None, consensus_result.final_text, ground_truth).ratio()
            
            # Update contributing engines
            for engine_name in consensus_result.contributing_engines:
                if engine_name in self.engine_profiles:
                    profile = self.engine_profiles[engine_name]
                    profile.accuracy_scores.append(accuracy)
                    
                    # Update reliability score (exponential moving average)
                    alpha = 0.1
                    profile.reliability_score = (1 - alpha) * profile.reliability_score + alpha * accuracy
                    
                    # Update confidence correlation
                    if len(profile.accuracy_scores) > 5:
                        # Calculate correlation between confidence and accuracy
                        # This is simplified - would need paired confidence/accuracy data
                        recent_accuracies = profile.accuracy_scores[-10:]
                        avg_accuracy = np.mean(recent_accuracies)
                        profile.confidence_correlation = min(avg_accuracy * 1.2, 1.0)

def test_consensus_builder():
    """Test the ConsensusBuilder implementation."""
    print("Testing ConsensusBuilder...")
    
    # Create mock OCR results
    ocr_results = [
        OCRResult(
            engine_name="tesseract",
            text="Patient was prescribed Lisinopril 10mg daily for hypertension",
            confidence=0.85,
            word_confidences=[0.9, 0.8, 0.95, 0.7, 0.9, 0.85, 0.8],
            processing_time=1.2
        ),
        # PaddleOCR inactive — kept for future use
        # OCRResult(
        #     engine_name="paddleocr",
        #     text="Patient was prescribed Lisinopril 10 mg daily for hypertension",
        #     confidence=0.78,
        #     word_confidences=[0.85, 0.75, 0.90, 0.8, 0.85, 0.80, 0.75],
        #     processing_time=0.8
        # ),
        OCRResult(
            engine_name="surya",
            text="Patient was prescribed Lisinopri1 10mg daily for hypertension",
            confidence=0.82,
            word_confidences=[0.88, 0.82, 0.87, 0.6, 0.88, 0.83, 0.79],
            processing_time=2.1
        ),
        OCRResult(
            engine_name="easyocr",
            text="Patient was prescribed Lisinopril 10mg daly for hypertension",
            confidence=0.73,
            word_confidences=[0.80, 0.75, 0.88, 0.9, 0.88, 0.65, 0.82],
            processing_time=1.5
        )
    ]
    
    # Test different consensus methods
    consensus_methods = [
        ConsensusMethod.MAJORITY_VOTE,
        ConsensusMethod.CONFIDENCE_WEIGHTED,
        ConsensusMethod.SIMILARITY_BASED,
        ConsensusMethod.MEDICAL_AWARE,
        ConsensusMethod.HYBRID_ENSEMBLE
    ]
    
    for method in consensus_methods:
        print(f"\n--- Testing {method.value} ---")
        
        builder = ConsensusBuilder(
            consensus_method=method,
            conflict_resolution=ConflictResolution.HIGHEST_CONFIDENCE,
            validation_level=ValidationLevel.MEDICAL,
            confidence_threshold=0.7
        )
        
        result = builder.build_consensus(
            ocr_results=ocr_results,
            document_type="prescription",
            region_type="medication_instructions"
        )
        
        print(f"Final text: {result.final_text}")
        print(f"Confidence: {result.consensus_confidence:.3f}")
        print(f"Contributing engines: {result.contributing_engines}")
        print(f"Engine weights: {result.engine_weights}")
        print(f"Conflicts resolved: {len(result.conflict_resolutions)}")
        print(f"Validation scores: {result.validation_scores}")
        
        if result.alternative_candidates:
            print(f"Alternatives: {result.alternative_candidates[:2]}")
    
    # Test performance feedback
    print("\n--- Testing Performance Feedback ---")
    ground_truth = "Patient was prescribed Lisinopril 10mg daily for hypertension"
    
    builder.update_performance_feedback(result, ground_truth, 0.95)
    
    # Check updated profiles
    for engine_name, profile in builder.engine_profiles.items():
        print(f"{engine_name}: reliability={profile.reliability_score:.3f}, "
              f"speed={profile.processing_speed:.2f}s")
    
    print("\nConsensus builder test completed successfully!")

if __name__ == "__main__":
    test_consensus_builder()