"""
Quality Scoring and Performance Benchmarking System for Healthcare OCR.
Provides comprehensive quality assessment, performance metrics, and benchmarking capabilities.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Union
from enum import Enum
from dataclasses import dataclass, field
import numpy as np
import time
import threading
from collections import defaultdict, deque
import statistics
import json
from pathlib import Path
import difflib
import re
from sklearn.metrics import precision_recall_fscore_support
import nltk
from nltk.translate.bleu_score import sentence_bleu
from nltk.metrics import edit_distance
import psutil
import pickle

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)

class QualityMetric(Enum):
    """Types of quality metrics for OCR assessment."""
    CHARACTER_ERROR_RATE = "character_error_rate"      # CER
    WORD_ERROR_RATE = "word_error_rate"                # WER
    BLEU_SCORE = "bleu_score"                          # BLEU
    EDIT_DISTANCE = "edit_distance"                    # Levenshtein
    CONFIDENCE_ACCURACY = "confidence_accuracy"        # Confidence vs actual accuracy
    MEDICAL_TERM_ACCURACY = "medical_term_accuracy"    # Medical terminology correctness
    LAYOUT_PRESERVATION = "layout_preservation"        # Structure maintenance
    PROCESSING_SPEED = "processing_speed"              # Performance metric
    MEMORY_EFFICIENCY = "memory_efficiency"            # Resource usage
    ENTITY_EXTRACTION = "entity_extraction"            # Medical entity accuracy

class BenchmarkCategory(Enum):
    """Categories for benchmarking."""
    ACCURACY = "accuracy"
    SPEED = "speed"
    RELIABILITY = "reliability"
    RESOURCE_EFFICIENCY = "resource_efficiency"
    MEDICAL_COMPLIANCE = "medical_compliance"
    SCALABILITY = "scalability"

class PerformanceLevel(Enum):
    """Performance level classifications."""
    EXCELLENT = "excellent"      # > 95%
    GOOD = "good"               # 85-95%
    ACCEPTABLE = "acceptable"    # 70-85%
    POOR = "poor"               # 50-70%
    UNACCEPTABLE = "unacceptable" # < 50%

@dataclass
class QualityAssessment:
    """Individual quality assessment result."""
    metric: QualityMetric
    score: float
    raw_value: float
    reference_value: Optional[float] = None
    performance_level: PerformanceLevel = PerformanceLevel.ACCEPTABLE
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

@dataclass
class BenchmarkResult:
    """Comprehensive benchmark result."""
    engine_name: str
    document_type: str
    total_documents: int
    assessments: Dict[QualityMetric, QualityAssessment] = field(default_factory=dict)
    overall_score: float = 0.0
    performance_level: PerformanceLevel = PerformanceLevel.ACCEPTABLE
    processing_stats: Dict[str, float] = field(default_factory=dict)
    resource_usage: Dict[str, float] = field(default_factory=dict)
    error_patterns: Dict[str, int] = field(default_factory=dict)
    recommendations: List[str] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

@dataclass
class PerformanceProfile:
    """Performance profile for an OCR engine."""
    engine_name: str
    benchmarks: Dict[str, BenchmarkResult] = field(default_factory=dict)
    historical_scores: Dict[QualityMetric, deque] = field(default_factory=lambda: defaultdict(lambda: deque(maxlen=100)))
    trend_analysis: Dict[str, float] = field(default_factory=dict)
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    optimal_use_cases: List[str] = field(default_factory=list)
    last_updated: float = field(default_factory=time.time)

class QualityScorer:
    """
    Advanced quality scoring and benchmarking system for OCR engines.
    
    Features:
    - Multiple quality metrics (CER, WER, BLEU, etc.)
    - Medical-specific accuracy assessment
    - Performance benchmarking and comparison
    - Trend analysis and monitoring
    - Automated recommendations
    - Resource efficiency tracking
    """
    
    def __init__(self,
                 medical_lexicon: Optional[Any] = None,
                 reference_standards: Dict[str, Dict] = None,
                 enable_monitoring: bool = True):
        """Initialize quality scorer."""
        self.medical_lexicon = medical_lexicon
        self.reference_standards = reference_standards or {}
        self.enable_monitoring = enable_monitoring
        
        # Performance profiles for engines
        self.performance_profiles: Dict[str, PerformanceProfile] = {}
        
        # Quality thresholds
        self.quality_thresholds = {
            QualityMetric.CHARACTER_ERROR_RATE: {
                PerformanceLevel.EXCELLENT: 0.02,      # < 2%
                PerformanceLevel.GOOD: 0.05,           # < 5%
                PerformanceLevel.ACCEPTABLE: 0.10,     # < 10%
                PerformanceLevel.POOR: 0.20,           # < 20%
            },
            QualityMetric.WORD_ERROR_RATE: {
                PerformanceLevel.EXCELLENT: 0.05,      # < 5%
                PerformanceLevel.GOOD: 0.10,           # < 10%
                PerformanceLevel.ACCEPTABLE: 0.15,     # < 15%
                PerformanceLevel.POOR: 0.30,           # < 30%
            },
            QualityMetric.BLEU_SCORE: {
                PerformanceLevel.EXCELLENT: 0.90,      # > 90%
                PerformanceLevel.GOOD: 0.80,           # > 80%
                PerformanceLevel.ACCEPTABLE: 0.70,     # > 70%
                PerformanceLevel.POOR: 0.50,           # > 50%
            },
            QualityMetric.CONFIDENCE_ACCURACY: {
                PerformanceLevel.EXCELLENT: 0.90,      # > 90% correlation
                PerformanceLevel.GOOD: 0.80,           # > 80%
                PerformanceLevel.ACCEPTABLE: 0.70,     # > 70%
                PerformanceLevel.POOR: 0.50,           # > 50%
            },
            QualityMetric.MEDICAL_TERM_ACCURACY: {
                PerformanceLevel.EXCELLENT: 0.95,      # > 95%
                PerformanceLevel.GOOD: 0.90,           # > 90%
                PerformanceLevel.ACCEPTABLE: 0.80,     # > 80%
                PerformanceLevel.POOR: 0.70,           # > 70%
            }
        }
        
        # Medical term patterns for validation
        self.medical_patterns = {
            'medications': r'\b[A-Z][a-z]+(?:lin|mycin|cillin|pril|sartan|statin|zole|pine|ide)\b',
            'dosages': r'\b\d+(?:\.\d+)?\s*(?:mg|ml|g|mcg|μg|units?|iu)\b',
            'lab_values': r'\b\d+(?:\.\d+)?\s*(?:mg/dL|mmol/L|g/L|U/L|mEq/L)\b',
            'vital_signs': r'\b(?:BP|HR|RR|O2|Temp):\s*\d+(?:/\d+)?(?:\s*mmHg|bpm|°F|°C|%)?',
            'dates': r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b',
            'identifiers': r'\b(?:MRN|DOB|SSN)[:\s]*[\d-]+\b'
        }
        
        # Benchmark datasets and standards
        self.benchmark_datasets = {}
        self.performance_baselines = {}
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Start monitoring if enabled
        if self.enable_monitoring:
            self.start_performance_monitoring()
            
        logger.info("QualityScorer initialized with comprehensive assessment capabilities")

    def assess_quality(self,
                      predicted_text: str,
                      ground_truth: str,
                      engine_name: str,
                      confidence: float = None,
                      processing_time: float = None,
                      memory_usage: float = None,
                      document_type: str = None,
                      context: Dict[str, Any] = None) -> Dict[QualityMetric, QualityAssessment]:
        """
        Perform comprehensive quality assessment of OCR results.
        
        Args:
            predicted_text: OCR output text
            ground_truth: Reference/correct text
            engine_name: Name of the OCR engine
            confidence: Engine confidence score
            processing_time: Time taken for processing
            memory_usage: Memory consumed during processing
            document_type: Type of document processed
            context: Additional context information
            
        Returns:
            Dictionary of quality assessments by metric
        """
        assessments = {}
        
        try:
            # Character Error Rate (CER)
            cer = self._calculate_cer(predicted_text, ground_truth)
            assessments[QualityMetric.CHARACTER_ERROR_RATE] = QualityAssessment(
                metric=QualityMetric.CHARACTER_ERROR_RATE,
                score=1.0 - cer,  # Convert error rate to accuracy score
                raw_value=cer,
                performance_level=self._classify_performance(QualityMetric.CHARACTER_ERROR_RATE, cer),
                details={'error_rate': cer, 'character_differences': self._get_character_differences(predicted_text, ground_truth)}
            )
            
            # Word Error Rate (WER)
            wer = self._calculate_wer(predicted_text, ground_truth)
            assessments[QualityMetric.WORD_ERROR_RATE] = QualityAssessment(
                metric=QualityMetric.WORD_ERROR_RATE,
                score=1.0 - wer,
                raw_value=wer,
                performance_level=self._classify_performance(QualityMetric.WORD_ERROR_RATE, wer),
                details={'error_rate': wer, 'word_differences': self._get_word_differences(predicted_text, ground_truth)}
            )
            
            # BLEU Score
            bleu = self._calculate_bleu_score(predicted_text, ground_truth)
            assessments[QualityMetric.BLEU_SCORE] = QualityAssessment(
                metric=QualityMetric.BLEU_SCORE,
                score=bleu,
                raw_value=bleu,
                performance_level=self._classify_performance(QualityMetric.BLEU_SCORE, bleu),
                details={'bleu_score': bleu}
            )
            
            # Edit Distance (normalized)
            edit_dist = self._calculate_normalized_edit_distance(predicted_text, ground_truth)
            assessments[QualityMetric.EDIT_DISTANCE] = QualityAssessment(
                metric=QualityMetric.EDIT_DISTANCE,
                score=1.0 - edit_dist,
                raw_value=edit_dist,
                details={'normalized_distance': edit_dist}
            )
            
            # Confidence Accuracy (if confidence provided)
            if confidence is not None:
                conf_accuracy = self._assess_confidence_accuracy(
                    predicted_text, ground_truth, confidence
                )
                assessments[QualityMetric.CONFIDENCE_ACCURACY] = QualityAssessment(
                    metric=QualityMetric.CONFIDENCE_ACCURACY,
                    score=conf_accuracy,
                    raw_value=conf_accuracy,
                    reference_value=confidence,
                    performance_level=self._classify_performance(QualityMetric.CONFIDENCE_ACCURACY, conf_accuracy),
                    details={'confidence': confidence, 'actual_accuracy': conf_accuracy}
                )
            
            # Medical Term Accuracy
            medical_accuracy = self._assess_medical_term_accuracy(predicted_text, ground_truth)
            assessments[QualityMetric.MEDICAL_TERM_ACCURACY] = QualityAssessment(
                metric=QualityMetric.MEDICAL_TERM_ACCURACY,
                score=medical_accuracy,
                raw_value=medical_accuracy,
                performance_level=self._classify_performance(QualityMetric.MEDICAL_TERM_ACCURACY, medical_accuracy),
                details=self._get_medical_term_details(predicted_text, ground_truth)
            )
            
            # Layout Preservation (simplified assessment)
            layout_score = self._assess_layout_preservation(predicted_text, ground_truth)
            assessments[QualityMetric.LAYOUT_PRESERVATION] = QualityAssessment(
                metric=QualityMetric.LAYOUT_PRESERVATION,
                score=layout_score,
                raw_value=layout_score,
                details={'layout_similarity': layout_score}
            )
            
            # Processing Speed (if provided)
            if processing_time is not None:
                speed_score = self._assess_processing_speed(processing_time, len(predicted_text))
                assessments[QualityMetric.PROCESSING_SPEED] = QualityAssessment(
                    metric=QualityMetric.PROCESSING_SPEED,
                    score=speed_score,
                    raw_value=processing_time,
                    details={
                        'processing_time': processing_time,
                        'characters_per_second': len(predicted_text) / max(processing_time, 0.001),
                        'speed_rating': self._classify_speed_performance(processing_time, len(predicted_text))
                    }
                )
            
            # Memory Efficiency (if provided)
            if memory_usage is not None:
                memory_score = self._assess_memory_efficiency(memory_usage, len(predicted_text))
                assessments[QualityMetric.MEMORY_EFFICIENCY] = QualityAssessment(
                    metric=QualityMetric.MEMORY_EFFICIENCY,
                    score=memory_score,
                    raw_value=memory_usage,
                    details={
                        'memory_mb': memory_usage,
                        'memory_per_character': memory_usage / max(len(predicted_text), 1),
                        'efficiency_rating': self._classify_memory_efficiency(memory_usage, len(predicted_text))
                    }
                )
            
            # Entity Extraction Assessment (if medical lexicon available)
            if self.medical_lexicon:
                entity_score = self._assess_entity_extraction(predicted_text, ground_truth)
                assessments[QualityMetric.ENTITY_EXTRACTION] = QualityAssessment(
                    metric=QualityMetric.ENTITY_EXTRACTION,
                    score=entity_score,
                    raw_value=entity_score,
                    details=self._get_entity_extraction_details(predicted_text, ground_truth)
                )
            
            # Update performance profile
            self._update_performance_profile(engine_name, assessments, document_type)
            
            logger.info(f"Quality assessment completed for {engine_name}: "
                       f"CER={cer:.3f}, WER={wer:.3f}, BLEU={bleu:.3f}")
            
            return assessments
            
        except Exception as e:
            logger.error(f"Error in quality assessment: {str(e)}")
            return {}

    def benchmark_engine(self,
                        engine_name: str,
                        test_cases: List[Dict[str, Any]],
                        document_type: str = "general") -> BenchmarkResult:
        """
        Perform comprehensive benchmarking of an OCR engine.
        
        Args:
            engine_name: Name of the engine to benchmark
            test_cases: List of test cases with predicted/ground_truth pairs
            document_type: Type of documents being tested
            
        Returns:
            BenchmarkResult with comprehensive analysis
        """
        start_time = time.time()
        
        benchmark_result = BenchmarkResult(
            engine_name=engine_name,
            document_type=document_type,
            total_documents=len(test_cases)
        )
        
        # Collect all assessments
        all_assessments = defaultdict(list)
        processing_times = []
        memory_usages = []
        confidences = []
        error_patterns = defaultdict(int)
        
        for i, test_case in enumerate(test_cases):
            try:
                predicted = test_case.get('predicted_text', '')
                ground_truth = test_case.get('ground_truth', '')
                confidence = test_case.get('confidence')
                processing_time = test_case.get('processing_time')
                memory_usage = test_case.get('memory_usage')
                
                # Assess quality for this test case
                assessments = self.assess_quality(
                    predicted_text=predicted,
                    ground_truth=ground_truth,
                    engine_name=engine_name,
                    confidence=confidence,
                    processing_time=processing_time,
                    memory_usage=memory_usage,
                    document_type=document_type,
                    context={'test_case_id': i}
                )
                
                # Collect assessments by metric
                for metric, assessment in assessments.items():
                    all_assessments[metric].append(assessment)
                
                # Collect performance data
                if processing_time:
                    processing_times.append(processing_time)
                if memory_usage:
                    memory_usages.append(memory_usage)
                if confidence:
                    confidences.append(confidence)
                
                # Analyze error patterns
                self._analyze_error_patterns(predicted, ground_truth, error_patterns)
                
            except Exception as e:
                logger.error(f"Error processing test case {i}: {str(e)}")
                continue
        
        # Aggregate results by metric
        for metric, assessments_list in all_assessments.items():
            if assessments_list:
                scores = [a.score for a in assessments_list]
                raw_values = [a.raw_value for a in assessments_list]
                
                avg_score = np.mean(scores)
                avg_raw = np.mean(raw_values)
                
                # Create aggregated assessment
                benchmark_result.assessments[metric] = QualityAssessment(
                    metric=metric,
                    score=avg_score,
                    raw_value=avg_raw,
                    performance_level=self._classify_performance(metric, avg_raw),
                    details={
                        'mean_score': avg_score,
                        'std_score': np.std(scores),
                        'min_score': np.min(scores),
                        'max_score': np.max(scores),
                        'sample_count': len(scores)
                    }
                )
        
        # Calculate overall score (weighted average)
        if benchmark_result.assessments:
            metric_weights = {
                QualityMetric.CHARACTER_ERROR_RATE: 0.25,
                QualityMetric.WORD_ERROR_RATE: 0.25,
                QualityMetric.BLEU_SCORE: 0.15,
                QualityMetric.MEDICAL_TERM_ACCURACY: 0.20,
                QualityMetric.CONFIDENCE_ACCURACY: 0.10,
                QualityMetric.PROCESSING_SPEED: 0.05
            }
            
            weighted_sum = 0.0
            total_weight = 0.0
            
            for metric, assessment in benchmark_result.assessments.items():
                weight = metric_weights.get(metric, 0.0)
                if weight > 0:
                    weighted_sum += assessment.score * weight
                    total_weight += weight
            
            if total_weight > 0:
                benchmark_result.overall_score = weighted_sum / total_weight
        
        # Processing statistics
        if processing_times:
            benchmark_result.processing_stats = {
                'mean_time': np.mean(processing_times),
                'std_time': np.std(processing_times),
                'min_time': np.min(processing_times),
                'max_time': np.max(processing_times),
                'total_time': np.sum(processing_times),
                'throughput': len(processing_times) / np.sum(processing_times)
            }
        
        # Resource usage
        if memory_usages:
            benchmark_result.resource_usage = {
                'mean_memory': np.mean(memory_usages),
                'max_memory': np.max(memory_usages),
                'total_memory_time': np.sum(memory_usages)
            }
        
        # Error patterns
        benchmark_result.error_patterns = dict(error_patterns)
        
        # Performance level classification
        benchmark_result.performance_level = self._classify_overall_performance(benchmark_result.overall_score)
        
        # Generate recommendations
        benchmark_result.recommendations = self._generate_recommendations(benchmark_result)
        
        # Total benchmark time
        benchmark_time = time.time() - start_time
        benchmark_result.processing_stats['benchmark_time'] = benchmark_time
        
        logger.info(f"Benchmark completed for {engine_name}: "
                   f"Overall Score={benchmark_result.overall_score:.3f}, "
                   f"Level={benchmark_result.performance_level.value}")
        
        return benchmark_result

    def compare_engines(self,
                       benchmark_results: List[BenchmarkResult],
                       metrics: List[QualityMetric] = None) -> Dict[str, Any]:
        """
        Compare multiple OCR engines based on benchmark results.
        
        Args:
            benchmark_results: List of benchmark results to compare
            metrics: Specific metrics to compare (None for all)
            
        Returns:
            Comparison analysis with rankings and insights
        """
        if not benchmark_results:
            return {}
        
        if metrics is None:
            # Get all available metrics from the first result
            metrics = list(benchmark_results[0].assessments.keys())
        
        comparison = {
            'engines': [r.engine_name for r in benchmark_results],
            'document_type': benchmark_results[0].document_type,
            'metric_comparisons': {},
            'rankings': {},
            'summary': {},
            'recommendations': []
        }
        
        # Compare each metric
        for metric in metrics:
            metric_data = {
                'scores': [],
                'raw_values': [],
                'performance_levels': [],
                'winner': None,
                'rankings': []
            }
            
            # Collect data for this metric
            for result in benchmark_results:
                if metric in result.assessments:
                    assessment = result.assessments[metric]
                    metric_data['scores'].append(assessment.score)
                    metric_data['raw_values'].append(assessment.raw_value)
                    metric_data['performance_levels'].append(assessment.performance_level.value)
                else:
                    metric_data['scores'].append(0.0)
                    metric_data['raw_values'].append(0.0)
                    metric_data['performance_levels'].append(PerformanceLevel.UNACCEPTABLE.value)
            
            # Determine winner and rankings
            if metric_data['scores']:
                # For error rates, lower is better; for accuracy scores, higher is better
                if metric in [QualityMetric.CHARACTER_ERROR_RATE, QualityMetric.WORD_ERROR_RATE, QualityMetric.EDIT_DISTANCE]:
                    best_idx = np.argmin(metric_data['raw_values'])
                    sorted_indices = np.argsort(metric_data['raw_values'])
                else:
                    best_idx = np.argmax(metric_data['scores'])
                    sorted_indices = np.argsort(metric_data['scores'])[::-1]
                
                metric_data['winner'] = benchmark_results[best_idx].engine_name
                metric_data['rankings'] = [benchmark_results[i].engine_name for i in sorted_indices]
            
            comparison['metric_comparisons'][metric.value] = metric_data
        
        # Overall rankings based on overall scores
        overall_scores = [(r.engine_name, r.overall_score) for r in benchmark_results]
        overall_scores.sort(key=lambda x: x[1], reverse=True)
        comparison['rankings']['overall'] = [name for name, _ in overall_scores]
        
        # Summary statistics
        comparison['summary'] = {
            'best_overall': overall_scores[0][0] if overall_scores else None,
            'score_range': (
                min(r.overall_score for r in benchmark_results),
                max(r.overall_score for r in benchmark_results)
            ),
            'performance_distribution': {
                level.value: sum(1 for r in benchmark_results if r.performance_level == level)
                for level in PerformanceLevel
            }
        }
        
        # Generate comparison recommendations
        comparison['recommendations'] = self._generate_comparison_recommendations(
            benchmark_results, comparison
        )
        
        return comparison

    def _calculate_cer(self, predicted: str, ground_truth: str) -> float:
        """Calculate Character Error Rate."""
        if not ground_truth:
            return 1.0 if predicted else 0.0
        
        distance = edit_distance(predicted, ground_truth)
        return distance / len(ground_truth)

    def _calculate_wer(self, predicted: str, ground_truth: str) -> float:
        """Calculate Word Error Rate."""
        pred_words = predicted.split()
        true_words = ground_truth.split()
        
        if not true_words:
            return 1.0 if pred_words else 0.0
        
        distance = edit_distance(pred_words, true_words)
        return distance / len(true_words)

    def _calculate_bleu_score(self, predicted: str, ground_truth: str) -> float:
        """Calculate BLEU score."""
        try:
            reference = [ground_truth.split()]
            candidate = predicted.split()
            
            if not candidate:
                return 0.0
            
            # Use smoothing function for short sentences
            smoothing_function = nltk.translate.bleu_score.SmoothingFunction().method1
            return sentence_bleu(reference, candidate, smoothing_function=smoothing_function)
        except:
            return 0.0

    def _calculate_normalized_edit_distance(self, predicted: str, ground_truth: str) -> float:
        """Calculate normalized edit distance."""
        if not ground_truth and not predicted:
            return 0.0
        
        max_len = max(len(predicted), len(ground_truth))
        if max_len == 0:
            return 0.0
        
        distance = edit_distance(predicted, ground_truth)
        return distance / max_len

    def _assess_confidence_accuracy(self, predicted: str, ground_truth: str, confidence: float) -> float:
        """Assess how well confidence correlates with actual accuracy."""
        # Calculate actual accuracy (1 - CER)
        actual_accuracy = 1.0 - self._calculate_cer(predicted, ground_truth)
        
        # Calculate correlation (simplified as inverse of absolute difference)
        correlation = 1.0 - abs(confidence - actual_accuracy)
        return max(0.0, correlation)

    def _assess_medical_term_accuracy(self, predicted: str, ground_truth: str) -> float:
        """Assess accuracy of medical terms specifically."""
        # Extract medical terms from both texts
        pred_terms = self._extract_medical_terms(predicted)
        true_terms = self._extract_medical_terms(ground_truth)
        
        if not true_terms:
            return 1.0 if not pred_terms else 0.0
        
        # Calculate precision, recall, and F1 for medical terms
        true_positives = len(pred_terms.intersection(true_terms))
        false_positives = len(pred_terms - true_terms)
        false_negatives = len(true_terms - pred_terms)
        
        if true_positives + false_positives == 0:
            precision = 1.0 if false_negatives == 0 else 0.0
        else:
            precision = true_positives / (true_positives + false_positives)
        
        if true_positives + false_negatives == 0:
            recall = 1.0
        else:
            recall = true_positives / (true_positives + false_negatives)
        
        if precision + recall == 0:
            return 0.0
        
        f1_score = 2 * (precision * recall) / (precision + recall)
        return f1_score

    def _extract_medical_terms(self, text: str) -> set:
        """Extract medical terms from text."""
        terms = set()
        
        # Use patterns to find medical terms
        for pattern_name, pattern in self.medical_patterns.items():
            matches = re.findall(pattern, text, re.IGNORECASE)
            terms.update(match.lower() for match in matches)
        
        # Use medical lexicon if available
        if self.medical_lexicon:
            words = text.split()
            for word in words:
                if self.medical_lexicon.is_medical_term(word):
                    terms.add(word.lower())
        
        return terms

    def _assess_layout_preservation(self, predicted: str, ground_truth: str) -> float:
        """Assess how well the layout structure is preserved."""
        # Simplified layout assessment based on line breaks and spacing
        pred_lines = predicted.split('\n')
        true_lines = ground_truth.split('\n')
        
        # Compare number of lines
        line_similarity = 1.0 - abs(len(pred_lines) - len(true_lines)) / max(len(true_lines), 1)
        
        # Compare average line lengths
        pred_avg_len = np.mean([len(line) for line in pred_lines]) if pred_lines else 0
        true_avg_len = np.mean([len(line) for line in true_lines]) if true_lines else 0
        
        if true_avg_len == 0:
            length_similarity = 1.0 if pred_avg_len == 0 else 0.0
        else:
            length_similarity = 1.0 - abs(pred_avg_len - true_avg_len) / true_avg_len
        
        # Combine metrics
        return (line_similarity + length_similarity) / 2

    def _assess_processing_speed(self, processing_time: float, text_length: int) -> float:
        """Assess processing speed performance."""
        if processing_time <= 0:
            return 1.0
        
        chars_per_second = text_length / processing_time
        
        # Define speed benchmarks (characters per second)
        excellent_speed = 1000  # > 1000 chars/sec
        good_speed = 500       # > 500 chars/sec
        acceptable_speed = 100  # > 100 chars/sec
        
        if chars_per_second >= excellent_speed:
            return 1.0
        elif chars_per_second >= good_speed:
            return 0.8
        elif chars_per_second >= acceptable_speed:
            return 0.6
        else:
            return max(0.2, chars_per_second / acceptable_speed * 0.6)

    def _assess_memory_efficiency(self, memory_usage: float, text_length: int) -> float:
        """Assess memory efficiency."""
        if text_length == 0:
            return 1.0 if memory_usage == 0 else 0.0
        
        memory_per_char = memory_usage / text_length
        
        # Define memory efficiency benchmarks (MB per character)
        excellent_efficiency = 0.001   # < 1KB per char
        good_efficiency = 0.01         # < 10KB per char
        acceptable_efficiency = 0.1    # < 100KB per char
        
        if memory_per_char <= excellent_efficiency:
            return 1.0
        elif memory_per_char <= good_efficiency:
            return 0.8
        elif memory_per_char <= acceptable_efficiency:
            return 0.6
        else:
            return max(0.2, acceptable_efficiency / memory_per_char * 0.6)

    def _assess_entity_extraction(self, predicted: str, ground_truth: str) -> float:
        """Assess medical entity extraction accuracy."""
        if not self.medical_lexicon:
            return 0.5  # Default score if no lexicon
        
        # This would integrate with NER models for more sophisticated assessment
        # For now, use medical term accuracy as proxy
        return self._assess_medical_term_accuracy(predicted, ground_truth)

    def _classify_performance(self, metric: QualityMetric, value: float) -> PerformanceLevel:
        """Classify performance level based on metric value."""
        thresholds = self.quality_thresholds.get(metric, {})
        
        if metric in [QualityMetric.CHARACTER_ERROR_RATE, QualityMetric.WORD_ERROR_RATE, QualityMetric.EDIT_DISTANCE]:
            # Lower is better for error rates
            if value <= thresholds.get(PerformanceLevel.EXCELLENT, 0.02):
                return PerformanceLevel.EXCELLENT
            elif value <= thresholds.get(PerformanceLevel.GOOD, 0.05):
                return PerformanceLevel.GOOD
            elif value <= thresholds.get(PerformanceLevel.ACCEPTABLE, 0.10):
                return PerformanceLevel.ACCEPTABLE
            elif value <= thresholds.get(PerformanceLevel.POOR, 0.20):
                return PerformanceLevel.POOR
            else:
                return PerformanceLevel.UNACCEPTABLE
        else:
            # Higher is better for accuracy scores
            if value >= thresholds.get(PerformanceLevel.EXCELLENT, 0.95):
                return PerformanceLevel.EXCELLENT
            elif value >= thresholds.get(PerformanceLevel.GOOD, 0.85):
                return PerformanceLevel.GOOD
            elif value >= thresholds.get(PerformanceLevel.ACCEPTABLE, 0.70):
                return PerformanceLevel.ACCEPTABLE
            elif value >= thresholds.get(PerformanceLevel.POOR, 0.50):
                return PerformanceLevel.POOR
            else:
                return PerformanceLevel.UNACCEPTABLE

    def _classify_overall_performance(self, overall_score: float) -> PerformanceLevel:
        """Classify overall performance level."""
        if overall_score >= 0.95:
            return PerformanceLevel.EXCELLENT
        elif overall_score >= 0.85:
            return PerformanceLevel.GOOD
        elif overall_score >= 0.70:
            return PerformanceLevel.ACCEPTABLE
        elif overall_score >= 0.50:
            return PerformanceLevel.POOR
        else:
            return PerformanceLevel.UNACCEPTABLE

    def _classify_speed_performance(self, processing_time: float, text_length: int) -> str:
        """Classify speed performance."""
        chars_per_second = text_length / max(processing_time, 0.001)
        
        if chars_per_second >= 1000:
            return "excellent"
        elif chars_per_second >= 500:
            return "good"
        elif chars_per_second >= 100:
            return "acceptable"
        else:
            return "poor"

    def _classify_memory_efficiency(self, memory_usage: float, text_length: int) -> str:
        """Classify memory efficiency."""
        memory_per_char = memory_usage / max(text_length, 1)
        
        if memory_per_char <= 0.001:
            return "excellent"
        elif memory_per_char <= 0.01:
            return "good"
        elif memory_per_char <= 0.1:
            return "acceptable"
        else:
            return "poor"

    def _get_character_differences(self, predicted: str, ground_truth: str) -> Dict[str, Any]:
        """Get detailed character-level differences."""
        differ = difflib.SequenceMatcher(None, predicted, ground_truth)
        differences = {
            'insertions': 0,
            'deletions': 0,
            'substitutions': 0,
            'matches': 0
        }
        
        for tag, i1, i2, j1, j2 in differ.get_opcodes():
            if tag == 'replace':
                differences['substitutions'] += max(i2 - i1, j2 - j1)
            elif tag == 'delete':
                differences['deletions'] += i2 - i1
            elif tag == 'insert':
                differences['insertions'] += j2 - j1
            elif tag == 'equal':
                differences['matches'] += i2 - i1
        
        return differences

    def _get_word_differences(self, predicted: str, ground_truth: str) -> Dict[str, Any]:
        """Get detailed word-level differences."""
        pred_words = predicted.split()
        true_words = ground_truth.split()
        
        differ = difflib.SequenceMatcher(None, pred_words, true_words)
        differences = {
            'word_insertions': 0,
            'word_deletions': 0,
            'word_substitutions': 0,
            'word_matches': 0
        }
        
        for tag, i1, i2, j1, j2 in differ.get_opcodes():
            if tag == 'replace':
                differences['word_substitutions'] += max(i2 - i1, j2 - j1)
            elif tag == 'delete':
                differences['word_deletions'] += i2 - i1
            elif tag == 'insert':
                differences['word_insertions'] += j2 - j1
            elif tag == 'equal':
                differences['word_matches'] += i2 - i1
        
        return differences

    def _get_medical_term_details(self, predicted: str, ground_truth: str) -> Dict[str, Any]:
        """Get detailed medical term analysis."""
        pred_terms = self._extract_medical_terms(predicted)
        true_terms = self._extract_medical_terms(ground_truth)
        
        return {
            'predicted_terms': list(pred_terms),
            'ground_truth_terms': list(true_terms),
            'correct_terms': list(pred_terms.intersection(true_terms)),
            'missed_terms': list(true_terms - pred_terms),
            'false_terms': list(pred_terms - true_terms),
            'term_count_predicted': len(pred_terms),
            'term_count_ground_truth': len(true_terms)
        }

    def _get_entity_extraction_details(self, predicted: str, ground_truth: str) -> Dict[str, Any]:
        """Get detailed entity extraction analysis."""
        # Placeholder for more sophisticated entity analysis
        return self._get_medical_term_details(predicted, ground_truth)

    def _analyze_error_patterns(self, predicted: str, ground_truth: str, error_patterns: Dict[str, int]):
        """Analyze and categorize error patterns."""
        # Common OCR error patterns
        common_errors = {
            '0_O': ['0', 'O'],
            '1_I_l': ['1', 'I', 'l'],
            '5_S': ['5', 'S'],
            '8_B': ['8', 'B'],
            '6_G': ['6', 'G'],
            'rn_m': ['rn', 'm'],
            'cl_d': ['cl', 'd']
        }
        
        # Check for character-level errors
        for error_name, chars in common_errors.items():
            for char1 in chars:
                for char2 in chars:
                    if char1 != char2:
                        if char1 in ground_truth and char2 in predicted:
                            # Check if this substitution actually occurred
                            gt_positions = [i for i, c in enumerate(ground_truth) if c == char1]
                            for pos in gt_positions:
                                if pos < len(predicted) and predicted[pos] == char2:
                                    error_patterns[f"substitution_{error_name}"] += 1

    def _update_performance_profile(self, engine_name: str, assessments: Dict[QualityMetric, QualityAssessment], document_type: str):
        """Update performance profile for an engine."""
        with self.lock:
            if engine_name not in self.performance_profiles:
                self.performance_profiles[engine_name] = PerformanceProfile(engine_name=engine_name)
            
            profile = self.performance_profiles[engine_name]
            
            # Update historical scores
            for metric, assessment in assessments.items():
                profile.historical_scores[metric].append(assessment.score)
            
            profile.last_updated = time.time()

    def _generate_recommendations(self, benchmark_result: BenchmarkResult) -> List[str]:
        """Generate recommendations based on benchmark results."""
        recommendations = []
        
        # Analyze each metric and provide specific recommendations
        for metric, assessment in benchmark_result.assessments.items():
            if assessment.performance_level in [PerformanceLevel.POOR, PerformanceLevel.UNACCEPTABLE]:
                
                if metric == QualityMetric.CHARACTER_ERROR_RATE:
                    if assessment.raw_value > 0.15:
                        recommendations.append("Consider preprocessing to improve image quality (denoising, deskewing)")
                        recommendations.append("Verify OCR engine configuration for optimal character recognition")
                
                elif metric == QualityMetric.WORD_ERROR_RATE:
                    if assessment.raw_value > 0.20:
                        recommendations.append("Enable dictionary-based post-processing for word correction")
                        recommendations.append("Consider using medical lexicon for healthcare-specific terms")
                
                elif metric == QualityMetric.MEDICAL_TERM_ACCURACY:
                    if assessment.score < 0.80:
                        recommendations.append("Integrate comprehensive medical terminology database")
                        recommendations.append("Enable medical spell-checking and correction")
                
                elif metric == QualityMetric.PROCESSING_SPEED:
                    recommendations.append("Consider optimizing OCR engine settings for speed")
                    recommendations.append("Evaluate hardware resources and consider GPU acceleration")
                
                elif metric == QualityMetric.MEMORY_EFFICIENCY:
                    recommendations.append("Optimize memory usage through batch size adjustment")
                    recommendations.append("Consider image downsampling for large documents")
        
        # Overall performance recommendations
        if benchmark_result.overall_score < 0.70:
            recommendations.append("Overall performance below acceptable threshold - consider alternative OCR engine")
            recommendations.append("Implement multi-engine consensus for improved accuracy")
        
        return recommendations[:5]  # Limit to top 5 recommendations

    def _generate_comparison_recommendations(self, benchmark_results: List[BenchmarkResult], comparison: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on engine comparison."""
        recommendations = []
        
        best_overall = comparison['summary']['best_overall']
        if best_overall:
            recommendations.append(f"Primary recommendation: Use {best_overall} for optimal overall performance")
        
        # Analyze metric-specific winners
        metric_winners = {}
        for metric, data in comparison['metric_comparisons'].items():
            if data['winner']:
                metric_winners[metric] = data['winner']
        
        # Speed vs accuracy trade-offs
        speed_winner = metric_winners.get('processing_speed')
        accuracy_winner = metric_winners.get('character_error_rate')
        
        if speed_winner and accuracy_winner and speed_winner != accuracy_winner:
            recommendations.append(f"For speed-critical applications, consider {speed_winner}")
            recommendations.append(f"For accuracy-critical applications, consider {accuracy_winner}")
        
        # Medical-specific recommendations
        medical_winner = metric_winners.get('medical_term_accuracy')
        if medical_winner and medical_winner != best_overall:
            recommendations.append(f"For medical documents, consider {medical_winner} for better medical term recognition")
        
        return recommendations[:5]

    def start_performance_monitoring(self):
        """Start background performance monitoring."""
        if not self.enable_monitoring:
            return
        
        def monitor_loop():
            while self.enable_monitoring:
                try:
                    # Monitor system resources
                    cpu_percent = psutil.cpu_percent()
                    memory = psutil.virtual_memory()
                    
                    # Log performance warnings
                    if cpu_percent > 90:
                        logger.warning(f"High CPU usage: {cpu_percent:.1f}%")
                    if memory.percent > 90:
                        logger.warning(f"High memory usage: {memory.percent:.1f}%")
                    
                    time.sleep(10)  # Monitor every 10 seconds
                    
                except Exception as e:
                    logger.error(f"Error in performance monitoring: {str(e)}")
                    time.sleep(30)
        
        monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
        monitor_thread.start()

    def save_performance_data(self, filepath: str):
        """Save performance profiles and benchmarks to disk."""
        try:
            data = {
                'performance_profiles': {},
                'quality_thresholds': {k.value: v for k, v in self.quality_thresholds.items()},
                'timestamp': time.time()
            }
            
            # Convert profiles to serializable format
            for engine_name, profile in self.performance_profiles.items():
                profile_data = {
                    'engine_name': profile.engine_name,
                    'benchmarks': profile.benchmarks,
                    'historical_scores': {
                        metric.value: list(scores) 
                        for metric, scores in profile.historical_scores.items()
                    },
                    'strengths': profile.strengths,
                    'weaknesses': profile.weaknesses,
                    'last_updated': profile.last_updated
                }
                data['performance_profiles'][engine_name] = profile_data
            
            with open(filepath, 'wb') as f:
                pickle.dump(data, f)
                
            logger.info(f"Performance data saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving performance data: {str(e)}")

    def load_performance_data(self, filepath: str):
        """Load performance profiles and benchmarks from disk."""
        try:
            if not Path(filepath).exists():
                return
                
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            
            # Restore performance profiles
            for engine_name, profile_data in data.get('performance_profiles', {}).items():
                profile = PerformanceProfile(engine_name=engine_name)
                profile.benchmarks = profile_data.get('benchmarks', {})
                profile.strengths = profile_data.get('strengths', [])
                profile.weaknesses = profile_data.get('weaknesses', [])
                profile.last_updated = profile_data.get('last_updated', time.time())
                
                # Restore historical scores
                historical_scores = profile_data.get('historical_scores', {})
                for metric_str, scores in historical_scores.items():
                    try:
                        metric = QualityMetric(metric_str)
                        profile.historical_scores[metric] = deque(scores, maxlen=100)
                    except ValueError:
                        continue
                
                self.performance_profiles[engine_name] = profile
            
            logger.info(f"Performance data loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading performance data: {str(e)}")

def test_quality_scorer():
    """Test the QualityScorer implementation."""
    print("Testing QualityScorer...")
    
    # Initialize scorer
    scorer = QualityScorer(enable_monitoring=True)
    
    # Test quality assessment
    print("\n--- Testing Quality Assessment ---")
    
    predicted_text = "Patient was prescribed Lisinopril 10mg daily for hypertension"
    ground_truth = "Patient was prescribed Lisinopril 10mg daily for hypertension"
    
    assessments = scorer.assess_quality(
        predicted_text=predicted_text,
        ground_truth=ground_truth,
        engine_name="tesseract",
        confidence=0.85,
        processing_time=1.2,
        memory_usage=150.0,
        document_type="prescription"
    )
    
    print("Quality Assessments:")
    for metric, assessment in assessments.items():
        print(f"  {metric.value}:")
        print(f"    Score: {assessment.score:.3f}")
        print(f"    Performance: {assessment.performance_level.value}")
        if assessment.details:
            print(f"    Details: {list(assessment.details.keys())}")
    
    # Test with errors
    print("\n--- Testing with OCR Errors ---")
    
    predicted_with_errors = "Patient was prescribed Lisinopri1 10mg daly for hypertension"
    
    # PaddleOCR inactive — kept for future use
    # error_assessments = scorer.assess_quality(
    #     predicted_text=predicted_with_errors,
    #     ground_truth=ground_truth,
    #     engine_name="paddleocr",
    #     confidence=0.72,
    #     processing_time=0.8,
    #     memory_usage=120.0,
    #     document_type="prescription"
    # )
    error_assessments = scorer.assess_quality(
        predicted_text=predicted_with_errors,
        ground_truth=ground_truth,
        engine_name="tesseract",
        confidence=0.72,
        processing_time=0.8,
        memory_usage=120.0,
        document_type="prescription"
    )
    
    print("Error Assessments:")
    for metric in [QualityMetric.CHARACTER_ERROR_RATE, QualityMetric.WORD_ERROR_RATE, QualityMetric.MEDICAL_TERM_ACCURACY]:
        if metric in error_assessments:
            assessment = error_assessments[metric]
            print(f"  {metric.value}: {assessment.score:.3f} ({assessment.performance_level.value})")
    
    # Test benchmarking
    print("\n--- Testing Engine Benchmarking ---")
    
    # Create test cases
    test_cases = [
        {
            'predicted_text': "Patient John Doe, MRN: 12345",
            'ground_truth': "Patient John Doe, MRN: 12345",
            'confidence': 0.90,
            'processing_time': 1.0,
            'memory_usage': 100.0
        },
        {
            'predicted_text': "Medication: Lisinopri1 10mg",
            'ground_truth': "Medication: Lisinopril 10mg",
            'confidence': 0.75,
            'processing_time': 1.2,
            'memory_usage': 110.0
        },
        {
            'predicted_text': "BP: 120/80 mmHg",
            'ground_truth': "BP: 120/80 mmHg",
            'confidence': 0.95,
            'processing_time': 0.8,
            'memory_usage': 90.0
        }
    ]
    
    benchmark_result = scorer.benchmark_engine(
        engine_name="tesseract",
        test_cases=test_cases,
        document_type="medical_record"
    )
    
    print(f"Benchmark Results for {benchmark_result.engine_name}:")
    print(f"  Overall Score: {benchmark_result.overall_score:.3f}")
    print(f"  Performance Level: {benchmark_result.performance_level.value}")
    print(f"  Documents Processed: {benchmark_result.total_documents}")
    
    if benchmark_result.processing_stats:
        print(f"  Average Processing Time: {benchmark_result.processing_stats.get('mean_time', 0):.2f}s")
        print(f"  Throughput: {benchmark_result.processing_stats.get('throughput', 0):.2f} docs/sec")
    
    print(f"  Top Recommendations:")
    for i, rec in enumerate(benchmark_result.recommendations[:3], 1):
        print(f"    {i}. {rec}")
    
    # Test engine comparison
    print("\n--- Testing Engine Comparison ---")
    
    # Create second benchmark result for comparison
    test_cases_2 = [
        {
            'predicted_text': "Patient John Doe, MRN: 12345",
            'ground_truth': "Patient John Doe, MRN: 12345",
            'confidence': 0.88,
            'processing_time': 0.6,
            'memory_usage': 80.0
        },
        {
            'predicted_text': "Medication: Lisinopril 10mg",
            'ground_truth': "Medication: Lisinopril 10mg",
            'confidence': 0.85,
            'processing_time': 0.7,
            'memory_usage': 85.0
        }
    ]
    
    # PaddleOCR inactive — kept for future use
    # benchmark_result_2 = scorer.benchmark_engine(
    #     engine_name="paddleocr",
    #     test_cases=test_cases_2,
    #     document_type="medical_record"
    # )
    benchmark_result_2 = scorer.benchmark_engine(
        engine_name="easyocr",
        test_cases=test_cases_2,
        document_type="medical_record"
    )
    
    comparison = scorer.compare_engines([benchmark_result, benchmark_result_2])
    
    print("Engine Comparison:")
    print(f"  Best Overall: {comparison['summary']['best_overall']}")
    print(f"  Overall Rankings: {comparison['rankings']['overall']}")
    
    if comparison['metric_comparisons']:
        print("  Metric Winners:")
        for metric, data in comparison['metric_comparisons'].items():
            if data['winner']:
                print(f"    {metric}: {data['winner']}")
    
    print("  Recommendations:")
    for i, rec in enumerate(comparison['recommendations'][:3], 1):
        print(f"    {i}. {rec}")
    
    print("\nQuality scorer test completed successfully!")

if __name__ == "__main__":
    test_quality_scorer()