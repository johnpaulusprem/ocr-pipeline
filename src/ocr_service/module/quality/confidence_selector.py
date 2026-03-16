"""
Confidence-based Engine Selection System for Healthcare OCR.
Provides intelligent engine selection based on confidence scoring and performance metrics.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
from dataclasses import dataclass, field
import numpy as np
from collections import defaultdict, deque
import statistics
import pickle
import json
from pathlib import Path
import threading
import time

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ConfidenceMetric(Enum):
    """Types of confidence metrics for engine selection."""
    CHARACTER_CONFIDENCE = "character_confidence"
    WORD_CONFIDENCE = "word_confidence"
    LINE_CONFIDENCE = "line_confidence"
    OVERALL_CONFIDENCE = "overall_confidence"
    LEXICAL_CONFIDENCE = "lexical_confidence"  # Medical term recognition
    SPATIAL_CONFIDENCE = "spatial_confidence"   # Layout consistency
    TEMPORAL_CONFIDENCE = "temporal_confidence" # Performance over time

class SelectionStrategy(Enum):
    """Strategies for engine selection."""
    HIGHEST_CONFIDENCE = "highest_confidence"
    WEIGHTED_CONFIDENCE = "weighted_confidence"
    ADAPTIVE_THRESHOLD = "adaptive_threshold"
    ENSEMBLE_VOTING = "ensemble_voting"
    CONTEXTUAL_SELECTION = "contextual_selection"
    PERFORMANCE_BASED = "performance_based"

@dataclass
class EnginePerformance:
    """Performance metrics for an OCR engine."""
    engine_name: str
    total_processed: int = 0
    success_count: int = 0
    average_confidence: float = 0.0
    processing_time: float = 0.0
    error_rate: float = 0.0
    confidence_history: deque = field(default_factory=lambda: deque(maxlen=100))
    processing_times: deque = field(default_factory=lambda: deque(maxlen=50))
    document_type_scores: Dict[str, float] = field(default_factory=dict)
    region_type_scores: Dict[str, float] = field(default_factory=dict)
    
    def update_performance(self, confidence: float, processing_time: float, 
                         success: bool = True, document_type: str = None,
                         region_type: str = None):
        """Update performance metrics with new results."""
        self.total_processed += 1
        if success:
            self.success_count += 1
            
        self.confidence_history.append(confidence)
        self.processing_times.append(processing_time)
        
        # Update averages
        if len(self.confidence_history) > 0:
            self.average_confidence = statistics.mean(self.confidence_history)
        if len(self.processing_times) > 0:
            self.processing_time = statistics.mean(self.processing_times)
            
        self.error_rate = 1.0 - (self.success_count / self.total_processed)
        
        # Update type-specific scores
        if document_type:
            if document_type not in self.document_type_scores:
                self.document_type_scores[document_type] = 0.0
            self.document_type_scores[document_type] = (
                (self.document_type_scores[document_type] * 0.9) + (confidence * 0.1)
            )
            
        if region_type:
            if region_type not in self.region_type_scores:
                self.region_type_scores[region_type] = 0.0
            self.region_type_scores[region_type] = (
                (self.region_type_scores[region_type] * 0.9) + (confidence * 0.1)
            )

@dataclass
class ConfidenceScore:
    """Comprehensive confidence scoring for OCR results."""
    engine_name: str
    overall_score: float
    metric_scores: Dict[ConfidenceMetric, float] = field(default_factory=dict)
    processing_time: float = 0.0
    memory_usage: float = 0.0
    context_factors: Dict[str, float] = field(default_factory=dict)
    
    def get_weighted_score(self, weights: Dict[ConfidenceMetric, float] = None) -> float:
        """Calculate weighted confidence score."""
        if not weights:
            weights = {
                ConfidenceMetric.CHARACTER_CONFIDENCE: 0.2,
                ConfidenceMetric.WORD_CONFIDENCE: 0.2,
                ConfidenceMetric.LINE_CONFIDENCE: 0.15,
                ConfidenceMetric.OVERALL_CONFIDENCE: 0.15,
                ConfidenceMetric.LEXICAL_CONFIDENCE: 0.15,
                ConfidenceMetric.SPATIAL_CONFIDENCE: 0.1,
                ConfidenceMetric.TEMPORAL_CONFIDENCE: 0.05
            }
            
        weighted_sum = 0.0
        total_weight = 0.0
        
        for metric, weight in weights.items():
            if metric in self.metric_scores:
                weighted_sum += self.metric_scores[metric] * weight
                total_weight += weight
                
        return weighted_sum / total_weight if total_weight > 0 else self.overall_score

@dataclass
class SelectionResult:
    """Result of engine selection process."""
    selected_engine: str
    confidence_score: float
    selection_reason: str
    alternative_engines: List[Tuple[str, float]] = field(default_factory=list)
    selection_time: float = 0.0
    context_used: Dict[str, Any] = field(default_factory=dict)

class ConfidenceSelector:
    """
    Intelligent confidence-based engine selection system.
    
    Features:
    - Multi-metric confidence scoring
    - Adaptive selection strategies
    - Performance tracking and learning
    - Context-aware selection
    - Real-time engine performance monitoring
    """
    
    def __init__(self, 
                 available_engines: List[str],
                 selection_strategy: SelectionStrategy = SelectionStrategy.WEIGHTED_CONFIDENCE,
                 confidence_threshold: float = 0.7,
                 performance_history_file: str = "engine_performance.pkl"):
        """Initialize confidence selector."""
        self.available_engines = available_engines
        self.selection_strategy = selection_strategy
        self.confidence_threshold = confidence_threshold
        self.performance_history_file = performance_history_file
        
        # Performance tracking
        self.engine_performance: Dict[str, EnginePerformance] = {}
        for engine in available_engines:
            self.engine_performance[engine] = EnginePerformance(engine_name=engine)
            
        # Selection weights
        self.metric_weights = {
            ConfidenceMetric.CHARACTER_CONFIDENCE: 0.2,
            ConfidenceMetric.WORD_CONFIDENCE: 0.2,
            ConfidenceMetric.LINE_CONFIDENCE: 0.15,
            ConfidenceMetric.OVERALL_CONFIDENCE: 0.15,
            ConfidenceMetric.LEXICAL_CONFIDENCE: 0.15,
            ConfidenceMetric.SPATIAL_CONFIDENCE: 0.1,
            ConfidenceMetric.TEMPORAL_CONFIDENCE: 0.05
        }
        
        # Context factors
        self.document_type_preferences = {}
        self.region_type_preferences = {}
        
        # Adaptive thresholds
        self.adaptive_thresholds = {}
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Load historical performance
        self.load_performance_history()
        
        logger.info(f"ConfidenceSelector initialized with engines: {available_engines}")

    def select_engine(self, 
                     confidence_scores: Dict[str, ConfidenceScore],
                     document_type: str = None,
                     region_type: str = None,
                     context: Dict[str, Any] = None) -> SelectionResult:
        """
        Select the best engine based on confidence scores and context.
        
        Args:
            confidence_scores: Dictionary mapping engine names to confidence scores
            document_type: Type of document being processed
            region_type: Type of region being processed
            context: Additional context for selection
            
        Returns:
            SelectionResult with selected engine and reasoning
        """
        start_time = time.time()
        
        try:
            with self.lock:
                if self.selection_strategy == SelectionStrategy.HIGHEST_CONFIDENCE:
                    result = self._select_highest_confidence(confidence_scores)
                elif self.selection_strategy == SelectionStrategy.WEIGHTED_CONFIDENCE:
                    result = self._select_weighted_confidence(confidence_scores)
                elif self.selection_strategy == SelectionStrategy.ADAPTIVE_THRESHOLD:
                    result = self._select_adaptive_threshold(confidence_scores, document_type, region_type)
                elif self.selection_strategy == SelectionStrategy.ENSEMBLE_VOTING:
                    result = self._select_ensemble_voting(confidence_scores)
                elif self.selection_strategy == SelectionStrategy.CONTEXTUAL_SELECTION:
                    result = self._select_contextual(confidence_scores, document_type, region_type, context)
                elif self.selection_strategy == SelectionStrategy.PERFORMANCE_BASED:
                    result = self._select_performance_based(confidence_scores, document_type, region_type)
                else:
                    result = self._select_highest_confidence(confidence_scores)
                    
                result.selection_time = time.time() - start_time
                result.context_used = {
                    'document_type': document_type,
                    'region_type': region_type,
                    'strategy': self.selection_strategy.value,
                    'available_engines': list(confidence_scores.keys())
                }
                
                logger.info(f"Selected engine: {result.selected_engine} with confidence: {result.confidence_score:.3f}")
                return result
                
        except Exception as e:
            logger.error(f"Error in engine selection: {str(e)}")
            # Fallback to highest confidence
            return self._select_highest_confidence(confidence_scores)

    def _select_highest_confidence(self, confidence_scores: Dict[str, ConfidenceScore]) -> SelectionResult:
        """Select engine with highest overall confidence."""
        if not confidence_scores:
            return SelectionResult("", 0.0, "No engines available")
            
        best_engine = max(confidence_scores.keys(), 
                         key=lambda x: confidence_scores[x].overall_score)
        best_score = confidence_scores[best_engine].overall_score
        
        alternatives = sorted(
            [(k, v.overall_score) for k, v in confidence_scores.items() if k != best_engine],
            key=lambda x: x[1], reverse=True
        )
        
        return SelectionResult(
            selected_engine=best_engine,
            confidence_score=best_score,
            selection_reason="Highest overall confidence score",
            alternative_engines=alternatives
        )

    def _select_weighted_confidence(self, confidence_scores: Dict[str, ConfidenceScore]) -> SelectionResult:
        """Select engine based on weighted confidence metrics."""
        if not confidence_scores:
            return SelectionResult("", 0.0, "No engines available")
            
        weighted_scores = {}
        for engine, score in confidence_scores.items():
            weighted_scores[engine] = score.get_weighted_score(self.metric_weights)
            
        best_engine = max(weighted_scores.keys(), key=lambda x: weighted_scores[x])
        best_score = weighted_scores[best_engine]
        
        alternatives = sorted(
            [(k, v) for k, v in weighted_scores.items() if k != best_engine],
            key=lambda x: x[1], reverse=True
        )
        
        return SelectionResult(
            selected_engine=best_engine,
            confidence_score=best_score,
            selection_reason="Highest weighted confidence score",
            alternative_engines=alternatives
        )

    def _select_adaptive_threshold(self, confidence_scores: Dict[str, ConfidenceScore],
                                 document_type: str = None, 
                                 region_type: str = None) -> SelectionResult:
        """Select engine using adaptive confidence thresholds."""
        if not confidence_scores:
            return SelectionResult("", 0.0, "No engines available")
            
        # Get adaptive threshold for context
        threshold_key = f"{document_type}_{region_type}" if document_type and region_type else "default"
        threshold = self.adaptive_thresholds.get(threshold_key, self.confidence_threshold)
        
        # Filter engines that meet threshold
        qualified_engines = {k: v for k, v in confidence_scores.items() 
                           if v.overall_score >= threshold}
                           
        if not qualified_engines:
            # Lower threshold if no engines qualify
            threshold *= 0.8
            qualified_engines = {k: v for k, v in confidence_scores.items() 
                               if v.overall_score >= threshold}
                               
        if qualified_engines:
            # Select fastest among qualified engines
            best_engine = min(qualified_engines.keys(),
                            key=lambda x: confidence_scores[x].processing_time)
            best_score = confidence_scores[best_engine].overall_score
            
            alternatives = sorted(
                [(k, v.overall_score) for k, v in qualified_engines.items() if k != best_engine],
                key=lambda x: x[1], reverse=True
            )
            
            return SelectionResult(
                selected_engine=best_engine,
                confidence_score=best_score,
                selection_reason=f"Fastest engine above adaptive threshold ({threshold:.3f})",
                alternative_engines=alternatives
            )
        else:
            # Fallback to highest confidence
            return self._select_highest_confidence(confidence_scores)

    def _select_ensemble_voting(self, confidence_scores: Dict[str, ConfidenceScore]) -> SelectionResult:
        """Select engine based on ensemble voting across metrics."""
        if not confidence_scores:
            return SelectionResult("", 0.0, "No engines available")
            
        # Vote for each metric
        votes = defaultdict(int)
        
        for metric in ConfidenceMetric:
            metric_scores = {}
            for engine, score in confidence_scores.items():
                if metric in score.metric_scores:
                    metric_scores[engine] = score.metric_scores[metric]
                    
            if metric_scores:
                winner = max(metric_scores.keys(), key=lambda x: metric_scores[x])
                votes[winner] += 1
                
        if votes:
            best_engine = max(votes.keys(), key=lambda x: votes[x])
            best_score = confidence_scores[best_engine].overall_score
            
            alternatives = sorted(
                [(k, v) for k, v in votes.items() if k != best_engine],
                key=lambda x: x[1], reverse=True
            )
            
            return SelectionResult(
                selected_engine=best_engine,
                confidence_score=best_score,
                selection_reason=f"Ensemble voting winner ({votes[best_engine]} votes)",
                alternative_engines=[(k, confidence_scores[k].overall_score) for k, v in alternatives]
            )
        else:
            return self._select_highest_confidence(confidence_scores)

    def _select_contextual(self, confidence_scores: Dict[str, ConfidenceScore],
                         document_type: str = None, region_type: str = None,
                         context: Dict[str, Any] = None) -> SelectionResult:
        """Select engine based on contextual preferences and performance."""
        if not confidence_scores:
            return SelectionResult("", 0.0, "No engines available")
            
        contextual_scores = {}
        
        for engine, score in confidence_scores.items():
            base_score = score.overall_score
            
            # Apply document type preference
            if document_type and engine in self.document_type_preferences.get(document_type, {}):
                base_score *= self.document_type_preferences[document_type][engine]
                
            # Apply region type preference
            if region_type and engine in self.region_type_preferences.get(region_type, {}):
                base_score *= self.region_type_preferences[region_type][engine]
                
            # Apply historical performance
            performance = self.engine_performance[engine]
            if document_type in performance.document_type_scores:
                base_score *= (1 + performance.document_type_scores[document_type] * 0.1)
                
            if region_type in performance.region_type_scores:
                base_score *= (1 + performance.region_type_scores[region_type] * 0.1)
                
            contextual_scores[engine] = base_score
            
        best_engine = max(contextual_scores.keys(), key=lambda x: contextual_scores[x])
        best_score = contextual_scores[best_engine]
        
        alternatives = sorted(
            [(k, v) for k, v in contextual_scores.items() if k != best_engine],
            key=lambda x: x[1], reverse=True
        )
        
        return SelectionResult(
            selected_engine=best_engine,
            confidence_score=best_score,
            selection_reason="Contextual selection based on historical performance",
            alternative_engines=alternatives
        )

    def _select_performance_based(self, confidence_scores: Dict[str, ConfidenceScore],
                                document_type: str = None, 
                                region_type: str = None) -> SelectionResult:
        """Select engine based on historical performance metrics."""
        if not confidence_scores:
            return SelectionResult("", 0.0, "No engines available")
            
        performance_scores = {}
        
        for engine, score in confidence_scores.items():
            performance = self.engine_performance[engine]
            
            # Combine current confidence with historical performance
            performance_factor = (
                performance.average_confidence * 0.4 +
                (1 - performance.error_rate) * 0.3 +
                (1 / (1 + performance.processing_time)) * 0.3
            )
            
            combined_score = score.overall_score * 0.7 + performance_factor * 0.3
            performance_scores[engine] = combined_score
            
        best_engine = max(performance_scores.keys(), key=lambda x: performance_scores[x])
        best_score = performance_scores[best_engine]
        
        alternatives = sorted(
            [(k, v) for k, v in performance_scores.items() if k != best_engine],
            key=lambda x: x[1], reverse=True
        )
        
        return SelectionResult(
            selected_engine=best_engine,
            confidence_score=best_score,
            selection_reason="Performance-based selection with historical data",
            alternative_engines=alternatives
        )

    def update_performance(self, engine_name: str, confidence: float, 
                          processing_time: float, success: bool = True,
                          document_type: str = None, region_type: str = None):
        """Update performance metrics for an engine."""
        if engine_name in self.engine_performance:
            with self.lock:
                self.engine_performance[engine_name].update_performance(
                    confidence, processing_time, success, document_type, region_type
                )
                
                # Update adaptive thresholds
                self._update_adaptive_thresholds(document_type, region_type, confidence, success)
                
                # Save performance periodically
                if self.engine_performance[engine_name].total_processed % 10 == 0:
                    self.save_performance_history()

    def _update_adaptive_thresholds(self, document_type: str, region_type: str, 
                                  confidence: float, success: bool):
        """Update adaptive confidence thresholds based on recent performance."""
        threshold_key = f"{document_type}_{region_type}" if document_type and region_type else "default"
        
        if threshold_key not in self.adaptive_thresholds:
            self.adaptive_thresholds[threshold_key] = self.confidence_threshold
            
        current_threshold = self.adaptive_thresholds[threshold_key]
        
        # Adjust threshold based on success rate and confidence
        if success and confidence > current_threshold:
            # Gradually increase threshold for successful high-confidence results
            self.adaptive_thresholds[threshold_key] = current_threshold * 1.01
        elif not success or confidence < current_threshold:
            # Lower threshold for failures or low confidence
            self.adaptive_thresholds[threshold_key] = current_threshold * 0.99
            
        # Keep threshold within reasonable bounds
        self.adaptive_thresholds[threshold_key] = max(0.3, min(0.95, self.adaptive_thresholds[threshold_key]))

    def set_metric_weights(self, weights: Dict[ConfidenceMetric, float]):
        """Set custom weights for confidence metrics."""
        total_weight = sum(weights.values())
        if total_weight > 0:
            # Normalize weights
            self.metric_weights = {k: v/total_weight for k, v in weights.items()}
            logger.info(f"Updated metric weights: {self.metric_weights}")

    def set_document_preferences(self, preferences: Dict[str, Dict[str, float]]):
        """Set engine preferences for specific document types."""
        self.document_type_preferences = preferences
        logger.info(f"Updated document type preferences for {len(preferences)} types")

    def set_region_preferences(self, preferences: Dict[str, Dict[str, float]]):
        """Set engine preferences for specific region types."""
        self.region_type_preferences = preferences
        logger.info(f"Updated region type preferences for {len(preferences)} types")

    def get_performance_summary(self) -> Dict[str, Dict[str, Any]]:
        """Get performance summary for all engines."""
        summary = {}
        
        with self.lock:
            for engine_name, performance in self.engine_performance.items():
                summary[engine_name] = {
                    'total_processed': performance.total_processed,
                    'success_rate': performance.success_count / max(1, performance.total_processed),
                    'average_confidence': performance.average_confidence,
                    'average_processing_time': performance.processing_time,
                    'error_rate': performance.error_rate,
                    'document_type_scores': dict(performance.document_type_scores),
                    'region_type_scores': dict(performance.region_type_scores)
                }
                
        return summary

    def save_performance_history(self):
        """Save performance history to disk."""
        try:
            with open(self.performance_history_file, 'wb') as f:
                # Convert deques to lists for serialization
                serializable_data = {}
                for engine_name, performance in self.engine_performance.items():
                    serializable_data[engine_name] = {
                        'engine_name': performance.engine_name,
                        'total_processed': performance.total_processed,
                        'success_count': performance.success_count,
                        'average_confidence': performance.average_confidence,
                        'processing_time': performance.processing_time,
                        'error_rate': performance.error_rate,
                        'confidence_history': list(performance.confidence_history),
                        'processing_times': list(performance.processing_times),
                        'document_type_scores': performance.document_type_scores,
                        'region_type_scores': performance.region_type_scores
                    }
                    
                full_data = {
                    'engine_performance': serializable_data,
                    'adaptive_thresholds': self.adaptive_thresholds,
                    'metric_weights': {k.value: v for k, v in self.metric_weights.items()},
                    'document_type_preferences': self.document_type_preferences,
                    'region_type_preferences': self.region_type_preferences
                }
                
                pickle.dump(full_data, f)
                
        except Exception as e:
            logger.error(f"Error saving performance history: {str(e)}")

    def load_performance_history(self):
        """Load performance history from disk."""
        try:
            if Path(self.performance_history_file).exists():
                with open(self.performance_history_file, 'rb') as f:
                    data = pickle.load(f)
                    
                    # Restore engine performance
                    for engine_name, perf_data in data.get('engine_performance', {}).items():
                        if engine_name in self.engine_performance:
                            performance = self.engine_performance[engine_name]
                            performance.total_processed = perf_data.get('total_processed', 0)
                            performance.success_count = perf_data.get('success_count', 0)
                            performance.average_confidence = perf_data.get('average_confidence', 0.0)
                            performance.processing_time = perf_data.get('processing_time', 0.0)
                            performance.error_rate = perf_data.get('error_rate', 0.0)
                            performance.confidence_history = deque(
                                perf_data.get('confidence_history', []), maxlen=100
                            )
                            performance.processing_times = deque(
                                perf_data.get('processing_times', []), maxlen=50
                            )
                            performance.document_type_scores = perf_data.get('document_type_scores', {})
                            performance.region_type_scores = perf_data.get('region_type_scores', {})
                    
                    # Restore other settings
                    self.adaptive_thresholds = data.get('adaptive_thresholds', {})
                    
                    # Restore metric weights
                    weights_data = data.get('metric_weights', {})
                    for metric_str, weight in weights_data.items():
                        try:
                            metric = ConfidenceMetric(metric_str)
                            self.metric_weights[metric] = weight
                        except ValueError:
                            continue
                            
                    self.document_type_preferences = data.get('document_type_preferences', {})
                    self.region_type_preferences = data.get('region_type_preferences', {})
                    
                logger.info(f"Loaded performance history for {len(self.engine_performance)} engines")
                
        except Exception as e:
            logger.error(f"Error loading performance history: {str(e)}")

def test_confidence_selector():
    """Test the ConfidenceSelector implementation."""
    print("Testing ConfidenceSelector...")
    
    # Test data
    # PaddleOCR inactive — kept for future use
    # engines = ["tesseract", "paddleocr", "surya", "easyocr"]
    engines = ["tesseract", "surya", "easyocr"]
    
    # Initialize selector
    selector = ConfidenceSelector(
        available_engines=engines,
        selection_strategy=SelectionStrategy.WEIGHTED_CONFIDENCE,
        confidence_threshold=0.75
    )
    
    # Create mock confidence scores
    confidence_scores = {
        "tesseract": ConfidenceScore(
            engine_name="tesseract",
            overall_score=0.85,
            metric_scores={
                ConfidenceMetric.CHARACTER_CONFIDENCE: 0.88,
                ConfidenceMetric.WORD_CONFIDENCE: 0.82,
                ConfidenceMetric.LEXICAL_CONFIDENCE: 0.90,
                ConfidenceMetric.SPATIAL_CONFIDENCE: 0.85
            },
            processing_time=1.2
        ),
        # PaddleOCR inactive — kept for future use
        # "paddleocr": ConfidenceScore(
        #     engine_name="paddleocr",
        #     overall_score=0.78,
        #     metric_scores={
        #         ConfidenceMetric.CHARACTER_CONFIDENCE: 0.80,
        #         ConfidenceMetric.WORD_CONFIDENCE: 0.76,
        #         ConfidenceMetric.LEXICAL_CONFIDENCE: 0.75,
        #         ConfidenceMetric.SPATIAL_CONFIDENCE: 0.82
        #     },
        #     processing_time=0.8
        # ),
        "surya": ConfidenceScore(
            engine_name="surya",
            overall_score=0.92,
            metric_scores={
                ConfidenceMetric.CHARACTER_CONFIDENCE: 0.94,
                ConfidenceMetric.WORD_CONFIDENCE: 0.90,
                ConfidenceMetric.LEXICAL_CONFIDENCE: 0.88,
                ConfidenceMetric.SPATIAL_CONFIDENCE: 0.95
            },
            processing_time=2.1
        )
    }
    
    # Test different selection strategies
    strategies = [
        SelectionStrategy.HIGHEST_CONFIDENCE,
        SelectionStrategy.WEIGHTED_CONFIDENCE,
        SelectionStrategy.ADAPTIVE_THRESHOLD,
        SelectionStrategy.PERFORMANCE_BASED
    ]
    
    for strategy in strategies:
        selector.selection_strategy = strategy
        result = selector.select_engine(
            confidence_scores=confidence_scores,
            document_type="prescription",
            region_type="medication_name"
        )
        
        print(f"\n{strategy.value}:")
        print(f"  Selected: {result.selected_engine}")
        print(f"  Confidence: {result.confidence_score:.3f}")
        print(f"  Reason: {result.selection_reason}")
        print(f"  Alternatives: {result.alternative_engines[:2]}")
        
        # Update performance for the selected engine
        selector.update_performance(
            engine_name=result.selected_engine,
            confidence=result.confidence_score,
            processing_time=confidence_scores[result.selected_engine].processing_time,
            success=True,
            document_type="prescription",
            region_type="medication_name"
        )
    
    # Test performance summary
    print("\nPerformance Summary:")
    summary = selector.get_performance_summary()
    for engine, stats in summary.items():
        if stats['total_processed'] > 0:
            print(f"  {engine}:")
            print(f"    Processed: {stats['total_processed']}")
            print(f"    Success Rate: {stats['success_rate']:.3f}")
            print(f"    Avg Confidence: {stats['average_confidence']:.3f}")
    
    print("\nConfidence selector test completed successfully!")

if __name__ == "__main__":
    test_confidence_selector()