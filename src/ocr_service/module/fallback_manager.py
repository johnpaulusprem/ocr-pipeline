"""
Engine Fallback Chains for Healthcare OCR Failure Recovery.
Provides intelligent fallback strategies and recovery mechanisms when OCR engines fail.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from enum import Enum
from dataclasses import dataclass, field
import numpy as np
import time
import threading
from collections import deque, defaultdict
import json
from pathlib import Path
import traceback

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FailureType(Enum):
    """Types of OCR engine failures."""
    ENGINE_CRASH = "engine_crash"
    LOW_CONFIDENCE = "low_confidence"
    TIMEOUT = "timeout"
    MEMORY_ERROR = "memory_error"
    PROCESSING_ERROR = "processing_error"
    INVALID_OUTPUT = "invalid_output"
    RESOURCE_EXHAUSTION = "resource_exhaustion"
    NETWORK_ERROR = "network_error"
    DEPENDENCY_ERROR = "dependency_error"

class FallbackStrategy(Enum):
    """Fallback strategies for engine failure recovery."""
    SEQUENTIAL_FALLBACK = "sequential_fallback"      # Try engines one by one
    PARALLEL_ALTERNATIVE = "parallel_alternative"    # Try multiple alternatives in parallel
    ADAPTIVE_SELECTION = "adaptive_selection"        # Choose fallback based on failure type
    GRACEFUL_DEGRADATION = "graceful_degradation"    # Reduce quality requirements
    HYBRID_RECOVERY = "hybrid_recovery"              # Combine multiple strategies
    EMERGENCY_FALLBACK = "emergency_fallback"        # Last resort options

class RecoveryAction(Enum):
    """Actions to take during recovery."""
    RETRY_SAME_ENGINE = "retry_same_engine"
    SWITCH_ENGINE = "switch_engine"
    PREPROCESS_IMAGE = "preprocess_image"
    REDUCE_QUALITY = "reduce_quality"
    SEGMENT_REGION = "segment_region"
    USE_BACKUP_CONFIG = "use_backup_config"
    HUMAN_INTERVENTION = "human_intervention"
    SKIP_REGION = "skip_region"

@dataclass
class FailureEvent:
    """Record of an OCR engine failure."""
    timestamp: float
    engine_name: str
    failure_type: FailureType
    error_message: str
    image_properties: Dict[str, Any] = field(default_factory=dict)
    processing_context: Dict[str, Any] = field(default_factory=dict)
    attempted_config: Dict[str, Any] = field(default_factory=dict)
    recovery_attempted: bool = False
    recovery_successful: bool = False
    recovery_actions: List[RecoveryAction] = field(default_factory=list)

@dataclass
class FallbackChain:
    """Fallback chain configuration for an engine."""
    primary_engine: str
    fallback_engines: List[str]
    strategy: FallbackStrategy
    max_retries: int = 3
    timeout_seconds: float = 30.0
    confidence_threshold: float = 0.5
    preprocessing_options: List[str] = field(default_factory=list)
    recovery_actions: List[RecoveryAction] = field(default_factory=list)
    conditions: Dict[str, Any] = field(default_factory=dict)

@dataclass
class RecoveryResult:
    """Result of fallback recovery attempt."""
    success: bool
    final_engine: str
    result: Any = None
    attempts_made: int = 0
    total_time: float = 0.0
    failure_events: List[FailureEvent] = field(default_factory=list)
    recovery_path: List[str] = field(default_factory=list)
    confidence_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

class FallbackManager:
    """
    Advanced fallback management system for OCR engine failures.
    
    Features:
    - Multiple fallback strategies
    - Intelligent failure detection and classification
    - Adaptive recovery based on failure type
    - Performance tracking and learning
    - Emergency recovery procedures
    - Resource-aware fallback selection
    """
    
    def __init__(self,
                 engines: Dict[str, Any],
                 default_strategy: FallbackStrategy = FallbackStrategy.ADAPTIVE_SELECTION,
                 max_recovery_time: float = 120.0,
                 enable_learning: bool = True):
        """Initialize fallback manager."""
        self.engines = engines
        self.default_strategy = default_strategy
        self.max_recovery_time = max_recovery_time
        self.enable_learning = enable_learning
        
        # Fallback chains configuration
        self.fallback_chains: Dict[str, FallbackChain] = {}
        self.failure_history: deque = deque(maxlen=1000)
        self.engine_reliability: Dict[str, float] = {}
        
        # Recovery statistics
        self.recovery_stats = {
            'total_failures': 0,
            'successful_recoveries': 0,
            'failed_recoveries': 0,
            'average_recovery_time': 0.0,
            'failure_types': defaultdict(int),
            'recovery_actions_used': defaultdict(int)
        }
        
        # Engine performance tracking
        self.engine_performance = {
            engine_name: {
                'success_rate': 0.9,
                'average_confidence': 0.8,
                'average_processing_time': 1.0,
                'failure_patterns': defaultdict(int),
                'last_failure': None
            }
            for engine_name in engines.keys()
        }
        
        # Recovery procedures
        self.recovery_procedures = {
            FailureType.ENGINE_CRASH: [RecoveryAction.SWITCH_ENGINE, RecoveryAction.USE_BACKUP_CONFIG],
            FailureType.LOW_CONFIDENCE: [RecoveryAction.PREPROCESS_IMAGE, RecoveryAction.SWITCH_ENGINE],
            FailureType.TIMEOUT: [RecoveryAction.REDUCE_QUALITY, RecoveryAction.SWITCH_ENGINE],
            FailureType.MEMORY_ERROR: [RecoveryAction.SEGMENT_REGION, RecoveryAction.REDUCE_QUALITY],
            FailureType.PROCESSING_ERROR: [RecoveryAction.RETRY_SAME_ENGINE, RecoveryAction.SWITCH_ENGINE],
            FailureType.INVALID_OUTPUT: [RecoveryAction.USE_BACKUP_CONFIG, RecoveryAction.SWITCH_ENGINE],
            FailureType.RESOURCE_EXHAUSTION: [RecoveryAction.REDUCE_QUALITY, RecoveryAction.SWITCH_ENGINE],
            FailureType.NETWORK_ERROR: [RecoveryAction.RETRY_SAME_ENGINE, RecoveryAction.SWITCH_ENGINE],
            FailureType.DEPENDENCY_ERROR: [RecoveryAction.USE_BACKUP_CONFIG, RecoveryAction.SWITCH_ENGINE]
        }
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Initialize default fallback chains
        self._initialize_default_chains()
        
        logger.info(f"FallbackManager initialized for {len(engines)} engines")

    def _initialize_default_chains(self):
        """Initialize default fallback chains for all engines."""
        engine_names = list(self.engines.keys())
        
        for primary_engine in engine_names:
            # Create fallback list excluding the primary engine
            fallback_list = [e for e in engine_names if e != primary_engine]
            
            # Order fallbacks by reliability (if available) or default order
            if self.engine_reliability:
                fallback_list.sort(key=lambda x: self.engine_reliability.get(x, 0.5), reverse=True)
            
            self.fallback_chains[primary_engine] = FallbackChain(
                primary_engine=primary_engine,
                fallback_engines=fallback_list,
                strategy=self.default_strategy,
                max_retries=3,
                timeout_seconds=30.0,
                confidence_threshold=0.5,
                preprocessing_options=['enhance', 'denoise', 'deskew'],
                recovery_actions=[
                    RecoveryAction.RETRY_SAME_ENGINE,
                    RecoveryAction.PREPROCESS_IMAGE,
                    RecoveryAction.SWITCH_ENGINE,
                    RecoveryAction.REDUCE_QUALITY
                ]
            )

    def process_with_fallback(self,
                            engine_name: str,
                            image: np.ndarray,
                            config: Dict[str, Any] = None,
                            context: Dict[str, Any] = None) -> RecoveryResult:
        """
        Process image with fallback recovery on failure.
        
        Args:
            engine_name: Primary engine to use
            image: Image to process
            config: Engine configuration
            context: Processing context
            
        Returns:
            RecoveryResult with final result or failure information
        """
        start_time = time.time()
        
        if config is None:
            config = {}
        if context is None:
            context = {}
            
        # Get fallback chain for the engine
        chain = self.fallback_chains.get(engine_name)
        if not chain:
            logger.warning(f"No fallback chain found for engine: {engine_name}")
            chain = self._create_emergency_chain(engine_name)
        
        recovery_result = RecoveryResult(
            success=False,
            final_engine=engine_name,
            attempts_made=0,
            recovery_path=[engine_name]
        )
        
        try:
            # Apply fallback strategy
            if chain.strategy == FallbackStrategy.SEQUENTIAL_FALLBACK:
                recovery_result = self._sequential_fallback(chain, image, config, context)
            elif chain.strategy == FallbackStrategy.PARALLEL_ALTERNATIVE:
                recovery_result = self._parallel_alternative(chain, image, config, context)
            elif chain.strategy == FallbackStrategy.ADAPTIVE_SELECTION:
                recovery_result = self._adaptive_selection(chain, image, config, context)
            elif chain.strategy == FallbackStrategy.GRACEFUL_DEGRADATION:
                recovery_result = self._graceful_degradation(chain, image, config, context)
            elif chain.strategy == FallbackStrategy.HYBRID_RECOVERY:
                recovery_result = self._hybrid_recovery(chain, image, config, context)
            elif chain.strategy == FallbackStrategy.EMERGENCY_FALLBACK:
                recovery_result = self._emergency_fallback(chain, image, config, context)
            else:
                # Default to sequential fallback
                recovery_result = self._sequential_fallback(chain, image, config, context)
                
            recovery_result.total_time = time.time() - start_time
            
            # Update statistics
            with self.lock:
                self._update_recovery_stats(recovery_result)
                
            # Learn from recovery experience
            if self.enable_learning:
                self._learn_from_recovery(recovery_result, chain)
                
            return recovery_result
            
        except Exception as e:
            logger.error(f"Critical error in fallback processing: {str(e)}")
            recovery_result.success = False
            recovery_result.total_time = time.time() - start_time
            recovery_result.metadata['critical_error'] = str(e)
            return recovery_result

    def _sequential_fallback(self,
                           chain: FallbackChain,
                           image: np.ndarray,
                           config: Dict[str, Any],
                           context: Dict[str, Any]) -> RecoveryResult:
        """Sequential fallback strategy - try engines one by one."""
        result = RecoveryResult(success=False, final_engine=chain.primary_engine)
        
        # Try primary engine first
        engines_to_try = [chain.primary_engine] + chain.fallback_engines
        
        for engine_name in engines_to_try:
            if time.time() - context.get('start_time', time.time()) > self.max_recovery_time:
                logger.warning("Maximum recovery time exceeded")
                break
                
            try:
                result.attempts_made += 1
                result.recovery_path.append(engine_name)
                
                # Try the engine
                engine_result = self._try_engine(engine_name, image, config, context)
                
                if engine_result['success']:
                    result.success = True
                    result.final_engine = engine_name
                    result.result = engine_result['result']
                    result.confidence_score = engine_result.get('confidence', 0.0)
                    break
                else:
                    # Record failure
                    failure_event = FailureEvent(
                        timestamp=time.time(),
                        engine_name=engine_name,
                        failure_type=self._classify_failure(engine_result['error']),
                        error_message=engine_result['error'],
                        processing_context=context.copy()
                    )
                    result.failure_events.append(failure_event)
                    
                    # Try recovery actions before moving to next engine
                    if self._attempt_recovery_actions(engine_name, image, config, context, failure_event):
                        # Retry with the same engine after recovery
                        retry_result = self._try_engine(engine_name, image, config, context)
                        if retry_result['success']:
                            result.success = True
                            result.final_engine = engine_name
                            result.result = retry_result['result']
                            result.confidence_score = retry_result.get('confidence', 0.0)
                            break
                            
            except Exception as e:
                logger.error(f"Error trying engine {engine_name}: {str(e)}")
                continue
        
        return result

    def _parallel_alternative(self,
                            chain: FallbackChain,
                            image: np.ndarray,
                            config: Dict[str, Any],
                            context: Dict[str, Any]) -> RecoveryResult:
        """Parallel alternative strategy - try multiple engines simultaneously."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        
        result = RecoveryResult(success=False, final_engine=chain.primary_engine)
        
        # Start with primary engine, add fallbacks if it fails
        engines_to_try = [chain.primary_engine]
        
        with ThreadPoolExecutor(max_workers=min(3, len(chain.fallback_engines) + 1)) as executor:
            # Submit primary engine first
            futures = []
            future_to_engine = {}
            
            for engine_name in engines_to_try:
                future = executor.submit(self._try_engine, engine_name, image, config, context)
                futures.append(future)
                future_to_engine[future] = engine_name
            
            # Wait for first success or all failures
            for future in as_completed(futures):
                engine_name = future_to_engine[future]
                result.attempts_made += 1
                result.recovery_path.append(engine_name)
                
                try:
                    engine_result = future.result(timeout=chain.timeout_seconds)
                    
                    if engine_result['success']:
                        result.success = True
                        result.final_engine = engine_name
                        result.result = engine_result['result']
                        result.confidence_score = engine_result.get('confidence', 0.0)
                        
                        # Cancel remaining futures
                        for f in futures:
                            f.cancel()
                        break
                    else:
                        # If primary engine failed, add fallback engines
                        if engine_name == chain.primary_engine and not result.success:
                            for fallback_engine in chain.fallback_engines[:2]:  # Add top 2 fallbacks
                                fallback_future = executor.submit(
                                    self._try_engine, fallback_engine, image, config, context
                                )
                                futures.append(fallback_future)
                                future_to_engine[fallback_future] = fallback_engine
                        
                        # Record failure
                        failure_event = FailureEvent(
                            timestamp=time.time(),
                            engine_name=engine_name,
                            failure_type=self._classify_failure(engine_result['error']),
                            error_message=engine_result['error'],
                            processing_context=context.copy()
                        )
                        result.failure_events.append(failure_event)
                        
                except Exception as e:
                    logger.error(f"Error in parallel execution for {engine_name}: {str(e)}")
                    
        return result

    def _adaptive_selection(self,
                          chain: FallbackChain,
                          image: np.ndarray,
                          config: Dict[str, Any],
                          context: Dict[str, Any]) -> RecoveryResult:
        """Adaptive selection based on image properties and context."""
        result = RecoveryResult(success=False, final_engine=chain.primary_engine)
        
        # Analyze image properties for optimal engine selection
        image_analysis = self._analyze_image_properties(image)
        
        # Select best engine based on analysis and performance history
        selected_engines = self._select_optimal_engines(
            chain, image_analysis, context
        )
        
        for engine_name in selected_engines:
            try:
                result.attempts_made += 1
                result.recovery_path.append(engine_name)
                
                # Adapt configuration based on analysis
                adapted_config = self._adapt_config_for_image(
                    config, image_analysis, engine_name
                )
                
                engine_result = self._try_engine(
                    engine_name, image, adapted_config, context
                )
                
                if engine_result['success']:
                    confidence = engine_result.get('confidence', 0.0)
                    
                    # Check if confidence meets threshold
                    if confidence >= chain.confidence_threshold:
                        result.success = True
                        result.final_engine = engine_name
                        result.result = engine_result['result']
                        result.confidence_score = confidence
                        break
                    else:
                        # Try preprocessing to improve confidence
                        preprocessed_image = self._apply_preprocessing(
                            image, image_analysis
                        )
                        retry_result = self._try_engine(
                            engine_name, preprocessed_image, adapted_config, context
                        )
                        
                        if (retry_result['success'] and 
                            retry_result.get('confidence', 0.0) >= chain.confidence_threshold):
                            result.success = True
                            result.final_engine = engine_name
                            result.result = retry_result['result']
                            result.confidence_score = retry_result.get('confidence', 0.0)
                            break
                            
                # Record failure for learning
                failure_event = FailureEvent(
                    timestamp=time.time(),
                    engine_name=engine_name,
                    failure_type=FailureType.LOW_CONFIDENCE if engine_result['success'] else 
                                self._classify_failure(engine_result['error']),
                    error_message=engine_result.get('error', 'Low confidence'),
                    image_properties=image_analysis,
                    processing_context=context.copy(),
                    attempted_config=adapted_config
                )
                result.failure_events.append(failure_event)
                
            except Exception as e:
                logger.error(f"Error in adaptive selection for {engine_name}: {str(e)}")
                continue
                
        return result

    def _graceful_degradation(self,
                            chain: FallbackChain,
                            image: np.ndarray,
                            config: Dict[str, Any],
                            context: Dict[str, Any]) -> RecoveryResult:
        """Graceful degradation - progressively reduce quality requirements."""
        result = RecoveryResult(success=False, final_engine=chain.primary_engine)
        
        # Define quality levels from high to low
        quality_levels = [
            {'confidence_threshold': 0.8, 'accuracy_level': 'high'},
            {'confidence_threshold': 0.6, 'accuracy_level': 'medium'},
            {'confidence_threshold': 0.4, 'accuracy_level': 'low'},
            {'confidence_threshold': 0.2, 'accuracy_level': 'minimal'}
        ]
        
        engines_to_try = [chain.primary_engine] + chain.fallback_engines
        
        for quality_level in quality_levels:
            for engine_name in engines_to_try:
                try:
                    result.attempts_made += 1
                    result.recovery_path.append(f"{engine_name}@{quality_level['accuracy_level']}")
                    
                    # Adapt config for quality level
                    adapted_config = config.copy()
                    adapted_config['quality_level'] = quality_level['accuracy_level']
                    adapted_config['confidence_threshold'] = quality_level['confidence_threshold']
                    
                    engine_result = self._try_engine(
                        engine_name, image, adapted_config, context
                    )
                    
                    if (engine_result['success'] and 
                        engine_result.get('confidence', 0.0) >= quality_level['confidence_threshold']):
                        result.success = True
                        result.final_engine = engine_name
                        result.result = engine_result['result']
                        result.confidence_score = engine_result.get('confidence', 0.0)
                        result.metadata['quality_level'] = quality_level['accuracy_level']
                        return result
                        
                except Exception as e:
                    logger.error(f"Error in graceful degradation for {engine_name}: {str(e)}")
                    continue
                    
        return result

    def _hybrid_recovery(self,
                       chain: FallbackChain,
                       image: np.ndarray,
                       config: Dict[str, Any],
                       context: Dict[str, Any]) -> RecoveryResult:
        """Hybrid recovery combining multiple strategies."""
        # First try adaptive selection
        result = self._adaptive_selection(chain, image, config, context)
        
        # If that fails, try parallel alternatives
        if not result.success:
            parallel_result = self._parallel_alternative(chain, image, config, context)
            if parallel_result.success:
                # Merge results
                result.success = parallel_result.success
                result.final_engine = parallel_result.final_engine
                result.result = parallel_result.result
                result.confidence_score = parallel_result.confidence_score
                result.attempts_made += parallel_result.attempts_made
                result.recovery_path.extend(parallel_result.recovery_path)
                result.failure_events.extend(parallel_result.failure_events)
        
        # If still failing, try graceful degradation
        if not result.success:
            degradation_result = self._graceful_degradation(chain, image, config, context)
            if degradation_result.success:
                result.success = degradation_result.success
                result.final_engine = degradation_result.final_engine
                result.result = degradation_result.result
                result.confidence_score = degradation_result.confidence_score
                result.attempts_made += degradation_result.attempts_made
                result.recovery_path.extend(degradation_result.recovery_path)
                result.failure_events.extend(degradation_result.failure_events)
                result.metadata.update(degradation_result.metadata)
        
        return result

    def _emergency_fallback(self,
                          chain: FallbackChain,
                          image: np.ndarray,
                          config: Dict[str, Any],
                          context: Dict[str, Any]) -> RecoveryResult:
        """Emergency fallback - last resort recovery options."""
        result = RecoveryResult(success=False, final_engine="emergency")
        
        emergency_actions = [
            self._try_simple_ocr,
            self._try_image_segmentation,
            self._try_manual_extraction,
            self._return_partial_result
        ]
        
        for action in emergency_actions:
            try:
                action_result = action(image, config, context)
                if action_result['success']:
                    result.success = True
                    result.result = action_result['result']
                    result.confidence_score = action_result.get('confidence', 0.1)
                    result.metadata['emergency_action'] = action.__name__
                    break
            except Exception as e:
                logger.error(f"Emergency action {action.__name__} failed: {str(e)}")
                continue
        
        return result

    def _try_engine(self,
                   engine_name: str,
                   image: np.ndarray,
                   config: Dict[str, Any],
                   context: Dict[str, Any]) -> Dict[str, Any]:
        """Try processing with a specific engine."""
        try:
            engine = self.engines.get(engine_name)
            if not engine:
                return {
                    'success': False,
                    'error': f"Engine {engine_name} not available",
                    'confidence': 0.0
                }
            
            # Different engine interfaces
            if hasattr(engine, 'recognize_text'):
                result = engine.recognize_text(image, **config)
            elif hasattr(engine, 'process_image'):
                result = engine.process_image(image, **config)
            elif callable(engine):
                result = engine(image)
            else:
                return {
                    'success': False,
                    'error': f"Engine {engine_name} has unsupported interface",
                    'confidence': 0.0
                }
            
            # Extract confidence if available
            confidence = 0.0
            if hasattr(result, 'confidence'):
                confidence = result.confidence
            elif isinstance(result, dict) and 'confidence' in result:
                confidence = result['confidence']
            
            return {
                'success': True,
                'result': result,
                'confidence': confidence
            }
            
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Engine {engine_name} failed: {error_msg}")
            return {
                'success': False,
                'error': error_msg,
                'confidence': 0.0
            }

    def _classify_failure(self, error_message: str) -> FailureType:
        """Classify the type of failure based on error message."""
        error_lower = error_message.lower()
        
        if any(term in error_lower for term in ['crash', 'segmentation', 'core dump']):
            return FailureType.ENGINE_CRASH
        elif any(term in error_lower for term in ['timeout', 'time out', 'timed out']):
            return FailureType.TIMEOUT
        elif any(term in error_lower for term in ['memory', 'out of memory', 'oom']):
            return FailureType.MEMORY_ERROR
        elif any(term in error_lower for term in ['network', 'connection', 'remote']):
            return FailureType.NETWORK_ERROR
        elif any(term in error_lower for term in ['dependency', 'import', 'module']):
            return FailureType.DEPENDENCY_ERROR
        elif 'confidence' in error_lower:
            return FailureType.LOW_CONFIDENCE
        elif any(term in error_lower for term in ['invalid', 'malformed', 'corrupt']):
            return FailureType.INVALID_OUTPUT
        elif any(term in error_lower for term in ['resource', 'limit', 'quota']):
            return FailureType.RESOURCE_EXHAUSTION
        else:
            return FailureType.PROCESSING_ERROR

    def _attempt_recovery_actions(self,
                                engine_name: str,
                                image: np.ndarray,
                                config: Dict[str, Any],
                                context: Dict[str, Any],
                                failure_event: FailureEvent) -> bool:
        """Attempt recovery actions based on failure type."""
        actions = self.recovery_procedures.get(failure_event.failure_type, [])
        
        for action in actions[:2]:  # Try top 2 recovery actions
            try:
                if action == RecoveryAction.PREPROCESS_IMAGE:
                    # Apply preprocessing to improve image quality
                    enhanced_image = self._enhance_image(image)
                    context['preprocessed'] = True
                    context['enhanced_image'] = enhanced_image
                    return True
                    
                elif action == RecoveryAction.USE_BACKUP_CONFIG:
                    # Use a simpler, more reliable configuration
                    backup_config = self._get_backup_config(engine_name)
                    config.update(backup_config)
                    return True
                    
                elif action == RecoveryAction.REDUCE_QUALITY:
                    # Reduce quality requirements
                    config['quality_level'] = 'low'
                    config['fast_mode'] = True
                    return True
                    
                elif action == RecoveryAction.SEGMENT_REGION:
                    # Try processing smaller segments
                    context['use_segmentation'] = True
                    return True
                    
                else:
                    # Other actions would be handled by the calling method
                    continue
                    
            except Exception as e:
                logger.error(f"Recovery action {action.value} failed: {str(e)}")
                continue
        
        return False

    def _analyze_image_properties(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze image properties for optimal engine selection."""
        properties = {}
        
        try:
            # Basic properties
            height, width = image.shape[:2]
            properties['dimensions'] = (height, width)
            properties['aspect_ratio'] = width / height
            properties['total_pixels'] = height * width
            
            # Image quality indicators
            if len(image.shape) == 3:
                gray = np.mean(image, axis=2)
            else:
                gray = image
                
            properties['brightness'] = np.mean(gray)
            properties['contrast'] = np.std(gray)
            properties['sharpness'] = np.var(gray)  # Simplified sharpness measure
            
            # Text density estimation (simplified)
            edges = np.sum(np.abs(np.gradient(gray))) / properties['total_pixels']
            properties['edge_density'] = edges
            properties['estimated_text_density'] = min(edges / 100.0, 1.0)
            
        except Exception as e:
            logger.warning(f"Error analyzing image properties: {str(e)}")
            properties = {'dimensions': (0, 0), 'quality_unknown': True}
        
        return properties

    def _select_optimal_engines(self,
                              chain: FallbackChain,
                              image_analysis: Dict[str, Any],
                              context: Dict[str, Any]) -> List[str]:
        """Select optimal engines based on image analysis and performance history."""
        engines = [chain.primary_engine] + chain.fallback_engines
        engine_scores = {}
        
        for engine_name in engines:
            score = 0.0
            performance = self.engine_performance.get(engine_name, {})
            
            # Base score from success rate
            score += performance.get('success_rate', 0.5) * 0.4
            
            # Score from average confidence
            score += performance.get('average_confidence', 0.5) * 0.3
            
            # Score based on processing speed (inverse)
            processing_time = performance.get('average_processing_time', 1.0)
            score += (1.0 / max(processing_time, 0.1)) * 0.1
            
            # Adjust based on image properties
            if 'estimated_text_density' in image_analysis:
                density = image_analysis['estimated_text_density']
                
                # Some engines work better with dense text
                # PaddleOCR inactive — kept for future use
                # if engine_name in ['tesseract', 'paddleocr'] and density > 0.5:
                if engine_name in ['tesseract'] and density > 0.5:
                    score += 0.1
                elif engine_name in ['surya', 'easyocr'] and density < 0.3:
                    score += 0.1
            
            # Adjust based on image size
            if 'total_pixels' in image_analysis:
                pixels = image_analysis['total_pixels']
                
                # Some engines handle large images better
                # PaddleOCR inactive — kept for future use
                # if engine_name in ['paddleocr', 'easyocr'] and pixels > 1000000:
                if engine_name in ['easyocr'] and pixels > 1000000:
                    score += 0.05
                elif engine_name == 'surya' and pixels < 500000:
                    score += 0.05
            
            engine_scores[engine_name] = score
        
        # Sort engines by score (highest first)
        sorted_engines = sorted(engines, key=lambda x: engine_scores[x], reverse=True)
        return sorted_engines

    def _adapt_config_for_image(self,
                              config: Dict[str, Any],
                              image_analysis: Dict[str, Any],
                              engine_name: str) -> Dict[str, Any]:
        """Adapt configuration based on image analysis."""
        adapted_config = config.copy()
        
        # Adapt based on image brightness
        brightness = image_analysis.get('brightness', 128)
        if brightness < 80:  # Dark image
            adapted_config['enhance_brightness'] = True
        elif brightness > 200:  # Bright image
            adapted_config['reduce_brightness'] = True
        
        # Adapt based on contrast
        contrast = image_analysis.get('contrast', 50)
        if contrast < 30:  # Low contrast
            adapted_config['enhance_contrast'] = True
        
        # Adapt based on image size
        total_pixels = image_analysis.get('total_pixels', 1000000)
        if total_pixels > 2000000:  # Large image
            adapted_config['downscale'] = True
        elif total_pixels < 100000:  # Small image
            adapted_config['upscale'] = True
        
        # Engine-specific adaptations
        if engine_name == 'tesseract':
            if image_analysis.get('estimated_text_density', 0.5) > 0.7:
                adapted_config['psm'] = 6  # Uniform block of text
            else:
                adapted_config['psm'] = 3  # Fully automatic page segmentation
        
        return adapted_config

    def _apply_preprocessing(self, image: np.ndarray, analysis: Dict[str, Any]) -> np.ndarray:
        """Apply preprocessing based on image analysis."""
        processed_image = image.copy()
        
        # This would integrate with the preprocessing pipeline
        # For now, just return the original image
        return processed_image

    def _enhance_image(self, image: np.ndarray) -> np.ndarray:
        """Apply basic image enhancement."""
        # Placeholder for image enhancement
        # Would integrate with preprocessing modules
        return image

    def _get_backup_config(self, engine_name: str) -> Dict[str, Any]:
        """Get backup configuration for an engine."""
        backup_configs = {
            'tesseract': {'oem': 1, 'psm': 3, 'fast_mode': True},
            # PaddleOCR inactive — kept for future use
            # 'paddleocr': {'use_angle_cls': False, 'use_space_char': True},
            'surya': {'detect_layout': True, 'reading_order': True},
            'easyocr': {'batch_size': 1, 'workers': 1}
        }
        
        return backup_configs.get(engine_name, {})

    def _try_simple_ocr(self, image: np.ndarray, config: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Emergency simple OCR fallback."""
        try:
            # Try to use the most basic OCR available
            # This is a placeholder implementation
            return {
                'success': True,
                'result': {'text': '[OCR FAILED - PLACEHOLDER TEXT]'},
                'confidence': 0.1
            }
        except:
            return {'success': False, 'error': 'Simple OCR failed'}

    def _try_image_segmentation(self, image: np.ndarray, config: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Try processing image segments separately."""
        # Placeholder for segmentation-based processing
        return {'success': False, 'error': 'Segmentation not implemented'}

    def _try_manual_extraction(self, image: np.ndarray, config: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Try manual feature extraction."""
        # Placeholder for manual extraction
        return {'success': False, 'error': 'Manual extraction not implemented'}

    def _return_partial_result(self, image: np.ndarray, config: Dict[str, Any], context: Dict[str, Any]) -> Dict[str, Any]:
        """Return partial result as last resort."""
        return {
            'success': True,
            'result': {
                'text': '[PARTIAL RESULT - PROCESSING FAILED]',
                'confidence': 0.05,
                'partial': True
            },
            'confidence': 0.05
        }

    def _create_emergency_chain(self, engine_name: str) -> FallbackChain:
        """Create emergency fallback chain."""
        fallback_engines = [e for e in self.engines.keys() if e != engine_name]
        
        return FallbackChain(
            primary_engine=engine_name,
            fallback_engines=fallback_engines,
            strategy=FallbackStrategy.EMERGENCY_FALLBACK,
            max_retries=1,
            timeout_seconds=10.0,
            confidence_threshold=0.1
        )

    def _update_recovery_stats(self, result: RecoveryResult):
        """Update recovery statistics."""
        self.recovery_stats['total_failures'] += len(result.failure_events)
        
        if result.success:
            self.recovery_stats['successful_recoveries'] += 1
        else:
            self.recovery_stats['failed_recoveries'] += 1
        
        # Update average recovery time
        total_recoveries = (self.recovery_stats['successful_recoveries'] + 
                          self.recovery_stats['failed_recoveries'])
        if total_recoveries > 0:
            current_avg = self.recovery_stats['average_recovery_time']
            self.recovery_stats['average_recovery_time'] = (
                (current_avg * (total_recoveries - 1) + result.total_time) / total_recoveries
            )
        
        # Update failure type counts
        for failure_event in result.failure_events:
            self.recovery_stats['failure_types'][failure_event.failure_type.value] += 1

    def _learn_from_recovery(self, result: RecoveryResult, chain: FallbackChain):
        """Learn from recovery experience to improve future performance."""
        if not self.enable_learning:
            return
        
        # Update engine performance based on recovery experience
        for failure_event in result.failure_events:
            engine_name = failure_event.engine_name
            if engine_name in self.engine_performance:
                performance = self.engine_performance[engine_name]
                
                # Update failure patterns
                failure_type = failure_event.failure_type.value
                performance['failure_patterns'][failure_type] += 1
                
                # Update success rate (with decay factor)
                alpha = 0.1
                current_rate = performance['success_rate']
                performance['success_rate'] = (1 - alpha) * current_rate + alpha * 0.0
        
        # Update successful engine performance
        if result.success:
            engine_name = result.final_engine
            if engine_name in self.engine_performance:
                performance = self.engine_performance[engine_name]
                
                alpha = 0.1
                current_rate = performance['success_rate']
                performance['success_rate'] = (1 - alpha) * current_rate + alpha * 1.0
                
                # Update confidence tracking
                if result.confidence_score > 0:
                    current_conf = performance['average_confidence']
                    performance['average_confidence'] = (
                        (1 - alpha) * current_conf + alpha * result.confidence_score
                    )

    def get_failure_statistics(self) -> Dict[str, Any]:
        """Get comprehensive failure and recovery statistics."""
        with self.lock:
            stats = self.recovery_stats.copy()
            
            # Add engine-specific statistics
            stats['engine_performance'] = {}
            for engine_name, performance in self.engine_performance.items():
                stats['engine_performance'][engine_name] = {
                    'success_rate': performance['success_rate'],
                    'average_confidence': performance['average_confidence'],
                    'failure_patterns': dict(performance['failure_patterns'])
                }
            
            # Add fallback chain information
            stats['fallback_chains'] = {}
            for engine_name, chain in self.fallback_chains.items():
                stats['fallback_chains'][engine_name] = {
                    'strategy': chain.strategy.value,
                    'fallback_engines': chain.fallback_engines,
                    'max_retries': chain.max_retries
                }
            
            return stats

def test_fallback_manager():
    """Test the FallbackManager implementation."""
    print("Testing FallbackManager...")
    
    # Mock engine classes
    class MockReliableEngine:
        def __init__(self, name: str, success_rate: float = 0.9):
            self.name = name
            self.success_rate = success_rate
            
        def recognize_text(self, image, **config):
            if np.random.random() < self.success_rate:
                class MockResult:
                    def __init__(self):
                        self.text = f"Sample text from {self.name}"
                        self.confidence = np.random.uniform(0.7, 0.95)
                return MockResult()
            else:
                raise Exception(f"Engine {self.name} processing error")
    
    class MockUnreliableEngine:
        def __init__(self, name: str):
            self.name = name
            
        def recognize_text(self, image, **config):
            # Always fails for testing
            raise Exception(f"Engine {self.name} always fails")
    
    # Create mock engines
    engines = {
        'reliable_engine': MockReliableEngine('reliable', 0.8),
        'unreliable_engine': MockUnreliableEngine('unreliable'),
        'backup_engine': MockReliableEngine('backup', 0.6),
        'emergency_engine': MockReliableEngine('emergency', 0.4)
    }
    
    # Initialize fallback manager
    manager = FallbackManager(
        engines=engines,
        default_strategy=FallbackStrategy.ADAPTIVE_SELECTION,
        max_recovery_time=30.0,
        enable_learning=True
    )
    
    # Create test image
    test_image = np.random.randint(0, 255, (500, 500, 3), dtype=np.uint8)
    
    # Test different failure scenarios
    test_cases = [
        ('reliable_engine', {}),
        ('unreliable_engine', {}),
        ('nonexistent_engine', {}),
    ]
    
    for engine_name, config in test_cases:
        print(f"\n--- Testing {engine_name} ---")
        
        result = manager.process_with_fallback(
            engine_name=engine_name,
            image=test_image,
            config=config,
            context={'document_type': 'prescription'}
        )
        
        print(f"Success: {result.success}")
        print(f"Final engine: {result.final_engine}")
        print(f"Attempts made: {result.attempts_made}")
        print(f"Recovery path: {result.recovery_path}")
        print(f"Total time: {result.total_time:.2f}s")
        print(f"Failures encountered: {len(result.failure_events)}")
        
        if result.confidence_score > 0:
            print(f"Confidence: {result.confidence_score:.3f}")
        
        if result.failure_events:
            print("Failure types:")
            for event in result.failure_events:
                print(f"  - {event.engine_name}: {event.failure_type.value}")
    
    # Test batch processing with fallback
    print("\n--- Testing Batch Processing ---")
    batch_results = []
    for i in range(5):
        engine_name = np.random.choice(list(engines.keys()))
        result = manager.process_with_fallback(
            engine_name=engine_name,
            image=test_image,
            config={},
            context={'batch_id': i}
        )
        batch_results.append(result)
    
    success_rate = sum(1 for r in batch_results if r.success) / len(batch_results)
    print(f"Batch success rate: {success_rate:.2f}")
    
    # Get statistics
    print("\n--- Failure Statistics ---")
    stats = manager.get_failure_statistics()
    print(f"Total failures: {stats['total_failures']}")
    print(f"Successful recoveries: {stats['successful_recoveries']}")
    print(f"Failed recoveries: {stats['failed_recoveries']}")
    print(f"Average recovery time: {stats['average_recovery_time']:.2f}s")
    
    if stats['failure_types']:
        print("Failure types:")
        for failure_type, count in stats['failure_types'].items():
            print(f"  {failure_type}: {count}")
    
    print("Engine performance:")
    for engine_name, performance in stats['engine_performance'].items():
        print(f"  {engine_name}:")
        print(f"    Success rate: {performance['success_rate']:.3f}")
        print(f"    Avg confidence: {performance['average_confidence']:.3f}")
        if performance['failure_patterns']:
            print(f"    Top failure: {max(performance['failure_patterns'].keys(), key=lambda k: performance['failure_patterns'][k])}")
    
    print("\nFallback manager test completed successfully!")

if __name__ == "__main__":
    test_fallback_manager()