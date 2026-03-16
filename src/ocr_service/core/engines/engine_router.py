"""
OCR Engine Router for Intelligent Multi-Engine Processing.
Routes different document regions to optimal OCR engines based on content analysis.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import cv2
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# Import all OCR engines
from .tesseract_engine import TesseractEngine, TesseractOEM, TesseractPSM, FieldType, OCRResult as TesseractResult
# PaddleOCR inactive — kept for future use
# from .paddleocr_engine import PaddleOCREngine, PaddleLanguage, PaddleOCRResult
from .surya_engine import SuryaEngine, SuryaOCRResult
from .easyocr_engine import EasyOCREngine, EasyOCRLanguage, EasyOCRResult

# Import supporting components
from .psm_router import PSMRouter, RegionType, DocumentType
from .medical_lexicon import MedicalLexicon

from . import OCREngineType  # Single source of truth

class RoutingStrategy(Enum):
    """Routing strategies for engine selection."""
    CONTENT_BASED = "content_based"
    CONFIDENCE_BASED = "confidence_based"
    HYBRID = "hybrid"
    PARALLEL_CONSENSUS = "parallel_consensus"
    FALLBACK_CHAIN = "fallback_chain"

@dataclass
class EngineCapabilities:
    """Capabilities and strengths of an OCR engine."""
    engine_type: OCREngineType
    strengths: List[str] = field(default_factory=list)
    weaknesses: List[str] = field(default_factory=list)
    best_for: List[RegionType] = field(default_factory=list)
    languages: List[str] = field(default_factory=list)
    processing_speed: float = 1.0  # Relative speed (1.0 = baseline)
    accuracy_rating: float = 0.8  # Expected accuracy (0-1)
    confidence_reliability: float = 0.7  # How reliable confidence scores are
    memory_usage: float = 1.0  # Relative memory usage
    gpu_capable: bool = False

@dataclass
class RoutingDecision:
    """Decision made by the router for a specific region."""
    primary_engine: OCREngineType
    fallback_engines: List[OCREngineType]
    confidence_threshold: float
    reason: str
    expected_accuracy: float
    processing_priority: int = 1  # 1=high, 5=low

@dataclass
class UnifiedOCRResult:
    """Unified result combining outputs from multiple engines."""
    text: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    primary_engine: OCREngineType
    engines_used: List[OCREngineType]
    processing_time: float
    individual_results: Dict[OCREngineType, Any]
    consensus_score: float
    quality_metrics: Dict[str, float]
    metadata: Dict[str, Any] = field(default_factory=dict)

class OCREngineRouter:
    """Intelligent router for multi-engine OCR processing."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Initialize engines
        self.engines: Dict[OCREngineType, Any] = {}
        self.engine_capabilities = self._initialize_engine_capabilities()
        
        # Supporting components
        self.psm_router = PSMRouter()
        self.medical_lexicon = MedicalLexicon()
        
        # Routing rules and strategies
        self.routing_rules = self._initialize_routing_rules()
        self.performance_history: Dict[OCREngineType, Dict[str, float]] = {}
        
        # Initialize all available engines
        self._initialize_engines()
    
    def _initialize_engine_capabilities(self) -> Dict[OCREngineType, EngineCapabilities]:
        """Initialize capabilities for each OCR engine."""
        return {
            OCREngineType.TESSERACT: EngineCapabilities(
                engine_type=OCREngineType.TESSERACT,
                strengths=[
                    "Mature and stable", "Extensive language support", 
                    "Fine-grained control", "Medical optimizations"
                ],
                weaknesses=[
                    "Struggles with rotated text", "Poor handwriting recognition",
                    "Limited layout understanding"
                ],
                best_for=[
                    RegionType.PARAGRAPH, RegionType.FORM_FIELD, 
                    RegionType.HEADER, RegionType.FOOTER, RegionType.TABLE_CELL
                ],
                languages=["en", "es", "fr", "de", "it", "pt", "ru"],
                processing_speed=1.2,
                accuracy_rating=0.85,
                confidence_reliability=0.8,
                memory_usage=0.8,
                gpu_capable=False
            ),
            
            # PaddleOCR inactive — kept for future use
            # OCREngineType.PADDLEOCR: EngineCapabilities(
            #     engine_type=OCREngineType.PADDLEOCR,
            #     strengths=[
            #         "Excellent CJK support", "Good with rotated text",
            #         "Layout analysis capabilities", "Multiple languages"
            #     ],
            #     weaknesses=[
            #         "Larger memory footprint", "Less medical optimization",
            #         "Confidence calibration issues"
            #     ],
            #     best_for=[
            #         RegionType.TITLE, RegionType.COLUMN, RegionType.LIST_ITEM
            #     ],
            #     languages=["en", "ch", "ja", "ko", "ar", "hi", "th", "vi"],
            #     processing_speed=0.8,
            #     accuracy_rating=0.82,
            #     confidence_reliability=0.6,
            #     memory_usage=1.5,
            #     gpu_capable=True
            # ),

            OCREngineType.SURYA: EngineCapabilities(
                engine_type=OCREngineType.SURYA,
                strengths=[
                    "layout_analysis", "multilingual",
                    "handwriting", "reading_order", "tables"
                ],
                weaknesses=[
                    "Higher memory footprint", "Requires GPU for best speed"
                ],
                best_for=[
                    RegionType.PARAGRAPH, RegionType.HANDWRITING, RegionType.SIGNATURE,
                    RegionType.FORM_FIELD, RegionType.TABLE_CELL, RegionType.TITLE,
                    RegionType.HEADER, RegionType.FOOTER
                ],
                languages=["en", "es", "fr", "de", "it", "pt", "ru", "ch", "ja", "ko", "ar", "hi"],
                processing_speed=0.8,
                accuracy_rating=0.92,
                confidence_reliability=0.88,
                memory_usage=3.0,
                gpu_capable=True
            ),
            
            OCREngineType.EASYOCR: EngineCapabilities(
                engine_type=OCREngineType.EASYOCR,
                strengths=[
                    "Fast processing", "Good orientation handling",
                    "Multiple language support", "Good for validation"
                ],
                weaknesses=[
                    "Less medical specialization", "Lower accuracy on complex layouts",
                    "Limited fine-tuning options"
                ],
                best_for=[
                    RegionType.TITLE, RegionType.HEADER, RegionType.FOOTER
                ],
                languages=["en", "ch_sim", "ja", "ko", "th", "vi", "ar"],
                processing_speed=1.5,
                accuracy_rating=0.78,
                confidence_reliability=0.75,
                memory_usage=1.2,
                gpu_capable=True
            )
        }
    
    def _initialize_engines(self):
        """Initialize all available OCR engines."""
        try:
            # Tesseract
            self.engines[OCREngineType.TESSERACT] = TesseractEngine()
            self.logger.info("Tesseract engine initialized")
        except Exception as e:
            self.logger.warning(f"Tesseract engine failed to initialize: {e}")
        
        # PaddleOCR inactive — kept for future use
        # try:
        #     # PaddleOCR
        #     self.engines[OCREngineType.PADDLEOCR] = PaddleOCREngine()
        #     self.logger.info("PaddleOCR engine initialized")
        # except Exception as e:
        #     self.logger.warning(f"PaddleOCR engine failed to initialize: {e}")

        try:
            # Surya
            self.engines[OCREngineType.SURYA] = SuryaEngine()
            self.engines[OCREngineType.SURYA].initialize()
            self.logger.info("Surya engine initialized")
        except Exception as e:
            self.logger.warning(f"Surya engine failed to initialize: {e}")
        
        try:
            # EasyOCR
            self.engines[OCREngineType.EASYOCR] = EasyOCREngine()
            self.logger.info("EasyOCR engine initialized")
        except Exception as e:
            self.logger.warning(f"EasyOCR engine failed to initialize: {e}")
        
        self.logger.info(f"Initialized {len(self.engines)} OCR engines")
    
    def _initialize_routing_rules(self) -> Dict[RegionType, List[RoutingDecision]]:
        """Initialize routing rules for different region types."""
        return {
            RegionType.PARAGRAPH: [
                RoutingDecision(
                    primary_engine=OCREngineType.SURYA,
                    fallback_engines=[OCREngineType.TESSERACT, OCREngineType.EASYOCR],
                    confidence_threshold=0.80,
                    reason="Surya layout analysis optimal for paragraph text",
                    expected_accuracy=0.92,
                    processing_priority=2
                )
            ],

            RegionType.HANDWRITING: [
                RoutingDecision(
                    primary_engine=OCREngineType.SURYA,
                    fallback_engines=[OCREngineType.TESSERACT, OCREngineType.EASYOCR],
                    confidence_threshold=0.70,
                    reason="Surya specialized for handwritten text recognition",
                    expected_accuracy=0.88,
                    processing_priority=1
                )
            ],

            RegionType.SIGNATURE: [
                RoutingDecision(
                    primary_engine=OCREngineType.SURYA,
                    fallback_engines=[OCREngineType.TESSERACT, OCREngineType.EASYOCR],
                    confidence_threshold=0.60,
                    reason="Surya best for signature recognition",
                    expected_accuracy=0.75,
                    processing_priority=1
                )
            ],

            RegionType.FORM_FIELD: [
                RoutingDecision(
                    primary_engine=OCREngineType.SURYA,
                    fallback_engines=[OCREngineType.TESSERACT, OCREngineType.EASYOCR],
                    confidence_threshold=0.85,
                    reason="Surya layout-aware recognition optimal for form fields",
                    expected_accuracy=0.93,
                    processing_priority=1
                )
            ],

            RegionType.TABLE_CELL: [
                RoutingDecision(
                    primary_engine=OCREngineType.SURYA,
                    fallback_engines=[OCREngineType.TESSERACT, OCREngineType.EASYOCR],
                    confidence_threshold=0.80,
                    reason="Surya table analysis ideal for table cells",
                    expected_accuracy=0.90,
                    processing_priority=2
                )
            ],

            RegionType.TITLE: [
                RoutingDecision(
                    primary_engine=OCREngineType.SURYA,
                    fallback_engines=[OCREngineType.TESSERACT, OCREngineType.EASYOCR],
                    confidence_threshold=0.75,
                    reason="Surya reading order detection optimal for titles",
                    expected_accuracy=0.90,
                    processing_priority=3
                )
            ],

            RegionType.HEADER: [
                RoutingDecision(
                    primary_engine=OCREngineType.SURYA,
                    fallback_engines=[OCREngineType.TESSERACT, OCREngineType.EASYOCR],
                    confidence_threshold=0.80,
                    reason="Surya layout analysis for headers",
                    expected_accuracy=0.91,
                    processing_priority=3
                )
            ],

            RegionType.FOOTER: [
                RoutingDecision(
                    primary_engine=OCREngineType.SURYA,
                    fallback_engines=[OCREngineType.TESSERACT, OCREngineType.EASYOCR],
                    confidence_threshold=0.80,
                    reason="Surya layout analysis for footers",
                    expected_accuracy=0.90,
                    processing_priority=4
                )
            ]
        }
    
    def route_region(self, image: np.ndarray, 
                    bbox: Tuple[int, int, int, int],
                    region_type: RegionType,
                    document_type: Optional[DocumentType] = None,
                    field_type: Optional[FieldType] = None,
                    strategy: RoutingStrategy = RoutingStrategy.CONTENT_BASED) -> RoutingDecision:
        """
        Route a region to the optimal OCR engine.
        
        Args:
            image: Full document image
            bbox: Region bounding box
            region_type: Type of region
            document_type: Type of document (optional)
            field_type: Type of field (optional)
            strategy: Routing strategy to use
            
        Returns:
            RoutingDecision with engine selection
        """
        # Get base routing decision
        base_decisions = self.routing_rules.get(region_type, [])
        if not base_decisions:
            # Fallback decision
            decision = RoutingDecision(
                primary_engine=OCREngineType.TESSERACT,
                fallback_engines=[OCREngineType.EASYOCR],
                confidence_threshold=0.7,
                reason="Default fallback routing",
                expected_accuracy=0.75,
                processing_priority=3
            )
        else:
            decision = base_decisions[0]  # Use first (best) decision
        
        # Apply strategy-specific modifications
        if strategy == RoutingStrategy.CONTENT_BASED:
            decision = self._apply_content_analysis(decision, image, bbox, region_type)
        elif strategy == RoutingStrategy.CONFIDENCE_BASED:
            decision = self._apply_confidence_analysis(decision, region_type)
        elif strategy == RoutingStrategy.HYBRID:
            decision = self._apply_content_analysis(decision, image, bbox, region_type)
            decision = self._apply_confidence_analysis(decision, region_type)
        elif strategy == RoutingStrategy.PARALLEL_CONSENSUS:
            decision.fallback_engines = list(OCREngineType)
            decision.reason += " (parallel consensus mode)"
        elif strategy == RoutingStrategy.FALLBACK_CHAIN:
            # Ensure all engines are in fallback chain
            available_engines = [e for e in OCREngineType if e in self.engines]
            decision.fallback_engines = [e for e in available_engines if e != decision.primary_engine]
        
        return decision
    
    def _apply_content_analysis(self, decision: RoutingDecision, 
                              image: np.ndarray, bbox: Tuple[int, int, int, int],
                              region_type: RegionType) -> RoutingDecision:
        """Apply content-based routing modifications."""
        x1, y1, x2, y2 = bbox
        region = image[y1:y2, x1:x2]
        
        # Analyze region characteristics
        analysis = self.psm_router.analyze_region(image, bbox)
        
        # Modify routing based on analysis
        if analysis.text_density < 0.05:  # Very sparse text
            if OCREngineType.EASYOCR in self.engines:
                decision.primary_engine = OCREngineType.EASYOCR
                decision.reason += " (sparse text optimization)"
        
        elif analysis.aspect_ratio > 8.0:  # Very wide region
            decision.confidence_threshold -= 0.05  # Lower threshold for challenging regions
            decision.reason += " (wide aspect ratio adjustment)"
        
        return decision
    
    def _apply_confidence_analysis(self, decision: RoutingDecision,
                                 region_type: RegionType) -> RoutingDecision:
        """Apply confidence-based routing modifications."""
        # Check performance history
        if region_type in self.performance_history:
            region_history = self.performance_history[region_type]
            
            # Find best performing engine for this region type
            best_engine = max(region_history.items(), key=lambda x: x[1])
            if best_engine[1] > 0.9 and best_engine[0] in self.engines:  # High performance
                decision.primary_engine = OCREngineType(best_engine[0])
                decision.reason += f" (performance history: {best_engine[1]:.2f})"
                decision.expected_accuracy = best_engine[1]
        
        return decision
    
    def process_region(self, image: np.ndarray,
                      bbox: Tuple[int, int, int, int],
                      region_type: RegionType,
                      document_type: Optional[DocumentType] = None,
                      field_type: Optional[FieldType] = None,
                      strategy: RoutingStrategy = RoutingStrategy.CONTENT_BASED) -> UnifiedOCRResult:
        """
        Process a region using the optimal OCR engine(s).
        
        Args:
            image: Full document image
            bbox: Region bounding box
            region_type: Type of region
            document_type: Type of document (optional)
            field_type: Type of field (optional)
            strategy: Routing strategy to use
            
        Returns:
            UnifiedOCRResult with processed text
        """
        start_time = time.time()
        
        # Route to optimal engine
        routing_decision = self.route_region(
            image, bbox, region_type, document_type, field_type, strategy
        )
        
        individual_results = {}
        primary_result = None
        
        try:
            # Process with primary engine
            primary_result = self._process_with_engine(
                routing_decision.primary_engine, image, bbox, region_type, field_type
            )
            individual_results[routing_decision.primary_engine] = primary_result
            
            # Check if fallback needed
            needs_fallback = (
                primary_result is None or 
                self._get_result_confidence(primary_result) < routing_decision.confidence_threshold
            )
            
            # Process with fallback engines if needed
            if needs_fallback and routing_decision.fallback_engines:
                for fallback_engine in routing_decision.fallback_engines[:2]:  # Limit to 2 fallbacks
                    if fallback_engine not in self.engines:
                        continue
                        
                    fallback_result = self._process_with_engine(
                        fallback_engine, image, bbox, region_type, field_type
                    )
                    
                    if fallback_result:
                        individual_results[fallback_engine] = fallback_result
                        
                        # Use fallback if better confidence
                        if (primary_result is None or 
                            self._get_result_confidence(fallback_result) > 
                            self._get_result_confidence(primary_result)):
                            primary_result = fallback_result
                            routing_decision.primary_engine = fallback_engine
            
            # Build unified result
            if primary_result:
                final_text = self._get_result_text(primary_result)
                final_confidence = self._get_result_confidence(primary_result)
                
                # Apply medical post-processing
                if strategy != RoutingStrategy.PARALLEL_CONSENSUS:
                    final_text = self._apply_medical_postprocessing(final_text, field_type)
                
                # Calculate consensus score if multiple results
                consensus_score = self._calculate_consensus_score(individual_results)
                
                # Calculate quality metrics
                quality_metrics = self._calculate_quality_metrics(
                    individual_results, final_text, final_confidence
                )
                
                processing_time = time.time() - start_time
                
                return UnifiedOCRResult(
                    text=final_text,
                    confidence=final_confidence,
                    bbox=bbox,
                    primary_engine=routing_decision.primary_engine,
                    engines_used=list(individual_results.keys()),
                    processing_time=processing_time,
                    individual_results=individual_results,
                    consensus_score=consensus_score,
                    quality_metrics=quality_metrics,
                    metadata={
                        'routing_reason': routing_decision.reason,
                        'region_type': region_type.value,
                        'strategy': strategy.value,
                        'fallback_used': len(individual_results) > 1
                    }
                )
            
        except Exception as e:
            self.logger.error(f"Region processing failed: {e}")
        
        # Fallback result
        processing_time = time.time() - start_time
        return UnifiedOCRResult(
            text="",
            confidence=0.0,
            bbox=bbox,
            primary_engine=routing_decision.primary_engine,
            engines_used=[],
            processing_time=processing_time,
            individual_results={},
            consensus_score=0.0,
            quality_metrics={'error': True},
            metadata={'error': 'Processing failed'}
        )
    
    def _process_with_engine(self, engine_type: OCREngineType,
                           image: np.ndarray, bbox: Tuple[int, int, int, int],
                           region_type: RegionType, field_type: Optional[FieldType]) -> Any:
        """Process region with specific engine."""
        if engine_type not in self.engines:
            return None
        
        engine = self.engines[engine_type]
        x1, y1, x2, y2 = bbox
        region = image[y1:y2, x1:x2]
        
        try:
            if engine_type == OCREngineType.TESSERACT:
                return engine.recognize_text(
                    region, 
                    region_type=region_type.value if region_type else None,
                    field_type=field_type
                )
            # PaddleOCR inactive — kept for future use
            # elif engine_type == OCREngineType.PADDLEOCR:
            #     return engine.recognize_text(region)
            elif engine_type == OCREngineType.SURYA:
                engine = self.engines[OCREngineType.SURYA]
                return engine.recognize_text(
                    region,
                    region_bbox=bbox if bbox != (0, 0, 0, 0) else None,
                    detect_layout=(region_type in [RegionType.TABLE_CELL, RegionType.PARAGRAPH]),
                )
            elif engine_type == OCREngineType.EASYOCR:
                return engine.recognize_text(region)
            
        except Exception as e:
            self.logger.warning(f"Engine {engine_type.value} failed: {e}")
            return None
    
    def _get_result_text(self, result: Any) -> str:
        """Extract text from any OCR result type."""
        if hasattr(result, 'text'):
            return result.text
        elif hasattr(result, 'full_text'):
            return result.full_text
        return str(result) if result else ""
    
    def _get_result_confidence(self, result: Any) -> float:
        """Extract confidence from any OCR result type."""
        if hasattr(result, 'confidence'):
            return result.confidence
        elif hasattr(result, 'metadata') and 'avg_confidence' in result.metadata:
            return result.metadata['avg_confidence']
        return 0.0
    
    def _apply_medical_postprocessing(self, text: str, field_type: Optional[FieldType]) -> str:
        """Apply medical-specific post-processing."""
        if not text or not field_type:
            return text
        
        # Use medical lexicon for spell correction
        try:
            # Determine appropriate vocabulary categories
            if field_type == FieldType.MEDICATION:
                categories = ['medications']
            elif field_type == FieldType.DIAGNOSIS:
                categories = ['diagnoses']
            else:
                categories = None  # Use all categories
            
            correction_result = self.medical_lexicon.correct_text(text, categories)
            return correction_result.corrected_text
            
        except Exception as e:
            self.logger.warning(f"Medical post-processing failed: {e}")
            return text
    
    def _calculate_consensus_score(self, results: Dict[OCREngineType, Any]) -> float:
        """Calculate consensus score across multiple engine results."""
        if len(results) < 2:
            return 1.0
        
        texts = [self._get_result_text(result) for result in results.values()]
        confidences = [self._get_result_confidence(result) for result in results.values()]
        
        # Calculate text similarity
        similarity_scores = []
        for i, text1 in enumerate(texts):
            for j, text2 in enumerate(texts[i+1:], i+1):
                similarity = self._calculate_text_similarity(text1, text2)
                weight = (confidences[i] + confidences[j]) / 2
                similarity_scores.append(similarity * weight)
        
        return np.mean(similarity_scores) if similarity_scores else 0.0
    
    def _calculate_text_similarity(self, text1: str, text2: str) -> float:
        """Calculate similarity between two text strings."""
        from difflib import SequenceMatcher
        return SequenceMatcher(None, text1.lower(), text2.lower()).ratio()
    
    def _calculate_quality_metrics(self, results: Dict[OCREngineType, Any],
                                 final_text: str, final_confidence: float) -> Dict[str, float]:
        """Calculate quality metrics for the OCR result."""
        metrics = {
            'final_confidence': final_confidence,
            'text_length': len(final_text),
            'num_engines_used': len(results),
            'consensus_available': len(results) > 1
        }
        
        # Add engine-specific metrics
        for engine_type, result in results.items():
            prefix = engine_type.value
            metrics[f'{prefix}_confidence'] = self._get_result_confidence(result)
            metrics[f'{prefix}_text_length'] = len(self._get_result_text(result))
        
        return metrics
    
    def batch_process_regions(self, image: np.ndarray,
                            regions: List[Tuple[Tuple[int, int, int, int], RegionType, Optional[FieldType]]],
                            strategy: RoutingStrategy = RoutingStrategy.CONTENT_BASED,
                            max_workers: int = 4) -> List[UnifiedOCRResult]:
        """
        Process multiple regions in parallel.
        
        Args:
            image: Full document image
            regions: List of (bbox, region_type, field_type) tuples
            strategy: Routing strategy to use
            max_workers: Maximum number of parallel workers
            
        Returns:
            List of UnifiedOCRResult objects
        """
        results = [None] * len(regions)
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_index = {}
            for i, (bbox, region_type, field_type) in enumerate(regions):
                future = executor.submit(
                    self.process_region, image, bbox, region_type, None, field_type, strategy
                )
                future_to_index[future] = i
            
            # Collect results
            for future in as_completed(future_to_index):
                index = future_to_index[future]
                try:
                    results[index] = future.result()
                except Exception as e:
                    self.logger.error(f"Batch processing failed for region {index}: {e}")
                    bbox, region_type, field_type = regions[index]
                    results[index] = UnifiedOCRResult(
                        text="",
                        confidence=0.0,
                        bbox=bbox,
                        primary_engine=OCREngineType.TESSERACT,
                        engines_used=[],
                        processing_time=0.0,
                        individual_results={},
                        consensus_score=0.0,
                        quality_metrics={'error': True},
                        metadata={'batch_error': str(e)}
                    )
        
        return results
    
    def get_engine_status(self) -> Dict[str, Any]:
        """Get status of all OCR engines."""
        status = {
            'total_engines': len(self.engine_capabilities),
            'available_engines': len(self.engines),
            'engine_details': {}
        }
        
        for engine_type, capabilities in self.engine_capabilities.items():
            is_available = engine_type in self.engines
            
            status['engine_details'][engine_type.value] = {
                'available': is_available,
                'capabilities': {
                    'processing_speed': capabilities.processing_speed,
                    'accuracy_rating': capabilities.accuracy_rating,
                    'memory_usage': capabilities.memory_usage,
                    'gpu_capable': capabilities.gpu_capable
                },
                'strengths': capabilities.strengths,
                'best_for': [rt.value for rt in capabilities.best_for]
            }
        
        return status

def test_engine_router():
    """Test function for OCR engine router."""
    router = OCREngineRouter()
    
    # Create test image
    test_image = np.zeros((300, 500, 3), dtype=np.uint8)
    test_image.fill(255)  # White background
    
    # Add different types of content
    cv2.putText(test_image, "PATIENT MEDICAL RECORD", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)  # Title
    cv2.putText(test_image, "Name: John Smith", (50, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)  # Form field
    cv2.putText(test_image, "This patient presents with symptoms", (50, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)  # Paragraph start
    cv2.putText(test_image, "of hypertension and requires", (50, 170),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)  # Paragraph cont.
    cv2.putText(test_image, "Signature: ____________", (50, 220), 
                cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.6, (0, 0, 0), 1)  # Signature
    cv2.putText(test_image, "Page 1 of 3", (350, 280), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)  # Footer
    
    print("Testing OCR Engine Router:")
    print("-" * 50)
    
    # Test engine status
    status = router.get_engine_status()
    print(f"Engine Status:")
    print(f"  Available: {status['available_engines']}/{status['total_engines']}")
    for engine_name, details in status['engine_details'].items():
        if details['available']:
            print(f"  ✓ {engine_name}: Speed={details['capabilities']['processing_speed']:.1f}x, "
                  f"Accuracy={details['capabilities']['accuracy_rating']:.2f}")
        else:
            print(f"  ✗ {engine_name}: Not available")
    print()
    
    # Test region processing
    test_regions = [
        ((50, 30, 350, 70), RegionType.TITLE, None),
        ((50, 80, 250, 120), RegionType.FORM_FIELD, FieldType.PATIENT_NAME),
        ((50, 130, 400, 190), RegionType.PARAGRAPH, None),
        ((50, 200, 300, 240), RegionType.SIGNATURE, None),
        ((350, 260, 450, 290), RegionType.FOOTER, None)
    ]
    
    print("Processing Regions:")
    for i, (bbox, region_type, field_type) in enumerate(test_regions):
        print(f"\nRegion {i+1}: {region_type.value}")
        
        # Test routing decision
        routing = router.route_region(test_image, bbox, region_type, field_type=field_type)
        print(f"  Routing: {routing.primary_engine.value} (conf≥{routing.confidence_threshold:.2f})")
        print(f"  Reason: {routing.reason}")
        print(f"  Fallbacks: {[e.value for e in routing.fallback_engines[:2]]}")
        
        # Process the region
        result = router.process_region(test_image, bbox, region_type, field_type=field_type)
        print(f"  Result: '{result.text}' (conf: {result.confidence:.3f})")
        print(f"  Engine Used: {result.primary_engine.value}")
        print(f"  Processing Time: {result.processing_time:.3f}s")
        print(f"  Consensus Score: {result.consensus_score:.3f}")
    
    # Test batch processing
    print(f"\nBatch Processing Test:")
    batch_results = router.batch_process_regions(test_image, test_regions)
    
    total_time = sum(r.processing_time for r in batch_results)
    avg_confidence = np.mean([r.confidence for r in batch_results if r.confidence > 0])
    
    print(f"  Total Processing Time: {total_time:.3f}s")
    print(f"  Average Confidence: {avg_confidence:.3f}")
    print(f"  Successful Regions: {sum(1 for r in batch_results if r.text.strip())}/{len(batch_results)}")
    
    return router

if __name__ == "__main__":
    test_engine_router()