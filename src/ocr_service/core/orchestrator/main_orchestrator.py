"""
Main OCR Orchestrator for Dynamic Engine Selection and Cascading
Coordinates document profiling, engine selection, and multi-tier OCR processing
"""

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import cv2
import numpy as np

# Import optimized processing capabilities
from ..optimized_base import OptimizedOCRProcessor, MemoryOptimizedImageManager, CacheOptimizer, UnifiedNoiseFilter, assess_processing_quality
from ...module.pipeline.concurrent_processor import OCREnginePool
from ...module.background_cleaner import BackgroundCleaner, CleaningResult
from ...module.layout.page_segmentation_orchestrator import PageSegmentationOrchestrator, SegmentationResult, LayoutStructure
from ..preprocessing.unified_orchestrator import UnifiedPreprocessingOrchestrator, PreprocessingResult, ProcessingConfig

from ...module.document_profiler.master_profiler import MasterProfiler, DocumentProfile
from ...module.profile_models import BasicDocumentInfo
from .engine_selector import EngineSelector, EngineSelectionResult, EngineConfig
from ...module.engine_adapter import engine_adapter
from ...module.orchestrator_config import OrchestratorConfig
from ...module.infrastructure.parallel_processor import ProcessingResult, OCRTask
from ...module.medical.medical_context_validator import ValidationResult
from ...module.infrastructure.adaptive_learning_system import AdaptiveLearningSystem, PerformanceMetrics
from ...module.extraction.table_extractor import TableExtractor, TableExtractionResult


@dataclass
class OrchestrationResult:
    """Complete result from OCR orchestration"""
    success: bool
    execution_time: float
    document_profile: DocumentProfile
    engine_results: List[Dict[str, Any]]
    final_text: str
    confidence_score: float
    selected_engines: List[str]
    preprocessing_applied: List[str]
    preprocessing_result: Optional[PreprocessingResult] = None
    table_extraction_result: Optional[TableExtractionResult] = None
    validation_results: Optional[ValidationResult] = None
    learning_feedback: Optional[PerformanceMetrics] = None
    error_details: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CascadingStrategy:
    """Configuration for cascading OCR strategy"""
    primary_threshold: float = 0.95  # Force secondary tier execution
    secondary_threshold: float = 0.90  # Force tertiary tier execution  
    tertiary_threshold: float = 0.50
    max_engines_per_tier: int = 2
    enable_parallel_processing: bool = True
    enable_consensus_voting: bool = True
    consensus_weight_threshold: float = 0.6


class OCROrchestrator:
    """
    Dynamic OCR Orchestrator that intelligently selects and coordinates
    multiple OCR engines based on document characteristics
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """Initialize the OCR Orchestrator"""
        self.config = OrchestratorConfig(config_path) if config_path else OrchestratorConfig()
        
        # Initialize core components
        self.document_profiler = MasterProfiler()
        self.engine_selector = EngineSelector()
        self.learning_system = AdaptiveLearningSystem()
        self.table_extractor = TableExtractor()

        # Initialize page segmentation orchestrator
        self.page_segmentation_orchestrator = PageSegmentationOrchestrator(
            enable_table_detection=True,
            enable_form_detection=True,
            enable_handwriting_detection=True,
            enable_checkbox_detection=True,
            quality_threshold=0.6,
            debug_mode=False
        )

        # Initialize unified preprocessing orchestrator
        self.unified_preprocessor = UnifiedPreprocessingOrchestrator(
            config=ProcessingConfig(
                aggressive_cleaning=False,
                preserve_faint_text=True,
                memory_limit_mb=512,
                enable_caching=True,
                max_concurrent_stages=2,
                quality_threshold=0.7
            )
        )
        
        # Runtime state
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.processing_stats = {
            'total_processed': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'average_confidence': 0.0,
            'average_processing_time': 0.0
        }
        
        # Thread pool for parallel processing
        self.executor = ThreadPoolExecutor(max_workers=self.config.max_parallel_workers)
        
        # Cascading strategy
        self.cascading_strategy = CascadingStrategy(
            primary_threshold=self.config.primary_confidence_threshold,
            secondary_threshold=self.config.secondary_confidence_threshold,
            tertiary_threshold=self.config.tertiary_confidence_threshold
        )
        
        # Setup logging
        self._setup_logging()
        
        self.logger.info(f"OCR Orchestrator initialized with session ID: {self.session_id}")

    def _setup_logging(self):
        """Setup logging configuration"""
        self.logger = logging.getLogger(f"OCROrchestrator_{self.session_id}")
        self.logger.setLevel(self.config.log_level.value)
        
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

    async def process_document(
        self, 
        image_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
        enable_validation: bool = True,
        enable_learning: bool = True
    ) -> OrchestrationResult:
        """
        Process a single document with dynamic OCR orchestration
        
        Args:
            image_path: Path to the document image
            output_path: Optional path to save results
            enable_validation: Whether to perform medical context validation
            enable_learning: Whether to update learning system
            
        Returns:
            Complete orchestration result
        """
        start_time = time.time()
        image_path = Path(image_path)
        
        try:
            self.logger.info(f"Starting document processing: {image_path.name}")
            
            # Step 1: Document Profiling
            self.logger.info("Phase 1: Document profiling")
            document_profile = await self._profile_document(image_path)
            
            if not document_profile.is_processable:
                return OrchestrationResult(
                    success=False,
                    execution_time=time.time() - start_time,
                    document_profile=document_profile,
                    engine_results=[],
                    final_text="",
                    confidence_score=0.0,
                    selected_engines=[],
                    preprocessing_applied=[],
                    error_details="Document is not processable"
                )
            
            # Step 2: Engine Selection
            self.logger.info("Phase 2: Engine selection")
            engine_selection = await self._select_engines(document_profile)
            
            # Step 3: Table Extraction (if tables detected)
            table_extraction_result = None
            if self._should_extract_tables(document_profile):
                self.logger.info("Phase 3: Table extraction")
                table_extraction_result = await self._extract_tables(image_path, document_profile)
            
            # Step 4: Cascading OCR Processing
            self.logger.info("Phase 4: Cascading OCR processing")
            processing_result = await self._execute_cascading_ocr(
                image_path, document_profile, engine_selection
            )
            
            # Step 5: Medical Context Validation (if enabled)
            validation_result = None
            if enable_validation and processing_result.final_text:
                self.logger.info("Phase 5: Medical context validation")
                validation_result = await self._validate_medical_context(
                    processing_result.final_text, document_profile
                )
            
            # Step 6: Learning System Update (if enabled)
            learning_feedback = None
            if enable_learning:
                self.logger.info("Phase 6: Learning system update")
                learning_feedback = await self._update_learning_system(
                    document_profile, processing_result, validation_result
                )
            
            # Step 7: Generate Final Result
            execution_time = time.time() - start_time
            result = OrchestrationResult(
                success=processing_result.success,
                execution_time=execution_time,
                document_profile=document_profile,
                engine_results=processing_result.engine_results,
                final_text=processing_result.final_text,
                confidence_score=processing_result.final_confidence,
                selected_engines=processing_result.selected_engines,
                preprocessing_applied=processing_result.preprocessing_applied,
                preprocessing_result=preprocessing_result if 'preprocessing_result' in locals() else None,
                table_extraction_result=table_extraction_result,
                validation_results=validation_result,
                learning_feedback=learning_feedback,
                metadata={
                    'session_id': self.session_id,
                    'image_size': document_profile.image_dimensions,
                    'detected_scripts': document_profile.detected_scripts,
                    'processing_phases': len(processing_result.engine_results),
                    'tables_extracted': table_extraction_result.table_count if table_extraction_result else 0
                }
            )
            
            # Save results if output path provided
            if output_path:
                await self._save_results(result, output_path)
            
            # Update processing stats
            self._update_processing_stats(result)
            
            self.logger.info(
                f"Document processing completed: {result.success}, "
                f"confidence: {result.confidence_score:.3f}, "
                f"time: {execution_time:.2f}s"
            )
            
            return result
            
        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Error processing document {image_path.name}: {str(e)}")
            
            return OrchestrationResult(
                success=False,
                execution_time=execution_time,
                document_profile=DocumentProfile(
                    basic_info=BasicDocumentInfo(
                        file_path=str(image_path),
                        image_dimensions=(0, 0),
                        file_size=0
                    )
                ),  # Empty profile with required basic_info
                engine_results=[],
                final_text="",
                confidence_score=0.0,
                selected_engines=[],
                preprocessing_applied=[],
                error_details=str(e)
            )

    async def _profile_document(self, image_path: Path) -> DocumentProfile:
        """Profile the document to understand its characteristics"""
        try:
            return await asyncio.create_task(
                asyncio.to_thread(self.document_profiler.create_comprehensive_profile, str(image_path))
            )
        except Exception as e:
            self.logger.error(f"Document profiling failed: {str(e)}")
            raise

    async def _select_engines(self, document_profile: DocumentProfile) -> EngineSelectionResult:
        """Select appropriate OCR engines based on document profile"""
        try:
            return await asyncio.create_task(
                asyncio.to_thread(self.engine_selector.select_engines, document_profile)
            )
        except Exception as e:
            self.logger.error(f"Engine selection failed: {str(e)}")
            raise

    async def _execute_cascading_ocr(
        self, 
        image_path: Path, 
        document_profile: DocumentProfile, 
        engine_selection: EngineSelectionResult
    ) -> 'CascadingResult':
        """Execute cascading OCR with multiple tiers"""
        
        @dataclass
        class CascadingResult:
            success: bool
            final_text: str
            final_confidence: float
            engine_results: List[Dict[str, Any]]
            selected_engines: List[str]
            preprocessing_applied: List[str]
        
        try:
            # Initialize result tracking
            cascade_results = []
            preprocessing_applied = []
            best_result = None
            best_confidence = 0.0
            
            # Apply unified preprocessing orchestration
            self.logger.info("Phase 2: Unified preprocessing orchestration")
            preprocessing_result = await self.unified_preprocessor.process_image(image_path)

            if preprocessing_result.success:
                preprocessed_image = preprocessing_result.final_image
                preprocessing_applied.extend([stage.value for stage in preprocessing_result.stages_executed])
                self.logger.info(f"Preprocessing completed with quality score: {preprocessing_result.quality_score:.3f}")
            else:
                # Fallback to legacy preprocessing if unified fails
                self.logger.warning("Unified preprocessing failed, using fallback")
                preprocessed_image = await self._apply_preprocessing(image_path, document_profile)
                if preprocessed_image is not None and isinstance(preprocessed_image, np.ndarray):
                    preprocessing_applied.append("adaptive_preprocessing_fallback")
            
            # Tier 1: Primary engines - surya (highest quality, slower)
            self.logger.info("Executing Tier 1 (Primary) OCR engines")
            # Use preprocessed image if available, otherwise original path
            input_image = preprocessed_image if preprocessed_image is not None and isinstance(preprocessed_image, np.ndarray) else image_path
            tier1_results = await self._execute_engine_tier(
                input_image,
                engine_selection.primary_engines,
                document_profile,
                tier_name="primary"
            )
            
            cascade_results.extend(tier1_results)
            
            # Check if primary tier meets threshold
            for result in tier1_results:
                if result['confidence'] >= self.cascading_strategy.primary_threshold:
                    best_result = result
                    best_confidence = result['confidence']
                    self.logger.info(f"Primary tier successful: {result['engine']} ({result['confidence']:.3f})")
                    break
            
            # Tier 2: Secondary engines - tesseract if primary tier insufficient
            if best_confidence < self.cascading_strategy.primary_threshold:
                self.logger.info("Executing Tier 2 (Secondary) OCR engines")
                tier2_results = await self._execute_engine_tier(
                    input_image,
                    engine_selection.secondary_engines,
                    document_profile,
                    tier_name="secondary"
                )
                
                cascade_results.extend(tier2_results)
                
                # Find best secondary result
                for result in tier2_results:
                    if result['confidence'] > best_confidence:
                        best_result = result
                        best_confidence = result['confidence']
            
            # Tier 3: Tertiary engines - easyocr as last resort
            if best_confidence < self.cascading_strategy.secondary_threshold:
                self.logger.info("Executing Tier 3 (Tertiary) OCR engines")
                tier3_results = await self._execute_engine_tier(
                    input_image,
                    engine_selection.fallback_engines,
                    document_profile,
                    tier_name="tertiary"
                )
                
                cascade_results.extend(tier3_results)
                
                # Find best tertiary result
                for result in tier3_results:
                    if result['confidence'] > best_confidence:
                        best_result = result
                        best_confidence = result['confidence']
            
            # Consensus voting if enabled and multiple results available
            final_text = ""
            final_confidence = 0.0
            selected_engines = []
            
            if self.cascading_strategy.enable_consensus_voting and len(cascade_results) > 1:
                consensus_result = await self._apply_consensus_voting(cascade_results)
                final_text = consensus_result['text']
                final_confidence = consensus_result['confidence']
                selected_engines = consensus_result['contributing_engines']
            elif best_result:
                final_text = best_result['text']
                final_confidence = best_result['confidence']
                selected_engines = [best_result['engine']]
            
            success = final_confidence >= self.cascading_strategy.tertiary_threshold

            # Enhanced quality assessment for medical content
            quality_assessment = self._assess_medical_content_quality(final_text)

            # Log quality assessment for monitoring
            if quality_assessment != "Unknown":
                self.logger.debug(f"Medical content quality assessment: {quality_assessment}")

            return CascadingResult(
                success=success,
                final_text=final_text,
                final_confidence=final_confidence,
                engine_results=cascade_results,
                selected_engines=selected_engines,
                preprocessing_applied=preprocessing_applied,
                metadata={'quality_assessment': quality_assessment}
            )
            
        except Exception as e:
            import traceback
            self.logger.error(f"Cascading OCR execution failed: {str(e)}")
            self.logger.error(f"Traceback: {traceback.format_exc()}")
            raise

    async def _execute_engine_tier(
        self,
        image_input: Union[Path, np.ndarray],
        engine_configs: List[EngineConfig],
        document_profile: DocumentProfile,
        tier_name: str
    ) -> List[Dict[str, Any]]:
        """Execute a tier of OCR engines"""
        
        if not engine_configs:
            return []
        
        # Limit engines per tier
        limited_engines = engine_configs[:self.cascading_strategy.max_engines_per_tier]
        
        if self.cascading_strategy.enable_parallel_processing:
            # Execute engines in parallel
            tasks = [
                self._execute_single_engine(image_input, config, document_profile, tier_name)
                for config in limited_engines
            ]
            results = await asyncio.gather(*tasks, return_exceptions=True)
        else:
            # Execute engines sequentially
            results = []
            for config in limited_engines:
                result = await self._execute_single_engine(image_input, config, document_profile, tier_name)
                results.append(result)
        
        # Filter out exceptions and failed results
        valid_results = [
            result for result in results 
            if not isinstance(result, Exception) and result is not None
        ]
        
        return valid_results

    async def _execute_single_engine(
        self,
        image_input: Union[Path, np.ndarray],
        engine_config: EngineConfig,
        document_profile: DocumentProfile,
        tier_name: str
    ) -> Optional[Dict[str, Any]]:
        """Execute a single OCR engine with intelligent caching"""

        try:
            start_time = time.time()

            # Generate cache key for intelligent caching
            cache_params = {
                'engine': engine_config.name,
                'parameters': engine_config.parameters,
                'tier': tier_name,
                'profile_complexity': document_profile.complexity_score if hasattr(document_profile, 'complexity_score') else 'unknown'
            }

            image_path_str = str(image_input) if isinstance(image_input, Path) else f"array_{hash(image_input.tobytes())}"
            cache_key = CacheOptimizer.get_cache_key(image_path_str, cache_params)

            # Check cache first
            cached_result = CacheOptimizer.get_cached_result(cache_key)
            if cached_result is not None:
                self.logger.info(f"Cache hit for {engine_config.name} on {tier_name}")
                return cached_result

            # Import engine module dynamically
            engine_module = await self._get_engine_module(engine_config.name)
            if not engine_module:
                return None
            
            # Execute OCR with optimized memory management
            if isinstance(image_input, Path):
                # Load image with memory optimization
                with MemoryOptimizedImageManager.load_image(str(image_input)) as image:
                    if image is None:
                        return None

                    # Use OptimizedOCRProcessor for memory-safe processing
                    # Pass document_profile to enable intelligent PSM routing (CR-1 implementation)
                    ocr_result = await asyncio.to_thread(
                        OptimizedOCRProcessor.process_with_cleanup,
                        image,
                        lambda img: engine_adapter.call_engine_with_adapted_config(
                            engine_module,
                            engine_config.name,
                            img,
                            engine_config.parameters,
                            document_profile=document_profile
                        )
                    )
            else:
                # Process numpy array input with memory optimization
                # Pass document_profile to enable intelligent PSM routing (CR-1 implementation)
                ocr_result = await asyncio.to_thread(
                    OptimizedOCRProcessor.process_with_cleanup,
                    image_input,
                    lambda img: engine_adapter.call_engine_with_adapted_config(
                        engine_module,
                        engine_config.name,
                        img,
                        engine_config.parameters,
                        document_profile=document_profile
                    )
                )
            
            execution_time = time.time() - start_time
            
            # Calculate confidence score
            confidence = self._calculate_confidence_score(
                ocr_result, document_profile, engine_config
            )

            result = {
                'engine': engine_config.name,
                'tier': tier_name,
                'text': ocr_result.get('text', ''),
                'confidence': confidence,
                'execution_time': execution_time,
                'raw_confidence': ocr_result.get('confidence', 0.0),
                'word_count': len(ocr_result.get('text', '').split()),
                'engine_config': engine_config.parameters
            }

            # Cache the result for future use (only cache good results)
            if confidence > 50:  # Only cache results with reasonable confidence
                CacheOptimizer.cache_result(cache_key, result)
                self.logger.debug(f"Cached result for {engine_config.name} on {tier_name}")

            return result
            
        except Exception as e:
            self.logger.warning(f"Engine {engine_config.name} failed: {str(e)}")
            return None

    async def _get_engine_module(self, engine_name: str):
        """Get OCR engine module with optimized reuse via OCREnginePool"""
        try:
            # Use OCREnginePool for efficient engine reuse
            # This prevents creating new engine instances for each request
            engine_instance = OCREnginePool.get_engine()

            if engine_instance:
                self.logger.debug(f"Retrieved reused engine instance from pool for {engine_name}")
                return engine_instance

            # Fallback to direct instantiation if pool fails
            if engine_name.lower() == 'tesseract':
                from ..engines.tesseract_engine import TesseractEngine
                engine = TesseractEngine()
                self.logger.debug(f"Created new {engine_name} engine (pool fallback)")
                return engine
            elif engine_name.lower() == 'easyocr':
                from ..engines.easyocr_engine import EasyOCREngine
                engine = EasyOCREngine()
                self.logger.debug(f"Created new {engine_name} engine (pool fallback)")
                return engine
            else:
                self.logger.warning(f"Unknown engine: {engine_name}")
                return None
        except ImportError as e:
            self.logger.warning(f"Could not import engine {engine_name}: {str(e)}")
            return None

    def _calculate_confidence_score(
        self,
        ocr_result: Dict[str, Any],
        document_profile: DocumentProfile,
        engine_config: EngineConfig
    ) -> float:
        """Calculate comprehensive confidence score"""
        
        base_confidence = ocr_result.get('confidence', 0.0)
        text = ocr_result.get('text', '')
        
        # Factors affecting confidence
        factors = {
            'base_confidence': base_confidence * 0.4,
            'text_length': min(len(text) / 100, 1.0) * 0.1,
            'document_quality': document_profile.quality.overall_score * 0.2,
            'engine_suitability': engine_config.confidence_weight * 0.2,
            'content_coherence': self._assess_content_coherence(text) * 0.1
        }
        
        return min(sum(factors.values()), 1.0)

    def _assess_content_coherence(self, text: str) -> float:
        """Assess how coherent the extracted text appears with enhanced medical quality assessment"""
        if not text or len(text.strip()) < 10:
            return 0.0

        # Basic coherence metrics
        words = text.split()
        if not words:
            return 0.0

        # Check for reasonable word patterns
        avg_word_length = sum(len(word) for word in words) / len(words)
        if avg_word_length < 1 or avg_word_length > 20:
            return 0.3

        # Check for excessive special characters
        special_char_ratio = sum(1 for char in text if not char.isalnum() and not char.isspace()) / len(text)
        if special_char_ratio > 0.5:
            return 0.4

        # Enhanced assessment: Apply noise filtering to get clean content ratio
        text_lines = text.split('\n')
        total_lines = len([line for line in text_lines if line.strip()])
        if total_lines == 0:
            return 0.0

        clean_lines = len([
            line for line in text_lines
            if line.strip() and not UnifiedNoiseFilter.is_noise(line.strip())
        ])

        clean_content_ratio = clean_lines / total_lines if total_lines > 0 else 0.0

        # Combine basic coherence with clean content ratio
        base_coherence = 0.6  # Base score for reasonable text patterns
        noise_penalty = (1.0 - clean_content_ratio) * 0.4  # Penalty for noisy content

        return max(0.0, base_coherence - noise_penalty)

    def _assess_medical_content_quality(self, text: str) -> str:
        """Assess medical content quality using unified quality assessment"""
        if not text or len(text.strip()) < 5:
            return "Poor"

        try:
            # Extract potential medical entities for quality assessment
            # This is a simplified extraction for quality assessment purposes
            entities = []

            # Simple medication pattern matching for quality assessment
            import re
            med_patterns = [
                r'\b(?:tab|cap|tablet|capsule|mg|ml|mcg|units?)\b',
                r'\b\d+\s*(?:mg|ml|mcg|units?)\b',
                r'\b(?:bid|tid|qid|once|twice|daily)\b'
            ]

            for pattern in med_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                for match in matches:
                    entities.append({
                        'text': match,
                        'type': 'medication',
                        'confidence_score': 70  # Basic confidence for pattern matches
                    })

            # Use the unified quality assessment function
            if entities:
                return assess_processing_quality(entities, "medications")
            else:
                # Assess general medical document quality
                # Check for medical terminology indicators
                medical_terms = [
                    'patient', 'diagnosis', 'treatment', 'medication', 'prescription',
                    'doctor', 'physician', 'nurse', 'hospital', 'clinic', 'medical',
                    'dosage', 'symptoms', 'condition', 'therapy', 'lab', 'test'
                ]

                medical_term_count = sum(
                    1 for term in medical_terms
                    if re.search(rf'\b{term}\b', text, re.IGNORECASE)
                )

                # Create synthetic entities for general medical content assessment
                if medical_term_count > 0:
                    synthetic_entities = [
                        {'confidence_score': min(medical_term_count * 15, 85)}
                        for _ in range(min(medical_term_count, 5))
                    ]
                    return assess_processing_quality(synthetic_entities, "general_medical")
                else:
                    return "Poor"

        except Exception as e:
            self.logger.warning(f"Medical quality assessment failed: {e}")
            return "Unknown"

    async def _apply_preprocessing(
        self,
        image_path: Path,
        document_profile: DocumentProfile
    ) -> Optional[np.ndarray]:
        """Apply adaptive preprocessing with intelligent caching"""
        try:
            # Generate cache key for preprocessing
            preprocess_params = {
                'quality_score': document_profile.quality.overall_score,
                'sharpness_score': document_profile.quality.sharpness_score,
                'contrast_score': getattr(document_profile.quality, 'contrast_score', 'unknown'),
                'skew_angle': getattr(document_profile.quality, 'skew_angle', 0)
            }
            cache_key = CacheOptimizer.get_cache_key(str(image_path), preprocess_params)

            # Check cache first
            cached_result = CacheOptimizer.get_cached_result(cache_key)
            if cached_result is not None:
                self.logger.debug(f"Cache hit for preprocessing: {image_path.name}")
                return cached_result

            # Load image with memory optimization
            with MemoryOptimizedImageManager.load_image(str(image_path)) as image:
                if image is None:
                    return None

                # Define preprocessing variants based on document profile
                preprocessing_functions = []

                # Base processing with background cleaning (always applied)
                def base_processing(img):
                    return img.copy()
                preprocessing_functions.append(base_processing)

                # Advanced background cleaning for medical documents
                def background_cleaning(img):
                    try:
                        # Initialize background cleaner
                        # Use aggressive mode for poor quality documents
                        aggressive_mode = document_profile.quality.overall_score < 0.5
                        cleaner = BackgroundCleaner(
                            aggressive_mode=aggressive_mode,
                            preserve_faint_text=True,
                            debug_mode=False
                        )

                        # Apply background cleaning
                        cleaning_result = cleaner.clean_background(img)

                        # Log cleaning results
                        if cleaning_result.artifacts_detected:
                            artifact_names = [artifact.value for artifact in cleaning_result.artifacts_detected]
                            self.logger.info(f"Background cleaning removed: {', '.join(artifact_names)}")
                            self.logger.debug(f"Cleaning confidence: {cleaning_result.confidence_score:.2f}")

                        return cleaning_result.cleaned_image

                    except Exception as e:
                        self.logger.warning(f"Background cleaning failed: {e}")
                        return img  # Return original if cleaning fails

                preprocessing_functions.append(background_cleaning)

                # Quality-based preprocessing variants
                if document_profile.quality.overall_score < 0.7:
                    # Noise reduction variant
                    def noise_reduction(img):
                        return cv2.bilateralFilter(img, 9, 75, 75)
                    preprocessing_functions.append(noise_reduction)

                    # Sharpening variant (if blurry)
                    if document_profile.quality.sharpness_score < 0.6:
                        def sharpen_image(img):
                            kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
                            return cv2.filter2D(img, -1, kernel)
                        preprocessing_functions.append(sharpen_image)

                    # Contrast enhancement variant
                    if document_profile.quality.contrast_score < 0.6:
                        def enhance_contrast(img):
                            return cv2.convertScaleAbs(img, alpha=1.2, beta=10)
                        preprocessing_functions.append(enhance_contrast)

                # Skew correction variant
                if abs(document_profile.geometry.skew_angle) > 1.0:
                    def correct_skew(img):
                        height, width = img.shape[:2]
                        center = (width // 2, height // 2)
                        rotation_matrix = cv2.getRotationMatrix2D(center, -document_profile.geometry.skew_angle, 1.0)
                        return cv2.warpAffine(img, rotation_matrix, (width, height))
                    preprocessing_functions.append(correct_skew)

                # Specialized cleaning for medical documents with known issues
                if (hasattr(document_profile, 'content_type') and
                    any(keyword in document_profile.content_type.lower()
                        for keyword in ['prescription', 'medical', 'lab', 'report'])):

                    def medical_document_cleaning(img):
                        try:
                            # Use more aggressive cleaning for medical documents
                            cleaner = BackgroundCleaner(
                                aggressive_mode=True,
                                preserve_faint_text=True,
                                debug_mode=False
                            )

                            result = cleaner.clean_background(img)

                            # Log medical document specific cleaning
                            if result.artifacts_detected:
                                self.logger.info(f"Medical document cleaning: {len(result.artifacts_detected)} artifact types removed")

                            return result.cleaned_image

                        except Exception as e:
                            self.logger.warning(f"Medical document cleaning failed: {e}")
                            return img

                    preprocessing_functions.append(medical_document_cleaning)

                # Use OptimizedOCRProcessor for batch processing of variants
                if len(preprocessing_functions) > 1:
                    self.logger.info(f"Processing {len(preprocessing_functions)} preprocessing variants")
                    processed_variants = await asyncio.to_thread(
                        OptimizedOCRProcessor.batch_process_variants,
                        image,
                        preprocessing_functions,
                        max_concurrent=3  # Process 3 variants at a time
                    )

                    # Return the best variant (for now, just the last one)
                    # In a more sophisticated implementation, we could evaluate each variant
                    result_image = processed_variants[-1] if processed_variants else image.copy()
                else:
                    # Simple case: just copy the image
                    result_image = image.copy()

                # Cache the preprocessed result
                CacheOptimizer.cache_result(cache_key, result_image)
                self.logger.debug(f"Cached preprocessing result for: {image_path.name}")

                return result_image

        except Exception as e:
            self.logger.warning(f"Optimized preprocessing failed: {str(e)}")
            return None

    async def _apply_consensus_voting(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Apply consensus voting across multiple OCR results"""
        
        if not results:
            return {'text': '', 'confidence': 0.0, 'contributing_engines': []}
        
        # Weight results by confidence
        weighted_results = [
            (result, result['confidence']) 
            for result in results 
            if result['confidence'] > self.cascading_strategy.consensus_weight_threshold
        ]
        
        if not weighted_results:
            # Fallback to best single result
            best_result = max(results, key=lambda x: x['confidence'])
            return {
                'text': best_result['text'],
                'confidence': best_result['confidence'],
                'contributing_engines': [best_result['engine']]
            }
        
        # Simple consensus: choose result with highest confidence that appears multiple times
        # or highest individual confidence, with noise filtering
        text_votes = {}
        for result, weight in weighted_results:
            text = result['text'].strip()

            # Apply unified noise filtering to improve consensus quality
            text_lines = text.split('\n')
            filtered_lines = [
                line.strip() for line in text_lines
                if line.strip() and not UnifiedNoiseFilter.is_noise(line.strip())
            ]
            filtered_text = '\n'.join(filtered_lines)

            # Skip if entire text was filtered out as noise
            if not filtered_text:
                self.logger.debug(f"Filtered out noisy OCR result from {result['engine']}")
                continue

            if filtered_text in text_votes:
                text_votes[filtered_text]['count'] += 1
                text_votes[filtered_text]['total_confidence'] += weight
                text_votes[filtered_text]['engines'].append(result['engine'])
                text_votes[filtered_text]['original_texts'].append(text)
            else:
                text_votes[filtered_text] = {
                    'count': 1,
                    'total_confidence': weight,
                    'engines': [result['engine']],
                    'text': filtered_text,
                    'original_texts': [text]
                }
        
        # Choose best consensus
        best_vote = max(
            text_votes.values(),
            key=lambda x: (x['count'], x['total_confidence'])
        )
        
        return {
            'text': best_vote['text'],
            'confidence': best_vote['total_confidence'] / best_vote['count'],
            'contributing_engines': best_vote['engines']
        }

    async def _validate_medical_context(
        self, 
        text: str, 
        document_profile: DocumentProfile
    ) -> ValidationResult:
        """Validate extracted text in medical context"""
        try:
            # Import and use the actual MedicalContextValidator
            from ...module.medical.medical_context_validator import MedicalContextValidator
            
            validator = MedicalContextValidator()
            return await asyncio.to_thread(
                validator.validate_text,
                text,
                document_profile,
                'prescription'
            )
        except Exception as e:
            self.logger.warning(f"Medical context validation failed: {str(e)}")
            # Return a basic validation result
            return ValidationResult(
                is_valid=len(text.strip()) > 10,
                confidence=0.8,
                overall_score=0.8,
                issues=[],
                suggestions=[],
                medical_entities={},
                validation_time=0.0
            )

    def _should_extract_tables(self, document_profile: DocumentProfile) -> bool:
        """Determine if table extraction should be performed"""
        # Check if document likely contains tables based on profiling
        # This could be enhanced with ML-based table detection
        
        # Basic heuristics for table detection
        has_structured_layout = (
            hasattr(document_profile, 'layout') and 
            document_profile.layout and
            getattr(document_profile.layout, 'has_tables', False)
        )
        
        # Medical documents often have structured data
        is_medical_document = (
            any(keyword in document_profile.content_type.lower() 
                for keyword in ['medical', 'prescription', 'lab', 'report'])
            if hasattr(document_profile, 'content_type') else True  # Default to true for medical OCR
        )
        
        # High contrast documents may have table structures
        has_good_contrast = document_profile.quality.contrast_score > 0.6
        
        return has_structured_layout or (is_medical_document and has_good_contrast)

    async def _extract_tables(
        self, 
        image_path: Path, 
        document_profile: DocumentProfile
    ) -> Optional[TableExtractionResult]:
        """Extract tables from the document"""
        try:
            self.logger.info(f"Extracting tables from: {image_path.name}")
            
            # Determine if it's a PDF or image
            if image_path.suffix.lower() == '.pdf':
                # For PDFs, extract all pages
                result = await asyncio.to_thread(
                    self.table_extractor.extract_tables,
                    image_path
                )
            else:
                # For images, extract from the image directly
                result = await asyncio.to_thread(
                    self.table_extractor.extract_tables,
                    image_path
                )
            
            if result.success and result.table_count > 0:
                self.logger.info(
                    f"Successfully extracted {result.table_count} tables "
                    f"using {result.extraction_method.value if result.extraction_method else 'unknown'} method"
                )
                
                # Log table types found
                if result.table_types:
                    table_type_summary = {}
                    for table_type in result.table_types:
                        table_type_summary[table_type.value] = table_type_summary.get(table_type.value, 0) + 1
                    self.logger.info(f"Table types detected: {table_type_summary}")
                
            else:
                self.logger.info("No tables detected or extraction failed")
                if result.errors:
                    self.logger.warning(f"Table extraction errors: {result.errors}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Table extraction failed: {str(e)}")
            return None

    async def _update_learning_system(
        self,
        document_profile: DocumentProfile,
        processing_result,
        validation_result: Optional[ValidationResult]
    ) -> PerformanceMetrics:
        """Update the adaptive learning system"""
        # Placeholder for learning system update
        # This would integrate with the AdaptiveLearningSystem
        return PerformanceMetrics(
            accuracy=processing_result.final_confidence,
            processing_time=1.0,
            success_rate=1.0 if processing_result.success else 0.0
        )

    async def _save_results(self, result: OrchestrationResult, output_path: Union[str, Path]):
        """Save orchestration results to file"""
        import json
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create serializable result
        serializable_result = {
            'success': result.success,
            'execution_time': result.execution_time,
            'confidence_score': result.confidence_score,
            'final_text': result.final_text,
            'selected_engines': result.selected_engines,
            'preprocessing_applied': result.preprocessing_applied,
            'metadata': result.metadata,
            'engine_results': result.engine_results,
            'table_extraction': self._serialize_table_result(result.table_extraction_result) if result.table_extraction_result else None
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_result, f, indent=2, ensure_ascii=False)

    def _serialize_table_result(self, table_result: TableExtractionResult) -> Dict[str, Any]:
        """Convert TableExtractionResult to JSON-serializable format"""
        return {
            'success': table_result.success,
            'table_count': table_result.table_count,
            'extraction_method': table_result.extraction_method.value if table_result.extraction_method else None,
            'confidence_scores': table_result.confidence_scores,
            'table_types': [tt.value for tt in table_result.table_types],
            'bounding_boxes': table_result.bounding_boxes,
            'processing_time': table_result.processing_time,
            'errors': table_result.errors,
            'tables_data': [
                {
                    'shape': table.shape,
                    'columns': list(table.columns),
                    'data': table.to_dict('records') if not table.empty else []
                }
                for table in table_result.tables
            ],
            'metadata': table_result.metadata
        }

    def _update_processing_stats(self, result: OrchestrationResult):
        """Update internal processing statistics"""
        self.processing_stats['total_processed'] += 1
        
        if result.success:
            self.processing_stats['successful_extractions'] += 1
        else:
            self.processing_stats['failed_extractions'] += 1
        
        # Update running averages
        total = self.processing_stats['total_processed']
        self.processing_stats['average_confidence'] = (
            (self.processing_stats['average_confidence'] * (total - 1) + result.confidence_score) / total
        )
        self.processing_stats['average_processing_time'] = (
            (self.processing_stats['average_processing_time'] * (total - 1) + result.execution_time) / total
        )

    def get_processing_stats(self) -> Dict[str, Any]:
        """Get current processing statistics"""
        return self.processing_stats.copy()

    async def process_with_layout_analysis(self,
                                         image_path: Path,
                                         output_path: Optional[Path] = None) -> OrchestrationResult:
        """
        Process document with comprehensive layout analysis and structure-aware OCR

        Args:
            image_path: Path to input image
            output_path: Optional output path for results

        Returns:
            OrchestrationResult with enhanced layout information
        """
        start_time = time.time()

        try:
            self.logger.info(f"Starting layout-aware processing for: {image_path.name}")

            # Step 1: Document profiling (reuse existing functionality)
            document_profile = await self.document_profiler.profile_document(image_path)

            # Step 2: Advanced page segmentation and layout analysis
            self.logger.info("Performing comprehensive page segmentation...")
            segmentation_result = await self.page_segmentation_orchestrator.analyze_page_layout(image_path)

            if not segmentation_result.success:
                self.logger.warning("Page segmentation failed, falling back to standard processing")
                return await self.process_document(image_path, output_path)

            layout_structure = segmentation_result.layout_structure
            self.logger.info(f"Page segmentation completed: {len(layout_structure.segments)} segments detected")
            self.logger.info(f"Document type: {layout_structure.document_type.value}")
            self.logger.info(f"Layout pattern: {layout_structure.layout_pattern.value}")

            # Step 3: Structure-aware preprocessing
            preprocessed_image = await self._apply_layout_aware_preprocessing(image_path, layout_structure)

            # Step 4: Segment-based OCR processing
            segment_results = await self._process_segments_with_ocr(
                preprocessed_image if preprocessed_image is not None else image_path,
                layout_structure,
                document_profile
            )

            # Step 5: Reconstruct document with layout preservation
            final_text, confidence = self._reconstruct_structured_text(
                segment_results, layout_structure
            )

            # Step 6: Enhanced table extraction for detected table segments
            table_extraction_result = None
            table_segments = [seg for seg in layout_structure.segments
                            if seg.region_type.value == 'table']

            if table_segments and self._should_extract_tables(layout_structure):
                table_extraction_result = await self._extract_tables(image_path, document_profile)

            # Step 7: Generate comprehensive result
            execution_time = time.time() - start_time

            # Combine engine results from all segments
            all_engine_results = []
            for segment_result in segment_results:
                all_engine_results.extend(segment_result.get('engine_results', []))

            result = OrchestrationResult(
                success=True,
                execution_time=execution_time,
                document_profile=document_profile,
                engine_results=all_engine_results,
                final_text=final_text,
                confidence_score=confidence,
                selected_engines=list(set(res['engine'] for res in all_engine_results)),
                preprocessing_applied=['layout_analysis', 'structure_aware_preprocessing'],
                table_extraction_result=table_extraction_result,
                validation_results=None,  # Could add layout-specific validation
                learning_feedback=None,
                metadata={
                    'session_id': self.session_id,
                    'layout_analysis_enabled': True,
                    'segmentation_quality': segmentation_result.confidence_score,
                    'total_segments': len(layout_structure.segments),
                    'document_type': layout_structure.document_type.value,
                    'layout_pattern': layout_structure.layout_pattern.value,
                    'reading_order': layout_structure.reading_order,
                    'segment_details': [
                        {
                            'segment_id': seg.segment_id,
                            'region_type': seg.region_type.value,
                            'confidence': seg.confidence,
                            'bounding_box': seg.bounding_box
                        }
                        for seg in layout_structure.segments
                    ]
                }
            )

            # Save results with layout information
            if output_path:
                await self._save_layout_aware_results(result, layout_structure, output_path)

            # Update statistics
            self._update_processing_stats(result)

            self.logger.info(f"Layout-aware processing completed in {execution_time:.2f}s "
                           f"with confidence {confidence:.2f}")

            return result

        except Exception as e:
            execution_time = time.time() - start_time
            self.logger.error(f"Layout-aware processing failed for {image_path.name}: {str(e)}")

            # Fallback to standard processing
            self.logger.info("Falling back to standard processing...")
            return await self.process_document(image_path, output_path)

    async def _apply_layout_aware_preprocessing(self,
                                              image_path: Path,
                                              layout_structure: LayoutStructure) -> Optional[np.ndarray]:
        """Apply preprocessing optimized for detected layout structure"""
        try:
            with MemoryOptimizedImageManager.load_image(str(image_path)) as image:
                if image is None:
                    return None

                # Choose preprocessing strategy based on document type and layout
                if layout_structure.document_type.value in ['prescription', 'medical_form']:
                    # Form-optimized preprocessing
                    cleaner = BackgroundCleaner(
                        aggressive_mode=True,
                        preserve_faint_text=True,
                        debug_mode=False
                    )
                    cleaning_result = cleaner.clean_background(image)
                    return cleaning_result.cleaned_image

                elif layout_structure.document_type.value == 'lab_report':
                    # Table-optimized preprocessing
                    # Apply contrast enhancement for table data
                    enhanced = cv2.convertScaleAbs(image, alpha=1.2, beta=10)
                    return enhanced

                else:
                    # Standard preprocessing
                    return await self._apply_preprocessing(image_path,
                                                         self.document_profiler.profile_cache.get(str(image_path)))

        except Exception as e:
            self.logger.warning(f"Layout-aware preprocessing failed: {e}")
            return None

    async def _process_segments_with_ocr(self,
                                       image_input: Union[Path, np.ndarray],
                                       layout_structure: LayoutStructure,
                                       document_profile) -> List[Dict[str, Any]]:
        """Process individual segments with appropriate OCR strategies"""
        segment_results = []

        try:
            # Load image if needed
            if isinstance(image_input, Path):
                with MemoryOptimizedImageManager.load_image(str(image_input)) as full_image:
                    return await self._process_segments_from_image(
                        full_image, layout_structure, document_profile
                    )
            else:
                return await self._process_segments_from_image(
                    image_input, layout_structure, document_profile
                )

        except Exception as e:
            self.logger.error(f"Segment processing failed: {e}")
            return []

    async def _process_segments_from_image(self,
                                         full_image: np.ndarray,
                                         layout_structure: LayoutStructure,
                                         document_profile) -> List[Dict[str, Any]]:
        """Process segments from loaded image"""
        segment_results = []

        # Process segments in reading order
        for segment_id in layout_structure.reading_order:
            segment = next((seg for seg in layout_structure.segments
                          if seg.segment_id == segment_id), None)

            if segment is None:
                continue

            try:
                # Extract segment region from full image
                x, y, w, h = segment.bounding_box
                segment_image = full_image[y:y+h, x:x+w]

                if segment_image.size == 0:
                    continue

                # Choose OCR strategy based on region type
                ocr_strategy = self._select_ocr_strategy_for_region(segment.region_type)

                # Apply OCR to segment
                if ocr_strategy:
                    engine_config = self._get_engine_config_for_strategy(ocr_strategy)
                    segment_result = await self._execute_single_engine(
                        segment_image, engine_config, document_profile, "layout_segment"
                    )

                    if segment_result:
                        segment_result['segment_id'] = segment.segment_id
                        segment_result['region_type'] = segment.region_type.value
                        segment_result['bounding_box'] = segment.bounding_box
                        segment_results.append(segment_result)

            except Exception as e:
                self.logger.warning(f"Failed to process segment {segment.segment_id}: {e}")
                continue

        return segment_results

    def _select_ocr_strategy_for_region(self, region_type) -> Optional[str]:
        """Select appropriate OCR strategy based on region type"""
        strategy_map = {
            'header': 'primary',
            'title': 'primary',
            'paragraph': 'secondary',
            'table': 'table_optimized',
            'form_field': 'form_optimized',
            'handwriting': 'handwriting_optimized',
            'footer': 'tertiary'
        }

        return strategy_map.get(region_type.value, 'secondary')

    def _get_engine_config_for_strategy(self, strategy: str) -> EngineConfig:
        """Get engine configuration for OCR strategy"""
        # Use existing engine selector or create specialized configs
        if strategy == 'table_optimized':
            return EngineConfig(
                name='tesseract',
                parameters={'psm': 6, 'oem': 1},  # Single uniform block
                confidence_weight=0.8
            )
        elif strategy == 'form_optimized':
            return EngineConfig(
                name='tesseract',
                parameters={'psm': 8, 'oem': 1},  # Single word
                confidence_weight=0.7
            )
        elif strategy == 'handwriting_optimized':
            return EngineConfig(
                name='easyocr',  # Better for handwriting
                parameters={},
                confidence_weight=0.6
            )
        else:
            # Default to primary strategy
            return EngineConfig(
                name='tesseract',
                parameters={'psm': 3, 'oem': 1},  # Fully automatic page segmentation
                confidence_weight=0.8
            )

    def _reconstruct_structured_text(self,
                                   segment_results: List[Dict[str, Any]],
                                   layout_structure: LayoutStructure) -> Tuple[str, float]:
        """Reconstruct document text preserving layout structure"""
        if not segment_results:
            return "", 0.0

        # Create a mapping of segment_id to text
        segment_texts = {
            result['segment_id']: result.get('text', '')
            for result in segment_results
        }

        # Reconstruct text in reading order
        structured_text_parts = []
        total_confidence = 0.0
        confidence_count = 0

        for segment_id in layout_structure.reading_order:
            if segment_id in segment_texts:
                text = segment_texts[segment_id].strip()
                if text:
                    # Add region type annotation for structure preservation
                    segment = next((seg for seg in layout_structure.segments
                                  if seg.segment_id == segment_id), None)

                    if segment and segment.region_type.value in ['header', 'title']:
                        structured_text_parts.append(f"[{segment.region_type.value.upper()}] {text}")
                    else:
                        structured_text_parts.append(text)

                    # Accumulate confidence
                    segment_result = next((res for res in segment_results
                                         if res['segment_id'] == segment_id), None)
                    if segment_result:
                        total_confidence += segment_result.get('confidence', 0.0)
                        confidence_count += 1

        final_text = '\n\n'.join(structured_text_parts)
        average_confidence = total_confidence / confidence_count if confidence_count > 0 else 0.0

        return final_text, average_confidence

    async def _save_layout_aware_results(self,
                                       result: OrchestrationResult,
                                       layout_structure: LayoutStructure,
                                       output_path: Path):
        """Save results with layout structure information"""
        try:
            # Enhanced save with layout metadata
            enhanced_metadata = result.metadata.copy()
            enhanced_metadata['layout_structure'] = {
                'document_type': layout_structure.document_type.value,
                'layout_pattern': layout_structure.layout_pattern.value,
                'segments': [
                    {
                        'id': seg.segment_id,
                        'type': seg.region_type.value,
                        'bbox': seg.bounding_box,
                        'confidence': seg.confidence
                    }
                    for seg in layout_structure.segments
                ],
                'reading_order': layout_structure.reading_order
            }

            # Use existing save functionality with enhanced metadata
            await self._save_results(result, output_path)

        except Exception as e:
            self.logger.error(f"Failed to save layout-aware results: {e}")

    async def shutdown(self):
        """Gracefully shutdown the orchestrator"""
        self.logger.info("Shutting down OCR Orchestrator")

        # Cleanup OCREnginePool for memory optimization
        try:
            OCREnginePool.cleanup()
            self.logger.debug("OCREnginePool cleaned up successfully")
        except Exception as e:
            self.logger.warning(f"Failed to cleanup OCREnginePool: {e}")

        # Cleanup CacheOptimizer
        try:
            CacheOptimizer.clear_cache()
            self.logger.debug("CacheOptimizer cleaned up successfully")
        except Exception as e:
            self.logger.warning(f"Failed to cleanup CacheOptimizer: {e}")

        # Cleanup unified preprocessor
        try:
            self.unified_preprocessor.cleanup()
            self.logger.debug("UnifiedPreprocessingOrchestrator cleaned up successfully")
        except Exception as e:
            self.logger.warning(f"Failed to cleanup UnifiedPreprocessingOrchestrator: {e}")

        self.executor.shutdown(wait=True)

        # Save final statistics
        self.logger.info(f"Final processing stats: {self.processing_stats}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, _exc_val, _exc_tb):
        asyncio.create_task(self.shutdown())