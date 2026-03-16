"""
Engine Selector - Intelligent OCR engine selection based on document characteristics.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Any, Optional, Tuple
import numpy as np

from .document_profiler import DocumentProfile, QualityLevel, LayoutType, DocumentType


from ocr_service.core.engines import OCREngineType  # Single source of truth


class SelectionStrategy(Enum):
    """Engine selection strategies."""
    QUALITY_FIRST = "quality_first"
    SPEED_FIRST = "speed_first"
    ACCURACY_FIRST = "accuracy_first"
    BALANCED = "balanced"


@dataclass
class EngineConfig:
    """Configuration for a specific OCR engine."""
    name: str
    parameters: Dict[str, Any]
    confidence_weight: float = 1.0
    timeout: float = 120.0
    enabled: bool = True


@dataclass
class EngineSelectionResult:
    """Result of engine selection process."""
    primary_engines: List[EngineConfig]
    secondary_engines: List[EngineConfig] 
    fallback_engines: List[EngineConfig]
    
    # Legacy compatibility
    primary_engine: Optional[OCREngineType] = None
    secondary_engine: Optional[OCREngineType] = None
    tertiary_engine: Optional[OCREngineType] = None
    
    # Confidence and reasoning
    selection_confidence: float = 0.8  # 0-1
    selection_reasoning: List[str] = None
    
    # Processing parameters
    recommended_preprocessing: List[str] = None
    estimated_processing_time: float = 60.0
    expected_accuracy: float = 0.8
    
    # Configuration
    engine_specific_config: Dict[str, Any] = None
    parallel_processing_enabled: bool = True
    
    # Fallback strategy
    confidence_threshold_primary: float = 0.85
    confidence_threshold_secondary: float = 0.70
    max_processing_time: float = 300.0
    
    def __post_init__(self):
        if self.selection_reasoning is None:
            self.selection_reasoning = []
        if self.recommended_preprocessing is None:
            self.recommended_preprocessing = []
        if self.engine_specific_config is None:
            self.engine_specific_config = {}


class EngineSelector:
    """
    Intelligent OCR engine selector.
    Selects optimal OCR engines based on document characteristics and performance requirements.
    """
    
    def __init__(self, strategy: SelectionStrategy = SelectionStrategy.BALANCED):
        self.logger = logging.getLogger(__name__)
        self.strategy = strategy
        
        # Engine capabilities matrix
        self.engine_capabilities = self._initialize_engine_capabilities()
        
        # Performance profiles (would be learned from historical data)
        self.performance_profiles = self._initialize_performance_profiles()
        
        # Selection rules
        self.selection_rules = self._initialize_selection_rules()
        
        # Configuration templates
        self.config_templates = self._initialize_config_templates()
    
    def select_engines(self, document_profile: DocumentProfile) -> EngineSelectionResult:
        """
        Select optimal OCR engines based on document profile.

        CR-2 Implementation: Fast Path Optimization
        - 80-90% of documents are printed text → Use ONLY Tesseract (fast path)
        - Complex/handwritten → Use multi-engine fallback (slow path)

        Args:
            document_profile: Complete document analysis profile

        Returns:
            EngineSelectionResult with recommended engines and configuration
        """
        try:
            # CR-2: Fast Path Optimization - Check if document qualifies for Tesseract-only processing
            if self._should_use_fast_path(document_profile):
                return self._create_fast_path_result(document_profile)

            # Slow path: Multi-engine selection (original logic)
            # Analyze document requirements
            requirements = self._analyze_requirements(document_profile)
            
            # Score engines based on requirements
            engine_scores = self._score_engines(requirements, document_profile)
            
            # Select primary, secondary, and tertiary engines
            selected_engines = self._select_engine_cascade(engine_scores, requirements)
            
            # Generate configuration
            config = self._generate_engine_configuration(selected_engines, document_profile)
            
            # Determine processing strategy
            processing_strategy = self._determine_processing_strategy(
                selected_engines, document_profile, requirements
            )
            
            # Build selection result
            primary_configs = [EngineConfig(
                name=selected_engines['primary'].value,
                parameters=config.get('primary', {}),
                confidence_weight=1.0,
                timeout=processing_strategy['max_time']
            )]
            secondary_configs = [EngineConfig(
                name=selected_engines['secondary'].value,
                parameters=config.get('secondary', {}),
                confidence_weight=0.8,
                timeout=processing_strategy['max_time']
            )]
            fallback_configs = []
            if selected_engines.get('tertiary'):
                fallback_configs = [EngineConfig(
                    name=selected_engines['tertiary'].value,
                    parameters=config.get('tertiary', {}),
                    confidence_weight=0.6,
                    timeout=processing_strategy['max_time']
                )]
            
            result = EngineSelectionResult(
                primary_engines=primary_configs,
                secondary_engines=secondary_configs,
                fallback_engines=fallback_configs,
                
                primary_engine=selected_engines['primary'],
                secondary_engine=selected_engines['secondary'],
                tertiary_engine=selected_engines.get('tertiary'),
                
                selection_confidence=engine_scores[selected_engines['primary']]['confidence'],
                selection_reasoning=self._generate_selection_reasoning(
                    selected_engines, engine_scores, requirements
                ),
                
                recommended_preprocessing=requirements['preprocessing_needed'],
                estimated_processing_time=engine_scores[selected_engines['primary']]['estimated_time'],
                expected_accuracy=engine_scores[selected_engines['primary']]['expected_accuracy'],
                
                engine_specific_config=config,
                parallel_processing_enabled=processing_strategy['parallel_enabled'],
                
                confidence_threshold_primary=processing_strategy['primary_threshold'],
                confidence_threshold_secondary=processing_strategy['secondary_threshold'],
                max_processing_time=processing_strategy['max_time']
            )
            
            self.logger.info(f"Engine selection completed: {selected_engines['primary'].value} -> {selected_engines['secondary'].value}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"Engine selection failed: {e}")
            return self._get_fallback_selection()
    
    def _analyze_requirements(self, profile: DocumentProfile) -> Dict[str, Any]:
        """Analyze document requirements for OCR processing."""
        requirements = {
            'quality_requirements': self._determine_quality_requirements(profile),
            'language_requirements': self._determine_language_requirements(profile),
            'speed_requirements': self._determine_speed_requirements(profile),
            'accuracy_requirements': self._determine_accuracy_requirements(profile),
            'preprocessing_needed': self._determine_preprocessing_needs(profile),
            'special_features_needed': self._determine_special_features(profile)
        }
        
        return requirements
    
    def _score_engines(self, requirements: Dict[str, Any], 
                      profile: DocumentProfile) -> Dict[OCREngineType, Dict[str, float]]:
        """Score each engine based on requirements and document characteristics."""
        scores = {}
        
        for engine in OCREngineType:
            # PaddleOCR inactive — kept for future use
            # if engine == OCREngineType.PADDLEOCR:
            #     continue  # Skip future engines
                
            capabilities = self.engine_capabilities[engine]
            performance = self.performance_profiles[engine]
            
            # Calculate component scores
            quality_score = self._score_quality_match(capabilities, requirements, profile)
            speed_score = self._score_speed_match(performance, requirements, profile)
            accuracy_score = self._score_accuracy_match(performance, requirements, profile)
            feature_score = self._score_feature_match(capabilities, requirements, profile)
            
            # Apply strategy weighting
            if self.strategy == SelectionStrategy.SPEED_FIRST:
                weights = {'quality': 0.2, 'speed': 0.5, 'accuracy': 0.2, 'features': 0.1}
            elif self.strategy == SelectionStrategy.ACCURACY_FIRST:
                weights = {'quality': 0.2, 'speed': 0.1, 'accuracy': 0.5, 'features': 0.2}
            elif self.strategy == SelectionStrategy.QUALITY_FIRST:
                weights = {'quality': 0.5, 'speed': 0.2, 'accuracy': 0.2, 'features': 0.1}
            else:  # BALANCED
                weights = {'quality': 0.25, 'speed': 0.25, 'accuracy': 0.25, 'features': 0.25}
            
            # Calculate overall score
            overall_score = (
                quality_score * weights['quality'] +
                speed_score * weights['speed'] +
                accuracy_score * weights['accuracy'] +
                feature_score * weights['features']
            )
            
            scores[engine] = {
                'overall': overall_score,
                'quality': quality_score,
                'speed': speed_score,
                'accuracy': accuracy_score,
                'features': feature_score,
                'confidence': min(0.95, overall_score * 0.8 + 0.2),
                'estimated_time': self._estimate_processing_time(engine, profile),
                'expected_accuracy': self._estimate_accuracy(engine, profile, requirements)
            }
        
        return scores
    
    def _select_engine_cascade(self, scores: Dict[OCREngineType, Dict[str, float]],
                              requirements: Dict[str, Any]) -> Dict[str, OCREngineType]:
        """Select primary, secondary, and tertiary engines."""
        # Sort engines by overall score
        sorted_engines = sorted(scores.items(), key=lambda x: x[1]['overall'], reverse=True)
        
        primary = sorted_engines[0][0]
        secondary = sorted_engines[1][0] if len(sorted_engines) > 1 else OCREngineType.TESSERACT
        tertiary = sorted_engines[2][0] if len(sorted_engines) > 2 else None
        
        # Ensure diversity in engine selection (avoid similar engines)
        if primary == secondary:
            # Find a different engine type
            for engine, score in sorted_engines[1:]:
                if engine != primary:
                    secondary = engine
                    break
        
        return {
            'primary': primary,
            'secondary': secondary,
            'tertiary': tertiary
        }
    
    def _generate_engine_configuration(self, selected_engines: Dict[str, OCREngineType],
                                     profile: DocumentProfile) -> Dict[str, Any]:
        """Generate engine-specific configuration."""
        config = {}
        
        for role, engine in selected_engines.items():
            if engine is None:
                continue
                
            base_config = self.config_templates[engine].copy()
            
            # Customize based on document profile
            if engine == OCREngineType.TESSERACT:
                config[role] = self._customize_tesseract_config(base_config, profile)
            elif engine == OCREngineType.EASYOCR:
                config[role] = self._customize_easyocr_config(base_config, profile)
            elif engine == OCREngineType.SURYA:
                config[role] = self._customize_surya_config(base_config, profile)
        
        return config
    
    def _determine_processing_strategy(self, selected_engines: Dict[str, OCREngineType],
                                     profile: DocumentProfile,
                                     requirements: Dict[str, Any]) -> Dict[str, Any]:
        """Determine processing strategy and thresholds."""
        # Base thresholds
        if profile.quality_level == QualityLevel.EXCELLENT:
            primary_threshold = 0.85
            secondary_threshold = 0.70
        elif profile.quality_level == QualityLevel.GOOD:
            primary_threshold = 0.80
            secondary_threshold = 0.65
        elif profile.quality_level == QualityLevel.FAIR:
            primary_threshold = 0.75
            secondary_threshold = 0.60
        else:  # POOR
            primary_threshold = 0.70
            secondary_threshold = 0.55
        
        # Adjust based on document type
        if profile.document_type == DocumentType.PRESCRIPTION:
            # Lower thresholds for critical medical data
            primary_threshold -= 0.05
            secondary_threshold -= 0.05
        
        # Parallel processing decision
        parallel_enabled = (
            profile.image_dimensions[0] * profile.image_dimensions[1] > 2000000 or  # Large images
            profile.layout_type in [LayoutType.TABLE_DOMINANT, LayoutType.MIXED_LAYOUT] or
            profile.handwritten_ratio > 0.3
        )
        
        # Maximum processing time based on strategy
        if self.strategy == SelectionStrategy.SPEED_FIRST:
            max_time = 30.0
        elif self.strategy == SelectionStrategy.ACCURACY_FIRST:
            max_time = 120.0
        else:
            max_time = 60.0
        
        return {
            'primary_threshold': primary_threshold,
            'secondary_threshold': secondary_threshold,
            'parallel_enabled': parallel_enabled,
            'max_time': max_time
        }
    
    def _score_quality_match(self, capabilities: Dict[str, Any],
                           requirements: Dict[str, Any],
                           profile: DocumentProfile) -> float:
        """Score how well engine handles document quality."""
        quality_score = profile.quality_score / 100.0
        
        # Engine-specific quality handling
        if profile.quality_level == QualityLevel.POOR:
            if 'noise_handling' in capabilities and capabilities['noise_handling'] == 'excellent':
                return 0.9
            elif 'noise_handling' in capabilities and capabilities['noise_handling'] == 'good':
                return 0.7
            else:
                return 0.4
        elif profile.quality_level == QualityLevel.FAIR:
            return 0.8 if capabilities.get('preprocessing', False) else 0.6
        else:
            return quality_score
    
    def _score_speed_match(self, performance: Dict[str, Any],
                          requirements: Dict[str, Any],
                          profile: DocumentProfile) -> float:
        """Score engine speed performance."""
        base_speed_score = performance.get('speed_score', 0.7)
        
        # Adjust based on image size
        image_area = profile.image_dimensions[0] * profile.image_dimensions[1]
        if image_area > 5000000:  # Large images
            base_speed_score *= 0.8
        elif image_area < 1000000:  # Small images
            base_speed_score *= 1.2
        
        return min(1.0, base_speed_score)
    
    def _score_accuracy_match(self, performance: Dict[str, Any],
                             requirements: Dict[str, Any],
                             profile: DocumentProfile) -> float:
        """Score engine accuracy performance."""
        base_accuracy = performance.get('accuracy_score', 0.8)
        
        # Adjust based on content type
        if profile.handwritten_ratio > 0.6:
            # Handwriting-heavy documents
            handwriting_bonus = performance.get('handwriting_accuracy', 0.0)
            base_accuracy += handwriting_bonus
        
        if len(profile.detected_scripts) > 1:
            # Multi-language documents
            multilingual_bonus = performance.get('multilingual_accuracy', 0.0)
            base_accuracy += multilingual_bonus
        
        return min(1.0, base_accuracy)
    
    def _score_feature_match(self, capabilities: Dict[str, Any],
                           requirements: Dict[str, Any],
                           profile: DocumentProfile) -> float:
        """Score engine feature match."""
        feature_score = 0.7  # Base score
        
        needed_features = requirements['special_features_needed']
        
        for feature in needed_features:
            if feature in capabilities['special_features']:
                feature_score += 0.1
        
        return min(1.0, feature_score)
    
    def _estimate_processing_time(self, engine: OCREngineType, profile: DocumentProfile) -> float:
        """Estimate processing time for engine on this document."""
        base_times = {
            OCREngineType.TESSERACT: 10.0,
            OCREngineType.EASYOCR: 25.0,
            OCREngineType.SURYA: 45.0
        }
        
        base_time = base_times.get(engine, 30.0)
        
        # Adjust based on image characteristics
        image_area = profile.image_dimensions[0] * profile.image_dimensions[1]
        size_multiplier = max(0.5, min(3.0, image_area / 2000000))
        
        quality_multiplier = 1.0
        if profile.quality_level == QualityLevel.POOR:
            quality_multiplier = 1.5
        elif profile.quality_level == QualityLevel.FAIR:
            quality_multiplier = 1.2
        
        return base_time * size_multiplier * quality_multiplier
    
    def _estimate_accuracy(self, engine: OCREngineType, profile: DocumentProfile,
                          requirements: Dict[str, Any]) -> float:
        """Estimate expected accuracy for engine on this document."""
        base_accuracies = {
            OCREngineType.TESSERACT: 0.90,
            OCREngineType.EASYOCR: 0.85,
            OCREngineType.SURYA: 0.92
        }
        
        base_accuracy = base_accuracies.get(engine, 0.80)
        
        # Adjust based on document characteristics
        if profile.quality_level == QualityLevel.POOR:
            base_accuracy -= 0.15
        elif profile.quality_level == QualityLevel.FAIR:
            base_accuracy -= 0.08
        
        if profile.handwritten_ratio > 0.5 and engine != OCREngineType.SURYA:
            base_accuracy -= 0.20
        
        return max(0.3, base_accuracy)
    
    def _generate_selection_reasoning(self, selected_engines: Dict[str, OCREngineType],
                                    engine_scores: Dict[OCREngineType, Dict[str, float]],
                                    requirements: Dict[str, Any]) -> List[str]:
        """Generate human-readable reasoning for engine selection."""
        reasoning = []
        
        primary = selected_engines['primary']
        primary_score = engine_scores[primary]
        
        reasoning.append(f"Selected {primary.value} as primary engine (score: {primary_score['overall']:.3f})")
        
        if primary_score['quality'] > 0.8:
            reasoning.append("High quality match for document characteristics")
        
        if primary_score['speed'] > 0.8:
            reasoning.append("Optimal speed performance expected")
        
        if primary_score['accuracy'] > 0.8:
            reasoning.append("High accuracy expected for this document type")
        
        if len(requirements['special_features_needed']) > 0:
            reasoning.append(f"Special features needed: {', '.join(requirements['special_features_needed'])}")
        
        return reasoning
    
    def _get_fallback_selection(self) -> EngineSelectionResult:
        """Get safe fallback engine selection."""
        primary_configs = [EngineConfig(
            name=OCREngineType.TESSERACT.value,
            parameters={},
            confidence_weight=1.0,
            timeout=60.0
        )]
        secondary_configs = [EngineConfig(
            name=OCREngineType.EASYOCR.value,
            parameters={},
            confidence_weight=0.8,
            timeout=60.0
        )]
        
        return EngineSelectionResult(
            primary_engines=primary_configs,
            secondary_engines=secondary_configs,
            fallback_engines=[],
            
            primary_engine=OCREngineType.TESSERACT,
            secondary_engine=OCREngineType.EASYOCR,
            tertiary_engine=None,
            
            selection_confidence=0.5,
            selection_reasoning=["Fallback selection due to analysis failure"],
            
            recommended_preprocessing=["denoise", "enhance_contrast"],
            estimated_processing_time=30.0,
            expected_accuracy=0.75,
            
            engine_specific_config={},
            parallel_processing_enabled=False,
            
            confidence_threshold_primary=0.75,
            confidence_threshold_secondary=0.60,
            max_processing_time=60.0
        )
    
    def _determine_quality_requirements(self, profile: DocumentProfile) -> Dict[str, Any]:
        """Determine quality-related requirements."""
        return {
            'quality_level': profile.quality_level,
            'noise_handling_needed': profile.noise_level > 30,
            'contrast_enhancement_needed': profile.contrast_ratio < 50,
            'sharpening_needed': profile.sharpness_score < 50
        }
    
    def _determine_language_requirements(self, profile: DocumentProfile) -> Dict[str, Any]:
        """Determine language-related requirements."""
        return {
            'scripts': profile.detected_scripts,
            'complexity': profile.language_complexity,
            'confidence': profile.script_confidence
        }
    
    def _determine_speed_requirements(self, profile: DocumentProfile) -> Dict[str, Any]:
        """Determine speed requirements based on strategy."""
        if self.strategy == SelectionStrategy.SPEED_FIRST:
            return {'max_time': 20.0, 'priority': 'high'}
        elif self.strategy == SelectionStrategy.ACCURACY_FIRST:
            return {'max_time': 120.0, 'priority': 'low'}
        else:
            return {'max_time': 60.0, 'priority': 'medium'}
    
    def _determine_accuracy_requirements(self, profile: DocumentProfile) -> Dict[str, Any]:
        """Determine accuracy requirements."""
        if profile.document_type == DocumentType.PRESCRIPTION:
            return {'min_accuracy': 0.95, 'critical_fields': ['medications', 'dosages']}
        else:
            return {'min_accuracy': 0.90, 'critical_fields': []}
    
    def _determine_preprocessing_needs(self, profile: DocumentProfile) -> List[str]:
        """Determine preprocessing requirements."""
        needs = []
        
        if profile.quality_score < 70:
            needs.extend(["denoise", "enhance_contrast"])
        
        if profile.needs_deskewing:
            needs.append("deskew")
        
        if profile.is_rotated:
            needs.append("rotation_correction")
        
        if profile.perspective_correction_needed:
            needs.append("perspective_correction")
        
        return needs
    
    def _determine_special_features(self, profile: DocumentProfile) -> List[str]:
        """Determine special features needed."""
        features = []
        
        if profile.layout_type == LayoutType.TABLE_DOMINANT:
            features.append("table_detection")
        
        if profile.has_signatures:
            features.append("signature_detection")
        
        if len(profile.detected_scripts) > 1:
            features.append("multilingual_support")
        
        if profile.handwritten_ratio > 0.3:
            features.append("handwriting_support")
        
        return features
    
    def _customize_tesseract_config(self, base_config: Dict[str, Any],
                                   profile: DocumentProfile) -> Dict[str, Any]:
        """Customize Tesseract configuration for document."""
        config = base_config.copy()
        
        # PSM selection based on layout
        if profile.layout_type == LayoutType.STRUCTURED_FORM:
            config['psm'] = 6
        elif profile.layout_type == LayoutType.TABLE_DOMINANT:
            config['psm'] = 6
        else:
            config['psm'] = 3
        
        # Language selection - map script names to Tesseract language codes
        script_to_tesseract = {
            'latin': 'eng',
            'devanagari': 'hin',  # Hindi
            'arabic': 'ara',
            'tamil': 'tam'
        }
        
        if len(profile.detected_scripts) > 1:
            # Map each script to tesseract language code
            tesseract_langs = [script_to_tesseract.get(script, 'eng') for script in profile.detected_scripts]
            config['language'] = '+'.join(tesseract_langs)
        else:
            script = profile.detected_scripts[0] if profile.detected_scripts else 'latin'
            config['language'] = script_to_tesseract.get(script, 'eng')
        
        return config
    
    def _customize_easyocr_config(self, base_config: Dict[str, Any],
                                 profile: DocumentProfile) -> Dict[str, Any]:
        """Customize EasyOCR configuration for document."""
        config = base_config.copy()
        
        # Language list
        config['lang_list'] = profile.detected_scripts if profile.detected_scripts else ['en']
        
        # GPU usage based on processing requirements
        config['gpu'] = profile.handwritten_ratio > 0.5 or profile.quality_score < 50
        
        return config
    
    def _customize_surya_config(self, base_config: Dict[str, Any],
                               profile: DocumentProfile) -> Dict[str, Any]:
        """Customize Surya configuration for document."""
        config = base_config.copy()

        # Processing mode
        if profile.has_signatures:
            config['processing_mode'] = 'signature'
        elif profile.document_type == DocumentType.PRESCRIPTION:
            config['processing_mode'] = 'prescription'
        else:
            config['processing_mode'] = 'mixed'

        return config

    def _should_use_fast_path(self, profile: DocumentProfile) -> bool:
        """
        CR-2: Determine if document qualifies for fast path (Surya-only).

        Fast path criteria (80-90% of documents):
        - Printed text (low handwriting ratio)
        - Good quality
        - Single language (Latin script)
        - No complex layout features

        Returns True if document can use fast path.
        """
        # Check handwriting ratio - printed text only
        if hasattr(profile, 'handwritten_ratio') and profile.handwritten_ratio > 0.2:
            self.logger.debug(f"Fast path rejected: handwriting_ratio={profile.handwritten_ratio}")
            return False

        # Check quality - good quality preferred
        if hasattr(profile, 'quality_score') and profile.quality_score < 50:
            self.logger.debug(f"Fast path rejected: quality_score={profile.quality_score}")
            return False

        # Check scripts - single Latin script preferred
        if hasattr(profile, 'detected_scripts'):
            if len(profile.detected_scripts) > 1 or (len(profile.detected_scripts) == 1 and profile.detected_scripts[0] != 'latin'):
                self.logger.debug(f"Fast path rejected: detected_scripts={profile.detected_scripts}")
                return False

        # Check layout - avoid complex layouts
        if hasattr(profile, 'layout_type') and profile.layout_type in [LayoutType.TABLE_DOMINANT, LayoutType.MIXED_LAYOUT]:
            self.logger.debug(f"Fast path rejected: layout_type={profile.layout_type}")
            return False

        # Check signatures - avoid if signatures present
        if hasattr(profile, 'has_signatures') and profile.has_signatures:
            self.logger.debug(f"Fast path rejected: has_signatures={profile.has_signatures}")
            return False

        # All criteria met - use fast path!
        self.logger.info("Fast path selected: Document qualifies for Surya-only processing")
        return True

    def _create_fast_path_result(self, profile: DocumentProfile) -> EngineSelectionResult:
        """
        CR-2: Create fast path result using ONLY Surya (primary engine).

        This bypasses multi-engine parallel execution for 80-90% of documents.
        Surya is the primary engine per project requirements.
        """
        # Create Surya-only engine config
        surya_config = self.config_templates.get(OCREngineType.SURYA, {}).copy()
        primary_engine = EngineConfig(
            name=OCREngineType.SURYA.value,
            parameters=surya_config,
            confidence_weight=1.0,
            timeout=60.0,  # Surya needs more time than Tesseract for model inference
            enabled=True
        )

        # Create result with ONLY primary engine (no secondary/fallback)
        result = EngineSelectionResult(
            primary_engines=[primary_engine],
            secondary_engines=[],  # Empty - no fallback needed for fast path
            fallback_engines=[],   # Empty - no fallback needed for fast path

            # Legacy compatibility
            primary_engine=OCREngineType.SURYA,
            secondary_engine=None,  # No secondary engine
            tertiary_engine=None,   # No tertiary engine

            # Confidence and reasoning
            selection_confidence=0.95,  # High confidence for Surya on simple docs
            selection_reasoning=[
                "Fast path selected: Printed text, good quality, simple layout",
                "Using Surya-only (primary engine) for optimal accuracy",
                "Criteria: handwriting<20%, quality>50, single Latin script"
            ],

            # Processing parameters
            recommended_preprocessing=['white_border', 'noise_reduction'],  # Minimal preprocessing
            estimated_processing_time=60.0,  # Surya model inference time
            expected_accuracy=0.95,  # High accuracy with Surya

            # Configuration
            engine_specific_config={'surya': surya_config},
            parallel_processing_enabled=False,  # NO parallel processing - fast path!

            # Fallback strategy (relaxed for fast path)
            confidence_threshold_primary=0.80,  # Lower threshold since no fallback
            confidence_threshold_secondary=0.70,
            max_processing_time=60.0  # Surya timeout
        )

        self.logger.info(f"Fast path result created: Surya-only, parallel=False")
        return result

    def _initialize_engine_capabilities(self) -> Dict[OCREngineType, Dict[str, Any]]:
        """Initialize engine capability matrix."""
        return {
            OCREngineType.TESSERACT: {
                'languages': ['eng'],  # Only use available language
                'handwriting_support': 'limited',
                'noise_handling': 'good',
                'preprocessing': True,
                'speed': 'fast',
                'special_features': ['psm_modes', 'language_combinations', 'whitelist_blacklist']
            },
            OCREngineType.EASYOCR: {
                'languages': ['latin', 'devanagari', 'tamil', 'chinese', 'japanese', 'korean'],
                'handwriting_support': 'moderate',
                'noise_handling': 'excellent',
                'preprocessing': False,
                'speed': 'medium',
                'special_features': ['multilingual', 'rotation_handling', 'gpu_acceleration']
            },
            OCREngineType.SURYA: {
                'languages': ['latin'],
                'handwriting_support': 'excellent',
                'noise_handling': 'excellent',
                'preprocessing': False,
                'speed': 'slow',
                'special_features': ['transformer_based', 'medical_handwriting', 'signature_detection']
            }
        }
    
    def _initialize_performance_profiles(self) -> Dict[OCREngineType, Dict[str, float]]:
        """Initialize performance profiles (would be learned from historical data)."""
        return {
            OCREngineType.TESSERACT: {
                'speed_score': 0.9,
                'accuracy_score': 0.85,
                'handwriting_accuracy': -0.2,
                'multilingual_accuracy': 0.1
            },
            OCREngineType.EASYOCR: {
                'speed_score': 0.6,
                'accuracy_score': 0.8,
                'handwriting_accuracy': 0.1,
                'multilingual_accuracy': 0.2
            },
            OCREngineType.SURYA: {
                'speed_score': 0.3,
                'accuracy_score': 0.9,
                'handwriting_accuracy': 0.3,
                'multilingual_accuracy': 0.0
            }
        }
    
    def _initialize_selection_rules(self) -> Dict[str, Any]:
        """Initialize engine selection rules."""
        return {
            'handwriting_threshold': 0.6,
            'quality_threshold': 0.5,
            'multilingual_threshold': 2,
            'size_threshold': 5000000
        }
    
    def _initialize_config_templates(self) -> Dict[OCREngineType, Dict[str, Any]]:
        """Initialize configuration templates for each engine."""
        return {
            OCREngineType.TESSERACT: {
                'oem': 1,
                'psm': 6,
                'language': 'eng',
                'config_options': {}
            },
            OCREngineType.EASYOCR: {
                'lang_list': ['en'],
                'gpu': False,
                'model_storage_directory': None,
                'download_enabled': True
            },
            OCREngineType.SURYA: {
                'device': 'cpu',
                'processing_mode': 'mixed'
            }
        }