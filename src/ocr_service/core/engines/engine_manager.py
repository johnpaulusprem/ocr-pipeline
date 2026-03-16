#!/usr/bin/env python3
"""
OCR Engine Manager

Centralized management of multiple OCR engines with automatic fallback,
performance optimization, and healthcare-specific configurations.
"""

import logging
import time
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


from . import OCREngineType  # Single source of truth


@dataclass
class OCRResult:
    """OCR processing result with metadata"""
    text: str
    confidence: float
    processing_time: float
    engine_used: str
    word_confidences: List[float]
    bounding_boxes: List[Dict[str, Any]]
    preprocessing_applied: List[str]
    error_message: Optional[str] = None


class OCREngine(ABC):
    """Abstract base class for OCR engines"""
    
    def __init__(self, engine_type: OCREngineType, config: Dict[str, Any] = None):
        self.engine_type = engine_type
        self.config = config or {}
        self.is_initialized = False
        self._setup_logging()
    
    def _setup_logging(self):
        """Setup engine-specific logging"""
        self.logger = logging.getLogger(f"{__name__}.{self.engine_type.value}")
    
    @abstractmethod
    def initialize(self) -> bool:
        """Initialize the OCR engine"""
        pass
    
    @abstractmethod
    def process_image(self, image: Union[str, Path, Image.Image, np.ndarray]) -> 'OCRResult':
        """Process image and extract text.

        Args:
            image: Input image as file path, PIL Image, or numpy array.
        """
        pass
    
    @abstractmethod
    def cleanup(self):
        """Cleanup engine resources"""
        pass
    
    def is_available(self) -> bool:
        """Check if engine is available and ready"""
        return self.is_initialized
    
    def get_engine_info(self) -> Dict[str, Any]:
        """Get engine information and capabilities"""
        return {
            "engine_type": self.engine_type.value,
            "is_initialized": self.is_initialized,
            "config": self.config
        }


class OCREngineManager:
    """Manages multiple OCR engines with intelligent routing and fallback"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.engines: Dict[OCREngineType, OCREngine] = {}
        self.engine_performance: Dict[OCREngineType, Dict[str, float]] = {}
        self.fallback_order = [
            OCREngineType.SURYA,
            OCREngineType.TESSERACT,
            OCREngineType.EASYOCR,
        ]
        self.default_engine = OCREngineType.SURYA
        self.logger = logging.getLogger(__name__)
        
        # Performance tracking
        self.processing_stats = {
            engine: {
                "total_processed": 0,
                "total_time": 0.0,
                "average_confidence": 0.0,
                "error_count": 0
            }
            for engine in OCREngineType
        }
    
    def register_engine(self, engine: OCREngine) -> bool:
        """Register an OCR engine"""
        try:
            if engine.initialize():
                self.engines[engine.engine_type] = engine
                self.engine_performance[engine.engine_type] = {
                    "avg_processing_time": 0.0,
                    "avg_confidence": 0.0,
                    "success_rate": 0.0
                }
                self.logger.info(f"Successfully registered {engine.engine_type.value} engine")
                return True
            else:
                self.logger.error(f"Failed to initialize {engine.engine_type.value} engine")
                return False
        except Exception as e:
            self.logger.error(f"Error registering {engine.engine_type.value} engine: {e}")
            return False
    
    def get_available_engines(self) -> List[OCREngineType]:
        """Get list of available and initialized engines"""
        return [
            engine_type for engine_type, engine in self.engines.items()
            if engine.is_available()
        ]
    
    def select_optimal_engine(self, document_type: str = "general") -> Optional[OCREngineType]:
        """Select optimal engine based on document type and performance"""
        available_engines = self.get_available_engines()
        
        if not available_engines:
            self.logger.error("No OCR engines available")
            return None
        
        # Healthcare-specific engine selection
        if document_type == "prescription":
            # Tesseract generally better for printed prescriptions
            if OCREngineType.TESSERACT in available_engines:
                return OCREngineType.TESSERACT
        elif document_type == "handwritten":
            # EasyOCR better for handwritten text
            if OCREngineType.EASYOCR in available_engines:
                return OCREngineType.EASYOCR
        # PaddleOCR inactive — kept for future use
        # elif document_type == "lab_report":
        #     # PaddleOCR good for complex layouts
        #     if OCREngineType.PADDLEOCR in available_engines:
        #         return OCREngineType.PADDLEOCR
        
        # Fallback to performance-based selection
        best_engine = None
        best_score = 0.0
        
        for engine_type in available_engines:
            perf = self.engine_performance.get(engine_type, {})
            # Score based on confidence and processing speed
            confidence_score = perf.get("avg_confidence", 0.0)
            speed_score = 1.0 / max(perf.get("avg_processing_time", 1.0), 0.1)
            success_rate = perf.get("success_rate", 0.0)
            
            combined_score = (confidence_score * 0.5 + 
                            speed_score * 0.3 + 
                            success_rate * 0.2)
            
            if combined_score > best_score:
                best_score = combined_score
                best_engine = engine_type
        
        return best_engine or available_engines[0]
    
    def process_with_fallback(self, 
                            image: Union[str, Path, Image.Image],
                            document_type: str = "general",
                            max_attempts: int = 3) -> OCRResult:
        """Process image with automatic fallback to other engines"""
        
        # Select optimal engine
        primary_engine = self.select_optimal_engine(document_type)
        if not primary_engine:
            return OCRResult(
                text="", confidence=0.0, processing_time=0.0,
                engine_used="none", word_confidences=[], bounding_boxes=[],
                preprocessing_applied=[], error_message="No engines available"
            )
        
        # Try engines in order of preference
        engines_to_try = [primary_engine]
        for engine_type in self.fallback_order:
            if engine_type != primary_engine and engine_type in self.engines:
                engines_to_try.append(engine_type)
        
        last_error = None
        
        for attempt, engine_type in enumerate(engines_to_try[:max_attempts]):
            try:
                engine = self.engines[engine_type]
                if not engine.is_available():
                    continue
                
                self.logger.info(f"Attempting OCR with {engine_type.value} (attempt {attempt + 1})")
                
                start_time = time.time()
                result = engine.process_image(image)
                
                # Update performance statistics
                self._update_performance_stats(engine_type, result)
                
                # Check if result is acceptable
                if self._is_result_acceptable(result):
                    self.logger.info(f"Successfully processed with {engine_type.value}")
                    return result
                else:
                    self.logger.warning(f"Low quality result from {engine_type.value}")
                    last_error = f"Low confidence result: {result.confidence}"
                    
            except Exception as e:
                self.logger.error(f"Error with {engine_type.value}: {e}")
                last_error = str(e)
                self._update_error_stats(engine_type)
                continue
        
        # All engines failed
        return OCRResult(
            text="", confidence=0.0, processing_time=0.0,
            engine_used="failed", word_confidences=[], bounding_boxes=[],
            preprocessing_applied=[], error_message=last_error or "All engines failed"
        )
    
    def process_batch(self, 
                     images: List[Union[str, Path, Image.Image]],
                     document_type: str = "general") -> List[OCRResult]:
        """Process multiple images efficiently"""
        results = []
        
        for i, image in enumerate(images):
            self.logger.info(f"Processing image {i + 1}/{len(images)}")
            result = self.process_with_fallback(image, document_type)
            results.append(result)
        
        return results
    
    def _is_result_acceptable(self, result: OCRResult) -> bool:
        """Check if OCR result meets quality thresholds"""
        min_confidence = self.config.get("min_confidence", 0.70)
        min_text_length = self.config.get("min_text_length", 5)
        
        return (result.confidence >= min_confidence and 
                len(result.text.strip()) >= min_text_length and
                result.error_message is None)
    
    def _update_performance_stats(self, engine_type: OCREngineType, result: OCRResult):
        """Update engine performance statistics"""
        stats = self.processing_stats[engine_type]
        stats["total_processed"] += 1
        stats["total_time"] += result.processing_time
        
        # Update averages
        total = stats["total_processed"]
        stats["average_confidence"] = (
            (stats["average_confidence"] * (total - 1) + result.confidence) / total
        )
        
        # Update engine performance for selection
        perf = self.engine_performance[engine_type]
        perf["avg_processing_time"] = stats["total_time"] / total
        perf["avg_confidence"] = stats["average_confidence"]
        perf["success_rate"] = (total - stats["error_count"]) / total
    
    def _update_error_stats(self, engine_type: OCREngineType):
        """Update error statistics for engine"""
        self.processing_stats[engine_type]["error_count"] += 1
    
    def get_performance_report(self) -> Dict[str, Any]:
        """Get comprehensive performance report"""
        report = {
            "available_engines": [e.value for e in self.get_available_engines()],
            "processing_stats": self.processing_stats,
            "engine_performance": self.engine_performance,
            "fallback_order": [e.value for e in self.fallback_order]
        }
        return report
    
    def set_fallback_order(self, order: List[OCREngineType]):
        """Set custom fallback order for engines"""
        self.fallback_order = order
        self.logger.info(f"Updated fallback order: {[e.value for e in order]}")
    
    def cleanup_all_engines(self):
        """Cleanup all registered engines"""
        for engine in self.engines.values():
            try:
                engine.cleanup()
            except Exception as e:
                self.logger.error(f"Error cleaning up engine: {e}")
        
        self.engines.clear()
        self.logger.info("All engines cleaned up")


# Global engine manager instance
_engine_manager: Optional[OCREngineManager] = None


def get_engine_manager() -> OCREngineManager:
    """Get or create global engine manager instance"""
    global _engine_manager
    if _engine_manager is None:
        _engine_manager = OCREngineManager()
    return _engine_manager


def initialize_engines(config: Dict[str, Any] = None) -> bool:
    """Initialize all available OCR engines"""
    manager = get_engine_manager()
    
    # Import and register engines (Surya primary, Tesseract fallback, EasyOCR tertiary)
    success_count = 0

    try:
        from .surya_engine import SuryaEngine
        surya = SuryaEngine(config.get("surya", {}) if config else {})
        if manager.register_engine(surya):
            success_count += 1
    except ImportError as e:
        logger.warning(f"Surya engine not available: {e}")

    try:
        from .tesseract_engine import TesseractEngine
        tesseract = TesseractEngine(config.get("tesseract", {}) if config else {})
        if manager.register_engine(tesseract):
            success_count += 1
    except ImportError as e:
        logger.warning(f"Tesseract engine not available: {e}")

    try:
        from .easyocr_engine import EasyOCREngine
        easyocr = EasyOCREngine(config.get("easyocr", {}) if config else {})
        if manager.register_engine(easyocr):
            success_count += 1
    except ImportError as e:
        logger.warning(f"EasyOCR engine not available: {e}")
    
    logger.info(f"Initialized {success_count} OCR engines")
    return success_count > 0


if __name__ == "__main__":
    # Example usage
    import sys
    
    # Initialize engines
    if not initialize_engines():
        print("No OCR engines available")
        sys.exit(1)
    
    manager = get_engine_manager()
    
    # Show available engines
    available = manager.get_available_engines()
    print(f"Available engines: {[e.value for e in available]}")
    
    # Performance report
    report = manager.get_performance_report()
    print("Performance Report:", report)