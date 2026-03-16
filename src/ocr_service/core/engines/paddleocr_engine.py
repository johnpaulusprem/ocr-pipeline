# NOTE: PaddleOCR engine is currently INACTIVE in the routing pipeline.
# Code is retained for potential future reactivation.
# The import guard (HAS_PADDLEOCR) prevents any PaddleOCR loading unless
# the paddleocr package is explicitly installed. No code changes needed to
# keep this inactive — it is safe as-is.

"""
PaddleOCR Engine for Complex Layouts and Multi-language Support.
Provides advanced OCR capabilities for healthcare documents with CJK/Indic script support.
"""

import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import cv2

try:
    from paddleocr import PaddleOCR
    HAS_PADDLEOCR = True
except ImportError:
    HAS_PADDLEOCR = False

class PaddleLanguage(Enum):
    """Supported languages for PaddleOCR."""
    ENGLISH = "en"
    CHINESE_SIMPLIFIED = "ch"
    CHINESE_TRADITIONAL = "chinese_cht"
    JAPANESE = "japan"
    KOREAN = "korean"
    HINDI = "hi"
    ARABIC = "ar"
    DEVANAGARI = "devanagari"
    FRENCH = "fr"
    GERMAN = "german"
    SPANISH = "es"
    PORTUGUESE = "pt"
    RUSSIAN = "ru"
    MULTILINGUAL = "latin"

class LayoutMode(Enum):
    """PaddleOCR layout analysis modes."""
    DISABLED = "disabled"
    ENABLED = "enabled"
    STRUCTURE_ONLY = "structure_only"

class DetectionMode(Enum):
    """Text detection modes."""
    STANDARD = "standard"
    LIGHTWEIGHT = "lightweight" 
    SERVER = "server"

@dataclass
class PaddleOCRConfig:
    """PaddleOCR configuration parameters."""
    language: PaddleLanguage = PaddleLanguage.ENGLISH
    use_angle_cls: bool = True
    use_gpu: bool = False
    det_model_dir: Optional[str] = None
    rec_model_dir: Optional[str] = None
    cls_model_dir: Optional[str] = None
    layout_model_dir: Optional[str] = None
    det_algorithm: str = "DB"
    rec_algorithm: str = "SVTR_LCNet"
    cls_algorithm: str = "PaddleClas"
    det_limit_side_len: float = 960
    det_limit_type: str = "max"
    rec_image_shape: str = "3, 48, 320"
    rec_batch_num: int = 6
    max_text_length: int = 25
    use_space_char: bool = True
    drop_score: float = 0.5
    use_dilation: bool = False
    layout_analysis: LayoutMode = LayoutMode.DISABLED
    custom_config: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.custom_config is None:
            self.custom_config = {}

@dataclass
class PaddleDetectedText:
    """Text detected by PaddleOCR."""
    text: str
    confidence: float
    bbox: List[List[int]]  # 4-point polygon
    rect_bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    angle: Optional[float] = None
    
    def __post_init__(self):
        if self.bbox and not self.rect_bbox:
            # Convert polygon to rectangle
            points = np.array(self.bbox)
            x_coords = points[:, 0]
            y_coords = points[:, 1]
            self.rect_bbox = (
                int(np.min(x_coords)),
                int(np.min(y_coords)),
                int(np.max(x_coords)),
                int(np.max(y_coords))
            )

@dataclass
class PaddleOCRResult:
    """Result from PaddleOCR recognition."""
    detected_texts: List[PaddleDetectedText]
    full_text: str
    processing_time: float
    config_used: PaddleOCRConfig
    layout_info: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

class PaddleOCREngine:
    """Advanced PaddleOCR engine with medical document optimizations."""
    
    def __init__(self, config: Optional[PaddleOCRConfig] = None):
        self.logger = logging.getLogger(__name__)
        self.config = config or PaddleOCRConfig()
        self.ocr_engine = None
        
        # Language-specific optimizations
        self.language_optimizations = self._initialize_language_optimizations()
        
        # Medical document patterns for different languages
        self.medical_patterns = self._initialize_medical_patterns()
        
        # Initialize PaddleOCR engine
        self._initialize_engine()
    
    def _initialize_engine(self):
        """Initialize PaddleOCR engine with configuration."""
        if not HAS_PADDLEOCR:
            self.logger.error("PaddleOCR not available")
            return
        
        try:
            # Build PaddleOCR parameters
            ocr_params = {
                'use_angle_cls': self.config.use_angle_cls,
                'lang': self.config.language.value,
                'use_gpu': self.config.use_gpu,
                'show_log': False,
                'det_limit_side_len': self.config.det_limit_side_len,
                'det_limit_type': self.config.det_limit_type,
                'rec_image_shape': self.config.rec_image_shape,
                'rec_batch_num': self.config.rec_batch_num,
                'max_text_length': self.config.max_text_length,
                'use_space_char': self.config.use_space_char,
                'drop_score': self.config.drop_score,
                'use_dilation': self.config.use_dilation
            }
            
            # Add custom model directories if specified
            if self.config.det_model_dir:
                ocr_params['det_model_dir'] = self.config.det_model_dir
            if self.config.rec_model_dir:
                ocr_params['rec_model_dir'] = self.config.rec_model_dir
            if self.config.cls_model_dir:
                ocr_params['cls_model_dir'] = self.config.cls_model_dir
            
            # Initialize engine
            self.ocr_engine = PaddleOCR(**ocr_params)
            
            self.logger.info(f"PaddleOCR engine initialized for language: {self.config.language.value}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize PaddleOCR: {e}")
            self.ocr_engine = None
    
    def _initialize_language_optimizations(self) -> Dict[PaddleLanguage, Dict[str, Any]]:
        """Initialize language-specific optimizations."""
        return {
            PaddleLanguage.ENGLISH: {
                'rec_image_shape': "3, 48, 320",
                'max_text_length': 25,
                'medical_terms_weight': 1.2
            },
            PaddleLanguage.CHINESE_SIMPLIFIED: {
                'rec_image_shape': "3, 48, 320",
                'max_text_length': 40,
                'medical_terms_weight': 1.1
            },
            PaddleLanguage.CHINESE_TRADITIONAL: {
                'rec_image_shape': "3, 48, 320", 
                'max_text_length': 40,
                'medical_terms_weight': 1.1
            },
            PaddleLanguage.JAPANESE: {
                'rec_image_shape': "3, 48, 320",
                'max_text_length': 35,
                'medical_terms_weight': 1.1
            },
            PaddleLanguage.KOREAN: {
                'rec_image_shape': "3, 48, 320",
                'max_text_length': 30,
                'medical_terms_weight': 1.1
            },
            PaddleLanguage.HINDI: {
                'rec_image_shape': "3, 48, 320",
                'max_text_length': 35,
                'medical_terms_weight': 1.0
            },
            PaddleLanguage.ARABIC: {
                'rec_image_shape': "3, 48, 320",
                'max_text_length': 30,
                'medical_terms_weight': 1.0,
                'rtl_text': True
            }
        }
    
    def _initialize_medical_patterns(self) -> Dict[PaddleLanguage, Dict[str, List[str]]]:
        """Initialize medical patterns for different languages."""
        return {
            PaddleLanguage.ENGLISH: {
                'patient_identifiers': ['patient', 'name', 'id', 'mrn', 'medical record'],
                'dates': ['date', 'birth', 'admission', 'discharge', 'visit'],
                'measurements': ['mg', 'ml', 'kg', 'cm', 'mmhg', 'bpm'],
                'medical_terms': ['diagnosis', 'treatment', 'medication', 'prescription']
            },
            PaddleLanguage.CHINESE_SIMPLIFIED: {
                'patient_identifiers': ['患者', '姓名', '病历号', '医疗记录'],
                'dates': ['日期', '出生', '入院', '出院', '就诊'],
                'measurements': ['毫克', '毫升', '公斤', '厘米'],
                'medical_terms': ['诊断', '治疗', '药物', '处方']
            },
            PaddleLanguage.JAPANESE: {
                'patient_identifiers': ['患者', '氏名', 'カルテ番号'],
                'dates': ['日付', '生年月日', '入院', '退院'],
                'measurements': ['mg', 'ml', 'kg', 'cm'],
                'medical_terms': ['診断', '治療', '薬物', '処方']
            },
            PaddleLanguage.KOREAN: {
                'patient_identifiers': ['환자', '이름', '의료기록번호'],
                'dates': ['날짜', '생년월일', '입원', '퇴원'],
                'measurements': ['mg', 'ml', 'kg', 'cm'],
                'medical_terms': ['진단', '치료', '약물', '처방']
            },
            PaddleLanguage.HINDI: {
                'patient_identifiers': ['मरीज़', 'नाम', 'चिकित्सा रिकॉर्ड'],
                'dates': ['तारीख', 'जन्म', 'भर्ती', 'छुट्टी'],
                'measurements': ['mg', 'ml', 'kg', 'cm'],
                'medical_terms': ['निदान', 'उपचार', 'दवा', 'नुस्खा']
            }
        }
    
    def recognize_text(self, image: np.ndarray, 
                      region_bbox: Optional[Tuple[int, int, int, int]] = None,
                      language: Optional[PaddleLanguage] = None) -> PaddleOCRResult:
        """
        Recognize text in image using PaddleOCR.
        
        Args:
            image: Input image as numpy array
            region_bbox: Optional region to focus on (x1, y1, x2, y2)
            language: Language override for this recognition
            
        Returns:
            PaddleOCRResult with detected texts and metadata
        """
        import time
        start_time = time.time()
        
        if self.ocr_engine is None:
            return PaddleOCRResult(
                detected_texts=[],
                full_text="",
                processing_time=0.0,
                config_used=self.config,
                metadata={'error': 'PaddleOCR engine not initialized'}
            )
        
        try:
            # Extract region if specified
            if region_bbox:
                x1, y1, x2, y2 = region_bbox
                processed_image = image[y1:y2, x1:x2]
            else:
                processed_image = image.copy()
                region_bbox = (0, 0, image.shape[1], image.shape[0])
            
            # Apply preprocessing optimizations
            processed_image = self._preprocess_for_paddle(processed_image, language)
            
            # Perform OCR
            ocr_results = self.ocr_engine.ocr(processed_image, cls=self.config.use_angle_cls)
            
            # Parse results
            detected_texts = []
            full_text_parts = []
            
            if ocr_results and ocr_results[0]:
                for detection in ocr_results[0]:
                    # Extract detection information
                    bbox_points = detection[0]
                    text_info = detection[1]
                    text = text_info[0]
                    confidence = float(text_info[1])
                    
                    # Adjust coordinates if we processed a region
                    if region_bbox != (0, 0, image.shape[1], image.shape[0]):
                        adjusted_bbox = []
                        for point in bbox_points:
                            adjusted_point = [
                                point[0] + region_bbox[0],
                                point[1] + region_bbox[1]
                            ]
                            adjusted_bbox.append(adjusted_point)
                        bbox_points = adjusted_bbox
                    
                    # Calculate angle if available
                    angle = self._calculate_text_angle(bbox_points)
                    
                    detected_text = PaddleDetectedText(
                        text=text,
                        confidence=confidence,
                        bbox=bbox_points,
                        rect_bbox=(0, 0, 0, 0),  # Will be calculated in __post_init__
                        angle=angle
                    )
                    
                    detected_texts.append(detected_text)
                    full_text_parts.append(text)
            
            # Join full text
            full_text = ' '.join(full_text_parts)
            
            # Apply medical post-processing
            full_text = self._apply_medical_postprocessing(full_text, language)
            
            processing_time = time.time() - start_time
            
            return PaddleOCRResult(
                detected_texts=detected_texts,
                full_text=full_text,
                processing_time=processing_time,
                config_used=self.config,
                metadata={
                    'num_detections': len(detected_texts),
                    'avg_confidence': np.mean([dt.confidence for dt in detected_texts]) if detected_texts else 0.0,
                    'language_used': (language or self.config.language).value,
                    'region_processed': region_bbox
                }
            )
            
        except Exception as e:
            self.logger.error(f"PaddleOCR recognition failed: {e}")
            processing_time = time.time() - start_time
            
            return PaddleOCRResult(
                detected_texts=[],
                full_text="",
                processing_time=processing_time,
                config_used=self.config,
                metadata={'error': str(e)}
            )
    
    def _preprocess_for_paddle(self, image: np.ndarray, 
                              language: Optional[PaddleLanguage]) -> np.ndarray:
        """Apply preprocessing optimizations for PaddleOCR."""
        processed = image.copy()
        current_lang = language or self.config.language
        
        # Language-specific preprocessing
        if current_lang in [PaddleLanguage.CHINESE_SIMPLIFIED, PaddleLanguage.CHINESE_TRADITIONAL]:
            # Chinese text often benefits from slight dilation
            if len(processed.shape) == 3:
                processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
            processed = cv2.dilate(processed, kernel, iterations=1)
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
            
        elif current_lang == PaddleLanguage.ARABIC:
            # Arabic text preprocessing - enhance connectivity
            if len(processed.shape) == 3:
                processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            # Slight horizontal dilation to connect Arabic letters
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
            processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
            
        elif current_lang in [PaddleLanguage.HINDI, PaddleLanguage.DEVANAGARI]:
            # Devanagari script preprocessing
            if len(processed.shape) == 3:
                processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
            # Enhance horizontal lines (common in Devanagari)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
            processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel)
            processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
        
        # Medical document specific enhancements
        if self._is_medical_context():
            processed = self._enhance_medical_text(processed)
        
        return processed
    
    def _calculate_text_angle(self, bbox_points: List[List[int]]) -> Optional[float]:
        """Calculate text angle from bounding box points."""
        if len(bbox_points) != 4:
            return None
        
        try:
            # Use top edge of bounding box
            p1 = np.array(bbox_points[0])
            p2 = np.array(bbox_points[1])
            
            # Calculate angle
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            
            angle = np.degrees(np.arctan2(dy, dx))
            return float(angle)
            
        except Exception:
            return None
    
    def _apply_medical_postprocessing(self, text: str,
                                    language: Optional[PaddleLanguage]) -> str:
        """Apply medical-specific post-processing."""
        from ...shared.medical_utils import apply_medical_corrections

        if not text:
            return text

        current_lang = language or self.config.language

        # Map PaddleLanguage to language code for shared utility
        lang_code = 'en' if current_lang == PaddleLanguage.ENGLISH else 'zh' if current_lang == PaddleLanguage.CHINESE_SIMPLIFIED else 'en'

        # Use shared medical corrections utility with language support
        return apply_medical_corrections(text, apply_ocr_fixes=True, apply_symbol_fixes=True, language=lang_code)
    
    def _is_medical_context(self) -> bool:
        """Check if we're processing in a medical context."""
        # This could be enhanced with context detection
        return True  # For now, assume medical context
    
    def _enhance_medical_text(self, image: np.ndarray) -> np.ndarray:
        """Apply medical text enhancements."""
        processed = image.copy()
        
        # Enhance small text (common in medical forms)
        if image.shape[0] < 100 or image.shape[1] < 200:
            # Upscale small images
            scale_factor = 2.0
            new_width = int(image.shape[1] * scale_factor)
            new_height = int(image.shape[0] * scale_factor)
            processed = cv2.resize(processed, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        
        # Sharpen text
        if len(processed.shape) == 3:
            gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        else:
            gray = processed.copy()
        
        # Unsharp mask for text enhancement
        gaussian = cv2.GaussianBlur(gray, (0, 0), 2.0)
        unsharp_mask = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0)
        
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(unsharp_mask, cv2.COLOR_GRAY2BGR)
        else:
            processed = unsharp_mask
        
        return processed
    
    def detect_layout(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Perform layout analysis using PaddleOCR's layout detection.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with layout analysis results
        """
        if self.ocr_engine is None or self.config.layout_analysis == LayoutMode.DISABLED:
            return {'layout_elements': [], 'confidence': 0.0}
        
        try:
            # This would require PaddleOCR layout model
            # For now, return basic structure from OCR results
            ocr_result = self.recognize_text(image)
            
            layout_elements = []
            for detected_text in ocr_result.detected_texts:
                element = {
                    'type': 'text',
                    'bbox': detected_text.rect_bbox,
                    'text': detected_text.text,
                    'confidence': detected_text.confidence
                }
                layout_elements.append(element)
            
            return {
                'layout_elements': layout_elements,
                'confidence': ocr_result.metadata.get('avg_confidence', 0.0),
                'processing_time': ocr_result.processing_time
            }
            
        except Exception as e:
            self.logger.error(f"Layout detection failed: {e}")
            return {'layout_elements': [], 'confidence': 0.0, 'error': str(e)}
    
    def set_language(self, language: PaddleLanguage):
        """Change the OCR language and reinitialize engine."""
        if language != self.config.language:
            self.config.language = language
            self._initialize_engine()
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported languages."""
        return [lang.value for lang in PaddleLanguage]
    
    def batch_recognize(self, images: List[np.ndarray],
                       regions: Optional[List[Tuple[int, int, int, int]]] = None) -> List[PaddleOCRResult]:
        """
        Recognize text in multiple images.
        
        Args:
            images: List of input images
            regions: Optional list of regions for each image
            
        Returns:
            List of PaddleOCRResult objects
        """
        results = []
        
        for i, image in enumerate(images):
            region = regions[i] if regions and i < len(regions) else None
            result = self.recognize_text(image, region)
            results.append(result)
        
        return results

def test_paddleocr_engine():
    """Test function for PaddleOCR engine."""
    if not HAS_PADDLEOCR:
        print("PaddleOCR not available for testing")
        return None
    
    # Create test configuration
    config = PaddleOCRConfig(
        language=PaddleLanguage.ENGLISH,
        use_angle_cls=True,
        use_gpu=False,
        drop_score=0.5
    )
    
    # Initialize engine
    engine = PaddleOCREngine(config)
    
    # Create test image
    test_image = np.zeros((150, 500, 3), dtype=np.uint8)
    test_image.fill(255)  # White background
    
    # Add test text in different orientations
    cv2.putText(test_image, "PATIENT MEDICAL RECORD", (50, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(test_image, "Name: Zhang Wei (中文测试)", (50, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(test_image, "Diagnosis: Hypertension", (50, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(test_image, "Medication: 5mg daily", (50, 120), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    # Test recognition
    print("Testing PaddleOCR Engine:")
    print("-" * 50)
    
    result = engine.recognize_text(test_image)
    
    print(f"Full Text: {result.full_text}")
    print(f"Processing Time: {result.processing_time:.3f}s")
    print(f"Number of Detections: {len(result.detected_texts)}")
    print(f"Average Confidence: {result.metadata.get('avg_confidence', 0.0):.3f}")
    print()
    
    print("Individual Detections:")
    for i, detection in enumerate(result.detected_texts):
        print(f"  {i+1}. '{detection.text}' (confidence: {detection.confidence:.3f})")
        print(f"      BBox: {detection.rect_bbox}")
        if detection.angle:
            print(f"      Angle: {detection.angle:.1f}°")
    
    # Test different language
    print("\nTesting Chinese Support:")
    try:
        engine.set_language(PaddleLanguage.CHINESE_SIMPLIFIED)
        result_ch = engine.recognize_text(test_image)
        print(f"Chinese OCR Result: {result_ch.full_text}")
    except Exception as e:
        print(f"Chinese OCR test failed: {e}")
    
    # Test layout detection
    print("\nTesting Layout Detection:")
    layout_info = engine.detect_layout(test_image)
    print(f"Layout Elements: {len(layout_info.get('layout_elements', []))}")
    print(f"Layout Confidence: {layout_info.get('confidence', 0.0):.3f}")
    
    return engine

if __name__ == "__main__":
    test_paddleocr_engine()