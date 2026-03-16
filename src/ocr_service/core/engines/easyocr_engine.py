"""
EasyOCR Engine for Multi-orientation and Quick Validation.
Provides fast OCR capabilities with excellent multi-language and orientation support.
"""

import logging
import os
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import cv2
import math

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False

class EasyOCRLanguage(Enum):
    """Supported languages for EasyOCR."""
    ENGLISH = "en"
    CHINESE_SIMPLIFIED = "ch_sim"
    CHINESE_TRADITIONAL = "ch_tra"
    JAPANESE = "ja"
    KOREAN = "ko"
    HINDI = "hi"
    ARABIC = "ar"
    FRENCH = "fr"
    GERMAN = "de"
    SPANISH = "es"
    PORTUGUESE = "pt"
    RUSSIAN = "ru"
    THAI = "th"
    VIETNAMESE = "vi"
    MULTILINGUAL = "latin"

class DetectionMode(Enum):
    """Text detection modes."""
    STANDARD = "standard"
    CRAFT = "craft"  # Character Region Awareness for Text detection

class OrientationMode(Enum):
    """Text orientation handling modes."""
    AUTO = "auto"
    HORIZONTAL_ONLY = "horizontal"
    VERTICAL_ONLY = "vertical"
    BOTH = "both"

@dataclass
class EasyOCRConfig:
    """EasyOCR engine configuration."""
    languages: List[EasyOCRLanguage] = None
    gpu: bool = False
    model_storage_directory: Optional[str] = None
    user_network_directory: Optional[str] = None
    recog_network: str = "CRNN"
    detect_network: str = "craft"
    allowlist: Optional[str] = None
    blocklist: Optional[str] = None
    detail_level: int = 1  # 0: simple, 1: detailed
    paragraph: bool = False
    width_ths: float = 0.7
    height_ths: float = 0.7
    decoder: str = "greedy"
    beamWidth: int = 5
    batch_size: int = 1
    workers: int = 0
    link_threshold: float = 0.4
    text_threshold: float = 0.7
    low_text: float = 0.4
    mag_ratio: float = 1.0
    slope_ths: float = 0.1
    ycenter_ths: float = 0.5
    min_size: int = 20
    text_confidence_threshold: float = 0.5
    orientation_mode: OrientationMode = OrientationMode.AUTO
    custom_config: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.languages is None:
            self.languages = [EasyOCRLanguage.ENGLISH]
        if self.custom_config is None:
            self.custom_config = {}

@dataclass
class EasyOCRDetection:
    """Text detection result from EasyOCR."""
    text: str
    confidence: float
    bbox: List[List[int]]  # 4-point polygon
    rect_bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    angle: float
    orientation: str  # 'horizontal', 'vertical', 'rotated'
    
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
class EasyOCRResult:
    """Result from EasyOCR recognition."""
    detections: List[EasyOCRDetection]
    full_text: str
    processing_time: float
    config_used: EasyOCRConfig
    orientation_info: Dict[str, Any]
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

class EasyOCREngine:
    """EasyOCR engine with multi-orientation and medical document optimization."""
    
    def __init__(self, config: Optional[EasyOCRConfig] = None):
        self.logger = logging.getLogger(__name__)
        self.config = config or EasyOCRConfig()
        
        # EasyOCR reader instance
        self.reader = None
        
        # Medical document patterns
        self.medical_patterns = self._initialize_medical_patterns()
        
        # Orientation detection parameters
        self.orientation_params = self._initialize_orientation_params()
        
        # Initialize EasyOCR
        self._initialize_reader()
    
    def _initialize_reader(self):
        """Initialize EasyOCR reader with configuration."""
        if not HAS_EASYOCR:
            self.logger.error("EasyOCR not available")
            return
        
        try:
            # Convert enum languages to string list
            languages = [lang.value for lang in self.config.languages]
            
            self.logger.info(f"Initializing EasyOCR with languages: {languages}")
            
            # Fix encoding issue for Windows progress bar
            import os
            os.environ['PYTHONIOENCODING'] = 'utf-8'
            
            # Initialize reader
            self.reader = easyocr.Reader(
                lang_list=languages,
                gpu=self.config.gpu,
                model_storage_directory=self.config.model_storage_directory,
                user_network_directory=self.config.user_network_directory,
                recog_network=self.config.recog_network,
                detect_network=self.config.detect_network,
                verbose=False  # Suppress progress bar to avoid encoding issues
            )
            
            self.logger.info("EasyOCR reader initialized successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize EasyOCR: {e}")
            self.reader = None
    
    def _initialize_medical_patterns(self) -> Dict[str, Any]:
        """Initialize medical document patterns."""
        return {
            'orientation_indicators': {
                'header_terms': ['medical record', 'patient', 'hospital', 'clinic'],
                'footer_terms': ['page', 'continued', 'total', 'end'],
                'form_indicators': ['name:', 'date:', 'id:', 'mrn:']
            },
            'text_direction_clues': {
                'horizontal_patterns': [r'\d{1,2}/\d{1,2}/\d{2,4}', r'\d+\.\d+\s*(mg|ml|kg)'],
                'vertical_patterns': [r'[A-Z]{2,}\n[A-Z]{2,}']
            },
            'medical_corrections': {
                'common_rotated_errors': {
                    '6': 'g', '9': 'g', 'rn': 'm', 'n': 'u'
                }
            }
        }
    
    def _initialize_orientation_params(self) -> Dict[str, Any]:
        """Initialize orientation detection parameters."""
        return {
            'angle_tolerance': 5.0,  # degrees
            'min_text_regions': 3,
            'confidence_threshold': 0.7,
            'aspect_ratio_thresholds': {
                'horizontal': (2.0, float('inf')),
                'vertical': (0.0, 0.5),
                'square': (0.5, 2.0)
            }
        }
    
    def recognize_text(self, image: np.ndarray,
                      region_bbox: Optional[Tuple[int, int, int, int]] = None,
                      auto_rotate: bool = True) -> EasyOCRResult:
        """
        Recognize text using EasyOCR with orientation handling.
        
        Args:
            image: Input image as numpy array
            region_bbox: Optional region to focus on
            auto_rotate: Whether to automatically handle rotation
            
        Returns:
            EasyOCRResult with detections and metadata
        """
        import time
        start_time = time.time()
        
        if self.reader is None:
            return EasyOCRResult(
                detections=[],
                full_text="",
                processing_time=0.0,
                config_used=self.config,
                orientation_info={},
                metadata={'error': 'EasyOCR reader not initialized'}
            )
        
        try:
            # Extract region if specified
            if region_bbox:
                x1, y1, x2, y2 = region_bbox
                processed_image = image[y1:y2, x1:x2]
                offset_x, offset_y = x1, y1
            else:
                processed_image = image.copy()
                offset_x, offset_y = 0, 0
            
            # Detect and correct orientation if needed
            orientation_info = self._analyze_orientation(processed_image)
            
            if auto_rotate and orientation_info.get('needs_rotation', False):
                rotation_angle = orientation_info.get('suggested_rotation', 0)
                processed_image = self._rotate_image(processed_image, rotation_angle)
                self.logger.info(f"Auto-rotated image by {rotation_angle} degrees")
            
            # Perform OCR with EasyOCR
            results = self.reader.readtext(
                processed_image,
                detail=self.config.detail_level,
                paragraph=self.config.paragraph,
                width_ths=self.config.width_ths,
                height_ths=self.config.height_ths,
                decoder=self.config.decoder,
                beamWidth=self.config.beamWidth,
                batch_size=self.config.batch_size,
                workers=self.config.workers,
                allowlist=self.config.allowlist,
                blocklist=self.config.blocklist,
                link_threshold=self.config.link_threshold,
                text_threshold=self.config.text_threshold,
                low_text=self.config.low_text,
                mag_ratio=self.config.mag_ratio,
                slope_ths=self.config.slope_ths,
                ycenter_ths=self.config.ycenter_ths,
                min_size=self.config.min_size
            )
            
            # Process results
            detections = []
            full_text_parts = []
            
            for result in results:
                if self.config.detail_level == 1:
                    bbox, text, confidence = result
                else:
                    bbox, text = result
                    confidence = 0.8  # Default confidence
                
                # Filter by confidence threshold
                if confidence < self.config.text_confidence_threshold:
                    continue
                
                # Adjust coordinates if we processed a region
                adjusted_bbox = []
                for point in bbox:
                    adjusted_point = [
                        int(point[0] + offset_x),
                        int(point[1] + offset_y)
                    ]
                    adjusted_bbox.append(adjusted_point)
                
                # Calculate text properties
                angle = self._calculate_text_angle(adjusted_bbox)
                orientation = self._determine_text_orientation(adjusted_bbox, angle)
                
                detection = EasyOCRDetection(
                    text=text,
                    confidence=confidence,
                    bbox=adjusted_bbox,
                    rect_bbox=(0, 0, 0, 0),  # Calculated in __post_init__
                    angle=angle,
                    orientation=orientation
                )
                
                detections.append(detection)
                full_text_parts.append(text)
            
            # Join full text with intelligent spacing
            full_text = self._join_text_intelligently(detections)
            
            # Apply medical post-processing
            full_text = self._apply_medical_postprocessing(full_text)
            
            processing_time = time.time() - start_time
            
            return EasyOCRResult(
                detections=detections,
                full_text=full_text,
                processing_time=processing_time,
                config_used=self.config,
                orientation_info=orientation_info,
                metadata={
                    'num_detections': len(detections),
                    'avg_confidence': np.mean([d.confidence for d in detections]) if detections else 0.0,
                    'languages_used': [lang.value for lang in self.config.languages],
                    'auto_rotated': auto_rotate and orientation_info.get('needs_rotation', False),
                    'rotation_angle': orientation_info.get('suggested_rotation', 0) if auto_rotate else 0
                }
            )
            
        except Exception as e:
            self.logger.error(f"EasyOCR recognition failed: {e}")
            processing_time = time.time() - start_time
            
            return EasyOCRResult(
                detections=[],
                full_text="",
                processing_time=processing_time,
                config_used=self.config,
                orientation_info={},
                metadata={'error': str(e)}
            )
    
    def _analyze_orientation(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze image orientation and suggest rotation if needed."""
        # Quick text detection to analyze orientation
        try:
            # Use EasyOCR for basic detection
            quick_results = self.reader.readtext(
                image, 
                detail=1,
                paragraph=False,
                width_ths=0.5,
                height_ths=0.5
            )
            
            if not quick_results:
                return {
                    'needs_rotation': False,
                    'suggested_rotation': 0,
                    'confidence': 0.0,
                    'dominant_orientation': 'unknown'
                }
            
            # Analyze text orientations
            orientations = []
            confidences = []
            
            for bbox, text, confidence in quick_results:
                if confidence < 0.3:  # Skip very low confidence detections
                    continue
                    
                angle = self._calculate_text_angle(bbox)
                orientations.append(angle)
                confidences.append(confidence)
            
            if not orientations:
                return {
                    'needs_rotation': False,
                    'suggested_rotation': 0,
                    'confidence': 0.0,
                    'dominant_orientation': 'unknown'
                }
            
            # Calculate weighted average orientation
            weighted_angles = np.array(orientations) * np.array(confidences)
            avg_angle = np.sum(weighted_angles) / np.sum(confidences)
            
            # Determine if rotation is needed
            needs_rotation = False
            suggested_rotation = 0
            dominant_orientation = 'horizontal'
            
            # Normalize angle to -180 to 180
            avg_angle = ((avg_angle + 180) % 360) - 180
            
            if abs(avg_angle) > self.orientation_params['angle_tolerance']:
                needs_rotation = True
                # Suggest rotation to nearest 90-degree increment
                if abs(avg_angle) < 45:
                    suggested_rotation = -avg_angle
                elif avg_angle > 45:
                    suggested_rotation = -(avg_angle - 90)
                    dominant_orientation = 'vertical'
                elif avg_angle < -45:
                    suggested_rotation = -(avg_angle + 90)
                    dominant_orientation = 'vertical'
                else:
                    suggested_rotation = -(avg_angle - 180)
                    dominant_orientation = 'inverted'
            
            return {
                'needs_rotation': needs_rotation,
                'suggested_rotation': float(suggested_rotation),
                'confidence': float(np.mean(confidences)),
                'dominant_orientation': dominant_orientation,
                'average_angle': float(avg_angle),
                'num_text_regions': len(orientations)
            }
            
        except Exception as e:
            self.logger.warning(f"Orientation analysis failed: {e}")
            return {
                'needs_rotation': False,
                'suggested_rotation': 0,
                'confidence': 0.0,
                'dominant_orientation': 'unknown',
                'error': str(e)
            }
    
    def _rotate_image(self, image: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by specified angle."""
        if abs(angle) < 0.1:  # No rotation needed
            return image
        
        # Get image dimensions
        height, width = image.shape[:2]
        
        # Calculate rotation matrix
        center = (width / 2, height / 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Calculate new dimensions after rotation
        cos_angle = abs(rotation_matrix[0, 0])
        sin_angle = abs(rotation_matrix[0, 1])
        
        new_width = int((height * sin_angle) + (width * cos_angle))
        new_height = int((height * cos_angle) + (width * sin_angle))
        
        # Adjust rotation matrix for new center
        rotation_matrix[0, 2] += (new_width / 2) - center[0]
        rotation_matrix[1, 2] += (new_height / 2) - center[1]
        
        # Perform rotation
        rotated = cv2.warpAffine(image, rotation_matrix, (new_width, new_height), 
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        
        return rotated
    
    def _calculate_text_angle(self, bbox: List[List[int]]) -> float:
        """Calculate angle of text from bounding box."""
        if len(bbox) < 2:
            return 0.0
        
        try:
            # Use first two points to calculate angle
            p1 = np.array(bbox[0])
            p2 = np.array(bbox[1])
            
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            
            angle = math.degrees(math.atan2(dy, dx))
            return angle
            
        except Exception:
            return 0.0
    
    def _determine_text_orientation(self, bbox: List[List[int]], angle: float) -> str:
        """Determine text orientation from bounding box and angle."""
        try:
            # Calculate bounding box dimensions
            points = np.array(bbox)
            width = np.max(points[:, 0]) - np.min(points[:, 0])
            height = np.max(points[:, 1]) - np.min(points[:, 1])
            
            aspect_ratio = width / height if height > 0 else float('inf')
            
            # Normalize angle
            normalized_angle = abs(angle) % 180
            
            # Determine orientation
            if normalized_angle < 30 or normalized_angle > 150:
                if aspect_ratio > 2.0:
                    return 'horizontal'
                elif aspect_ratio < 0.5:
                    return 'vertical'
                else:
                    return 'square'
            elif 60 < normalized_angle < 120:
                if aspect_ratio > 2.0:
                    return 'vertical'
                elif aspect_ratio < 0.5:
                    return 'horizontal'
                else:
                    return 'square'
            else:
                return 'rotated'
                
        except Exception:
            return 'unknown'
    
    def _join_text_intelligently(self, detections: List[EasyOCRDetection]) -> str:
        """Join detected text with intelligent spacing based on layout."""
        if not detections:
            return ""
        
        # Sort detections by reading order (top-to-bottom, left-to-right)
        sorted_detections = sorted(detections, key=lambda d: (d.rect_bbox[1], d.rect_bbox[0]))
        
        joined_text = []
        prev_detection = None
        
        for detection in sorted_detections:
            if prev_detection is None:
                joined_text.append(detection.text)
            else:
                # Calculate spacing between detections
                vertical_gap = detection.rect_bbox[1] - prev_detection.rect_bbox[3]
                horizontal_gap = detection.rect_bbox[0] - prev_detection.rect_bbox[2]
                
                # Determine appropriate separator
                if vertical_gap > 20:  # New line
                    if horizontal_gap < -50:  # Significant overlap, might be same line
                        joined_text.append(" " + detection.text)
                    else:
                        joined_text.append("\n" + detection.text)
                elif horizontal_gap > 50:  # Wide horizontal gap
                    joined_text.append("  " + detection.text)  # Double space
                elif horizontal_gap > 10:  # Normal horizontal gap
                    joined_text.append(" " + detection.text)
                else:  # Close together
                    joined_text.append(detection.text)
            
            prev_detection = detection
        
        return "".join(joined_text)
    
    def _apply_medical_postprocessing(self, text: str) -> str:
        """Apply medical document post-processing."""
        from ...shared.medical_utils import apply_medical_corrections

        if not text:
            return text

        # Use shared medical corrections utility
        return apply_medical_corrections(text, apply_ocr_fixes=True, apply_symbol_fixes=True)
    
    def detect_multi_orientation(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect multiple text orientations in the image.
        
        Args:
            image: Input image
            
        Returns:
            Dictionary with orientation analysis
        """
        try:
            # Get all text detections
            results = self.reader.readtext(image, detail=1, paragraph=False)
            
            orientations = {
                'horizontal': [],
                'vertical': [],
                'rotated': [],
                'unknown': []
            }
            
            for bbox, text, confidence in results:
                if confidence < 0.5:
                    continue
                
                angle = self._calculate_text_angle(bbox)
                orientation = self._determine_text_orientation(bbox, angle)
                
                orientations[orientation].append({
                    'text': text,
                    'confidence': confidence,
                    'angle': angle,
                    'bbox': bbox
                })
            
            # Calculate statistics
            total_detections = sum(len(orients) for orients in orientations.values())
            orientation_percentages = {
                orient: len(texts) / total_detections * 100 if total_detections > 0 else 0
                for orient, texts in orientations.items()
            }
            
            # Determine dominant orientation
            dominant_orientation = max(orientation_percentages, key=orientation_percentages.get)
            
            return {
                'orientations': orientations,
                'orientation_percentages': orientation_percentages,
                'dominant_orientation': dominant_orientation,
                'total_detections': total_detections,
                'multi_orientation': sum(1 for pct in orientation_percentages.values() if pct > 10) > 1
            }
            
        except Exception as e:
            self.logger.error(f"Multi-orientation detection failed: {e}")
            return {
                'orientations': {},
                'orientation_percentages': {},
                'dominant_orientation': 'unknown',
                'total_detections': 0,
                'multi_orientation': False,
                'error': str(e)
            }
    
    def quick_validation(self, image: np.ndarray, expected_patterns: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Quick validation OCR for form verification.
        
        Args:
            image: Input image
            expected_patterns: Optional list of regex patterns to validate against
            
        Returns:
            Dictionary with validation results
        """
        try:
            # Fast OCR with lower thresholds
            results = self.reader.readtext(
                image,
                detail=1,
                width_ths=0.5,
                height_ths=0.5,
                text_threshold=0.5,
                mag_ratio=1.5  # Slightly larger for better small text
            )
            
            detected_texts = [text for _, text, conf in results if conf > 0.3]
            full_text = " ".join(detected_texts)
            
            validation_results = {
                'has_text': len(detected_texts) > 0,
                'text_count': len(detected_texts),
                'full_text': full_text,
                'avg_confidence': np.mean([conf for _, _, conf in results]) if results else 0.0,
                'pattern_matches': {}
            }
            
            # Pattern validation if provided
            if expected_patterns:
                import re
                for i, pattern in enumerate(expected_patterns):
                    matches = re.findall(pattern, full_text, re.IGNORECASE)
                    validation_results['pattern_matches'][f'pattern_{i}'] = {
                        'pattern': pattern,
                        'matches': matches,
                        'count': len(matches)
                    }
            
            return validation_results
            
        except Exception as e:
            self.logger.error(f"Quick validation failed: {e}")
            return {
                'has_text': False,
                'text_count': 0,
                'full_text': '',
                'avg_confidence': 0.0,
                'pattern_matches': {},
                'error': str(e)
            }
    
    def batch_recognize(self, images: List[np.ndarray],
                       regions: Optional[List[Tuple[int, int, int, int]]] = None,
                       auto_rotate: bool = True) -> List[EasyOCRResult]:
        """
        Recognize text in multiple images.
        
        Args:
            images: List of input images
            regions: Optional list of regions for each image
            auto_rotate: Whether to auto-rotate images
            
        Returns:
            List of EasyOCRResult objects
        """
        results = []
        
        for i, image in enumerate(images):
            region = regions[i] if regions and i < len(regions) else None
            result = self.recognize_text(image, region, auto_rotate)
            results.append(result)
        
        return results

def test_easyocr_engine():
    """Test function for EasyOCR engine."""
    if not HAS_EASYOCR:
        print("EasyOCR not available for testing")
        return None
    
    # Create configuration
    config = EasyOCRConfig(
        languages=[EasyOCRLanguage.ENGLISH],
        gpu=False,  # Use CPU for testing
        text_confidence_threshold=0.3,
        orientation_mode=OrientationMode.AUTO
    )
    
    # Initialize engine
    engine = EasyOCREngine(config)
    
    # Create test image with rotated text
    test_image = np.zeros((200, 400, 3), dtype=np.uint8)
    test_image.fill(255)  # White background
    
    # Add normal text
    cv2.putText(test_image, "MEDICAL DOCUMENT", (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(test_image, "Patient ID: 12345", (50, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    # Add rotated text (simulated)
    cv2.putText(test_image, "Rotated Text", (200, 150), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    print("Testing EasyOCR Engine:")
    print("-" * 50)
    
    # Test orientation analysis
    orientation_info = engine._analyze_orientation(test_image)
    print(f"Orientation Analysis:")
    print(f"  Needs Rotation: {orientation_info.get('needs_rotation', False)}")
    print(f"  Suggested Rotation: {orientation_info.get('suggested_rotation', 0):.1f}°")
    print(f"  Dominant Orientation: {orientation_info.get('dominant_orientation', 'unknown')}")
    print(f"  Confidence: {orientation_info.get('confidence', 0.0):.3f}")
    print()
    
    # Test recognition
    result = engine.recognize_text(test_image, auto_rotate=True)
    
    print(f"OCR Results:")
    print(f"  Full Text: '{result.full_text}'")
    print(f"  Processing Time: {result.processing_time:.3f}s")
    print(f"  Number of Detections: {len(result.detections)}")
    print(f"  Average Confidence: {result.metadata.get('avg_confidence', 0.0):.3f}")
    print(f"  Auto-Rotated: {result.metadata.get('auto_rotated', False)}")
    print()
    
    print("Individual Detections:")
    for i, detection in enumerate(result.detections):
        print(f"  {i+1}. '{detection.text}' (conf: {detection.confidence:.3f}, "
              f"angle: {detection.angle:.1f}°, orient: {detection.orientation})")
    
    # Test multi-orientation detection
    print("\nTesting Multi-Orientation Detection:")
    multi_orient_info = engine.detect_multi_orientation(test_image)
    print(f"  Dominant Orientation: {multi_orient_info.get('dominant_orientation', 'unknown')}")
    print(f"  Multi-Orientation Document: {multi_orient_info.get('multi_orientation', False)}")
    for orient, percentage in multi_orient_info.get('orientation_percentages', {}).items():
        if percentage > 0:
            print(f"  {orient}: {percentage:.1f}%")
    
    # Test quick validation
    print("\nTesting Quick Validation:")
    patterns = [r'\d+', r'[A-Z]{2,}']  # Look for numbers and uppercase words
    validation_info = engine.quick_validation(test_image, patterns)
    print(f"  Has Text: {validation_info.get('has_text', False)}")
    print(f"  Text Count: {validation_info.get('text_count', 0)}")
    print(f"  Pattern Matches: {len(validation_info.get('pattern_matches', {}))}")
    
    return engine

if __name__ == "__main__":
    test_easyocr_engine()