"""
Uniform geometry processing for healthcare documents.
Handles padding, orientation correction, and 8-bit grayscale conversion.
"""

import logging
import numpy as np
import cv2
from pathlib import Path
from typing import Union, Tuple, Optional, Dict, List
from dataclasses import dataclass
from PIL import Image, ImageOps
import math

from ..core.exceptions import (
    DocumentInvalidException, EngineFailureException, HealthcareOCRException
)
from ..shared.image_utils import load_image  # NEW: Use shared utility

logger = logging.getLogger(__name__)


@dataclass
class GeometryAnalysis:
    """Result of geometry analysis"""
    orientation_angle: float
    confidence: float
    requires_rotation: bool
    detected_skew: float
    aspect_ratio: float
    content_bounds: Tuple[int, int, int, int]  # (x, y, width, height)
    analysis_method: str
    is_landscape: bool


@dataclass
class GeometryNormalization:
    """Result of geometry normalization"""
    original_size: Tuple[int, int]
    final_size: Tuple[int, int]
    orientation_corrected: bool
    rotation_angle: float
    padding_applied: Tuple[int, int, int, int]  # (top, right, bottom, left)
    color_mode_converted: bool
    original_mode: str
    final_mode: str
    processing_time: float
    quality_metrics: Dict[str, float]


class GeometryProcessor:
    """
    Professional geometry processing for healthcare documents.
    Ensures uniform formatting for optimal OCR processing.
    """
    
    def __init__(self,
                 target_size: Optional[Tuple[int, int]] = None,
                 min_padding: int = 20,
                 max_padding: int = 100,
                 auto_orient: bool = True,
                 force_grayscale: bool = True):
        """
        Initialize geometry processor
        
        Args:
            target_size: Target dimensions (width, height), None for adaptive
            min_padding: Minimum padding around content (pixels)
            max_padding: Maximum padding to add
            auto_orient: Automatically correct orientation
            force_grayscale: Convert all images to 8-bit grayscale
        """
        self.target_size = target_size
        self.min_padding = min_padding
        self.max_padding = max_padding
        self.auto_orient = auto_orient
        self.force_grayscale = force_grayscale
        
        # Orientation detection settings
        self.orientation_confidence_threshold = 0.7
        self.skew_angle_threshold = 0.5  # degrees
        
        logger.info(f"Geometry processor initialized: auto_orient={auto_orient}, grayscale={force_grayscale}")
    
    def process_geometry(self, 
                        image: Union[str, Path, np.ndarray, Image.Image],
                        document_type: Optional[str] = None) -> Tuple[Image.Image, GeometryNormalization]:
        """
        Process image geometry for optimal OCR
        
        Args:
            image: Input image
            document_type: Document type hint for processing optimization
            
        Returns:
            Tuple of (processed_image, normalization_result)
        """
        import time
        start_time = time.time()
        
        try:
            # Load and analyze image (using shared utility)
            pil_image = load_image(image)
            original_size = pil_image.size
            original_mode = pil_image.mode
            
            logger.debug(f"Processing geometry: {original_size[0]}x{original_size[1]} {original_mode}")
            
            # Step 1: Analyze geometry and orientation
            geometry_analysis = self._analyze_geometry(pil_image)
            
            # Step 2: Apply orientation correction
            corrected_image, rotation_applied = self._correct_orientation(
                pil_image, geometry_analysis
            )
            
            # Step 3: Convert color mode
            normalized_image, color_converted = self._normalize_color_mode(corrected_image)
            
            # Step 4: Apply intelligent padding
            padded_image, padding_applied = self._apply_padding(
                normalized_image, geometry_analysis
            )
            
            # Step 5: Final size adjustment if needed
            final_image = self._adjust_final_size(padded_image)
            
            # Calculate quality metrics
            quality_metrics = self._calculate_quality_metrics(
                pil_image, final_image, geometry_analysis
            )
            
            processing_time = time.time() - start_time
            
            result = GeometryNormalization(
                original_size=original_size,
                final_size=final_image.size,
                orientation_corrected=rotation_applied != 0,
                rotation_angle=rotation_applied,
                padding_applied=padding_applied,
                color_mode_converted=color_converted,
                original_mode=original_mode,
                final_mode=final_image.mode,
                processing_time=processing_time,
                quality_metrics=quality_metrics
            )
            
            logger.info(f"Geometry processing complete: {original_size} → {final_image.size} "
                       f"({processing_time:.2f}s)")
            
            return final_image, result
            
        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise EngineFailureException(
                engine_name="geometry_processor",
                message=f"Geometry processing failed: {str(e)}",
                context={"image_type": type(image).__name__}
            )
    
    # REMOVED: _load_image() - now using shared.image_utils.load_image()
    # This eliminates 12 lines of duplicate code
    
    def _analyze_geometry(self, pil_image: Image.Image) -> GeometryAnalysis:
        """Analyze image geometry and orientation"""
        
        width, height = pil_image.size
        is_landscape = width > height
        aspect_ratio = width / height
        
        # Convert to numpy for analysis
        img_array = np.array(pil_image.convert('L'))  # Grayscale for analysis
        
        # Detect orientation using multiple methods
        orientation_angle, confidence, method = self._detect_orientation(img_array)
        
        # Detect skew angle
        skew_angle = self._detect_skew(img_array)
        
        # Find content bounds
        content_bounds = self._find_content_bounds(img_array)
        
        return GeometryAnalysis(
            orientation_angle=orientation_angle,
            confidence=confidence,
            requires_rotation=abs(orientation_angle) > self.skew_angle_threshold,
            detected_skew=skew_angle,
            aspect_ratio=aspect_ratio,
            content_bounds=content_bounds,
            analysis_method=method,
            is_landscape=is_landscape
        )
    
    def _detect_orientation(self, img_array: np.ndarray) -> Tuple[float, float, str]:
        """Detect image orientation using multiple techniques"""
        
        methods = []
        
        # Method 1: Text line detection
        text_angle, text_conf = self._detect_orientation_by_text(img_array)
        if text_conf > 0:
            methods.append((text_angle, text_conf, 'text_lines'))
        
        # Method 2: Edge detection
        edge_angle, edge_conf = self._detect_orientation_by_edges(img_array)
        if edge_conf > 0:
            methods.append((edge_angle, edge_conf, 'edges'))
        
        # Method 3: Document structure (for forms/tables)
        struct_angle, struct_conf = self._detect_orientation_by_structure(img_array)
        if struct_conf > 0:
            methods.append((struct_angle, struct_conf, 'structure'))
        
        if not methods:
            return 0.0, 0.0, 'none'
        
        # Weight methods by confidence and select best
        best_angle, best_conf, best_method = max(methods, key=lambda x: x[1])
        
        # Snap to common angles (0, 90, 180, 270)
        snapped_angle = self._snap_to_common_angle(best_angle)
        
        logger.debug(f"Orientation detection: {snapped_angle:.1f}° ({best_method}, conf: {best_conf:.2f})")
        
        return snapped_angle, best_conf, best_method
    
    def _detect_orientation_by_text(self, img_array: np.ndarray) -> Tuple[float, float]:
        """Detect orientation based on text line analysis"""
        try:
            # Binarize image
            _, binary = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Find horizontal text lines using morphological operations
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
            horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            
            # Find contours of text lines
            contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if len(contours) < 3:  # Need multiple lines for reliable detection
                return 0.0, 0.0
            
            # Calculate angles of text lines
            angles = []
            for contour in contours:
                if cv2.contourArea(contour) > 500:  # Filter small contours
                    # Fit line to contour
                    [vx, vy, x, y] = cv2.fitLine(contour, cv2.DIST_L2, 0, 0.01, 0.01)
                    angle = math.degrees(math.atan2(vy, vx))
                    
                    # Normalize angle to [-45, 45] for horizontal text
                    if angle > 45:
                        angle -= 90
                    elif angle < -45:
                        angle += 90
                    
                    angles.append(angle)
            
            if len(angles) < 2:
                return 0.0, 0.0
            
            # Calculate median angle and confidence
            median_angle = float(np.median(angles))
            std_dev = float(np.std(angles))
            
            # Confidence decreases with angle variance
            confidence = max(0, 1.0 - std_dev / 10.0)  # Normalize by 10 degrees
            
            return median_angle, confidence
            
        except Exception as e:
            logger.debug(f"Text orientation detection failed: {e}")
            return 0.0, 0.0
    
    def _detect_orientation_by_edges(self, img_array: np.ndarray) -> Tuple[float, float]:
        """Detect orientation based on dominant edge directions"""
        try:
            # Edge detection
            edges = cv2.Canny(img_array, 50, 150, apertureSize=3)
            
            # Hough line detection
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
            
            if lines is None or len(lines) < 10:
                return 0.0, 0.0
            
            # Analyze line angles
            angles = []
            for line in lines[:50]:  # Limit to first 50 lines for performance
                rho, theta = line[0]
                angle = math.degrees(theta) - 90  # Convert to standard angle
                
                # Focus on horizontal and vertical lines
                if abs(angle) < 45 or abs(angle - 90) < 45:
                    angles.append(angle)
            
            if len(angles) < 5:
                return 0.0, 0.0
            
            # Find dominant orientation
            angle_hist, bins = np.histogram(angles, bins=36, range=(-90, 90))
            dominant_bin = np.argmax(angle_hist)
            dominant_angle = (bins[dominant_bin] + bins[dominant_bin + 1]) / 2
            
            # Confidence based on how many lines support this orientation
            confidence = angle_hist[dominant_bin] / len(angles)
            
            return float(dominant_angle), float(confidence)
            
        except Exception as e:
            logger.debug(f"Edge orientation detection failed: {e}")
            return 0.0, 0.0
    
    def _detect_orientation_by_structure(self, img_array: np.ndarray) -> Tuple[float, float]:
        """Detect orientation based on document structure (tables, forms)"""
        try:
            # Look for regular grid patterns that indicate tables/forms
            
            # Horizontal structure detection
            h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
            h_lines = cv2.morphologyEx(img_array, cv2.MORPH_OPEN, h_kernel)
            
            # Vertical structure detection  
            v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
            v_lines = cv2.morphologyEx(img_array, cv2.MORPH_OPEN, v_kernel)
            
            # Count horizontal vs vertical structures
            h_pixels = cv2.countNonZero(h_lines)
            v_pixels = cv2.countNonZero(v_lines)
            
            if h_pixels + v_pixels < 1000:  # Not enough structure
                return 0.0, 0.0
            
            # If more vertical than horizontal, might be rotated
            if v_pixels > h_pixels * 2:
                return 90.0, 0.6
            elif h_pixels > v_pixels * 2:
                return 0.0, 0.6
            else:
                return 0.0, 0.3  # Balanced structure
                
        except Exception as e:
            logger.debug(f"Structure orientation detection failed: {e}")
            return 0.0, 0.0
    
    def _detect_skew(self, img_array: np.ndarray) -> float:
        """Detect fine skew angle for correction"""
        try:
            # Use Hough transform for precise skew detection
            edges = cv2.Canny(img_array, 50, 150, apertureSize=3)
            
            lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=80)
            
            if lines is None or len(lines) < 5:
                return 0.0
            
            # Analyze angles of horizontal lines only
            horizontal_angles = []
            for line in lines:
                rho, theta = line[0]
                angle = math.degrees(theta) - 90
                
                # Focus on nearly horizontal lines
                if abs(angle) < 5:
                    horizontal_angles.append(angle)
            
            if len(horizontal_angles) < 3:
                return 0.0
            
            # Return median angle as skew estimate
            return float(np.median(horizontal_angles))
            
        except Exception as e:
            logger.debug(f"Skew detection failed: {e}")
            return 0.0
    
    def _find_content_bounds(self, img_array: np.ndarray) -> Tuple[int, int, int, int]:
        """Find bounding box of actual content"""
        try:
            # Threshold to find content
            _, binary = cv2.threshold(img_array, 240, 255, cv2.THRESH_BINARY_INV)
            
            # Find contours
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                h, w = img_array.shape
                return (0, 0, w, h)  # Return full image
            
            # Find overall bounding rectangle
            x_min = img_array.shape[1]
            y_min = img_array.shape[0]
            x_max = 0
            y_max = 0
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                x_min = min(x_min, x)
                y_min = min(y_min, y)
                x_max = max(x_max, x + w)
                y_max = max(y_max, y + h)
            
            return (x_min, y_min, x_max - x_min, y_max - y_min)
            
        except Exception as e:
            logger.debug(f"Content bounds detection failed: {e}")
            h, w = img_array.shape
            return (0, 0, w, h)
    
    def _snap_to_common_angle(self, angle: float) -> float:
        """Snap angle to common values (0, 90, 180, 270 degrees)"""
        common_angles = [0, 90, 180, 270, -90, -180]
        
        # Find closest common angle
        closest_angle = min(common_angles, key=lambda x: abs((angle % 360) - (x % 360)))
        
        # Only snap if within reasonable tolerance
        if abs((angle % 360) - (closest_angle % 360)) < 15:
            return float(closest_angle)
        
        return angle
    
    def _correct_orientation(self, pil_image: Image.Image, 
                           analysis: GeometryAnalysis) -> Tuple[Image.Image, float]:
        """Apply orientation correction"""
        
        if not self.auto_orient or not analysis.requires_rotation:
            return pil_image, 0.0
        
        if analysis.confidence < self.orientation_confidence_threshold:
            logger.debug(f"Skipping orientation correction - low confidence: {analysis.confidence:.2f}")
            return pil_image, 0.0
        
        try:
            # Apply rotation
            rotation_angle = analysis.orientation_angle
            
            if abs(rotation_angle) < self.skew_angle_threshold:
                return pil_image, 0.0
            
            # Rotate image
            rotated = pil_image.rotate(
                -rotation_angle,  # Negative for correct direction
                expand=True,
                fillcolor='white'
            )
            
            logger.info(f"Applied orientation correction: {rotation_angle:.1f}°")
            return rotated, rotation_angle
            
        except Exception as e:
            logger.warning(f"Orientation correction failed: {e}")
            return pil_image, 0.0
    
    def _normalize_color_mode(self, pil_image: Image.Image) -> Tuple[Image.Image, bool]:
        """Convert image to 8-bit grayscale if needed"""
        
        if not self.force_grayscale:
            return pil_image, False
        
        if pil_image.mode == 'L':
            return pil_image, False  # Already grayscale
        
        try:
            # Convert to grayscale
            if pil_image.mode in ['RGBA', 'LA']:
                # Handle transparency by compositing on white background
                background = Image.new('RGB', pil_image.size, (255, 255, 255))
                background.paste(pil_image, mask=pil_image.split()[-1])
                grayscale = background.convert('L')
            else:
                grayscale = pil_image.convert('L')
            
            logger.debug(f"Converted color mode: {pil_image.mode} → L")
            return grayscale, True
            
        except Exception as e:
            logger.warning(f"Color mode conversion failed: {e}")
            return pil_image, False
    
    def _apply_padding(self, pil_image: Image.Image, 
                      analysis: GeometryAnalysis) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        """Apply intelligent padding around content"""
        
        width, height = pil_image.size
        content_x, content_y, content_w, content_h = analysis.content_bounds
        
        # Calculate current margins
        left_margin = content_x
        top_margin = content_y
        right_margin = width - (content_x + content_w)
        bottom_margin = height - (content_y + content_h)
        
        # Calculate padding needed
        target_padding = self.min_padding
        
        padding_left = max(0, target_padding - left_margin)
        padding_top = max(0, target_padding - top_margin)
        padding_right = max(0, target_padding - right_margin)
        padding_bottom = max(0, target_padding - bottom_margin)
        
        # Limit maximum padding
        padding_left = min(padding_left, self.max_padding)
        padding_top = min(padding_top, self.max_padding)
        padding_right = min(padding_right, self.max_padding)
        padding_bottom = min(padding_bottom, self.max_padding)
        
        padding_tuple = (padding_top, padding_right, padding_bottom, padding_left)
        
        if sum(padding_tuple) == 0:
            return pil_image, padding_tuple
        
        try:
            # Apply padding
            padded = ImageOps.expand(
                pil_image, 
                border=padding_tuple,
                fill='white'
            )
            
            logger.debug(f"Applied padding: T={padding_top}, R={padding_right}, "
                        f"B={padding_bottom}, L={padding_left}")
            
            return padded, padding_tuple
            
        except Exception as e:
            logger.warning(f"Padding application failed: {e}")
            return pil_image, (0, 0, 0, 0)
    
    def _adjust_final_size(self, pil_image: Image.Image) -> Image.Image:
        """Apply final size adjustment if target size is specified"""
        
        if self.target_size is None:
            return pil_image
        
        current_width, current_height = pil_image.size
        target_width, target_height = self.target_size
        
        if current_width == target_width and current_height == target_height:
            return pil_image
        
        try:
            # Resize maintaining aspect ratio
            pil_image.thumbnail(self.target_size, Image.LANCZOS)
            
            # Pad to exact target size if needed
            if pil_image.size != self.target_size:
                final_image = Image.new('L' if self.force_grayscale else 'RGB', 
                                      self.target_size, 'white')
                
                # Center the image
                x_offset = (target_width - pil_image.width) // 2
                y_offset = (target_height - pil_image.height) // 2
                
                final_image.paste(pil_image, (x_offset, y_offset))
                return final_image
            
            return pil_image
            
        except Exception as e:
            logger.warning(f"Final size adjustment failed: {e}")
            return pil_image
    
    def _calculate_quality_metrics(self, original: Image.Image, 
                                  processed: Image.Image,
                                  analysis: GeometryAnalysis) -> Dict[str, float]:
        """Calculate quality metrics for the processing"""
        
        metrics = {}
        
        try:
            # Resolution preservation
            orig_pixels = original.width * original.height
            proc_pixels = processed.width * processed.height
            metrics['resolution_ratio'] = proc_pixels / orig_pixels
            
            # Orientation confidence
            metrics['orientation_confidence'] = analysis.confidence
            
            # Content ratio (how much of image is actual content)
            content_area = analysis.content_bounds[2] * analysis.content_bounds[3]
            total_area = processed.width * processed.height
            metrics['content_ratio'] = content_area / total_area if total_area > 0 else 0
            
            # Aspect ratio preservation  
            orig_aspect = original.width / original.height
            proc_aspect = processed.width / processed.height
            metrics['aspect_preservation'] = 1.0 - abs(orig_aspect - proc_aspect) / orig_aspect
            
        except Exception as e:
            logger.debug(f"Quality metrics calculation failed: {e}")
            metrics = {
                'resolution_ratio': 1.0,
                'orientation_confidence': 0.5,
                'content_ratio': 0.8,
                'aspect_preservation': 1.0
            }
        
        return metrics


def create_geometry_processor(auto_orient: bool = True, 
                            force_grayscale: bool = True) -> GeometryProcessor:
    """Factory function to create geometry processor"""
    return GeometryProcessor(
        auto_orient=auto_orient,
        force_grayscale=force_grayscale
    )