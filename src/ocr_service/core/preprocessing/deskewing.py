"""
Advanced deskewing processor using Hough line transform and projection analysis.
Corrects document skew for optimal OCR accuracy in healthcare documents.
"""

import logging
import cv2
import numpy as np
import math
from pathlib import Path
from typing import Union, Tuple, Optional, List, Dict
from dataclasses import dataclass
from PIL import Image

from ..exceptions import (
    DocumentInvalidException, EngineFailureException, HealthcareOCRException
)

logger = logging.getLogger(__name__)


@dataclass
class SkewDetectionResult:
    """Result of skew angle detection"""
    angle_degrees: float
    confidence: float
    method: str
    detected_lines: int
    quality_score: float
    is_reliable: bool
    analysis_notes: List[str]


@dataclass
class DeskewingResult:
    """Result of deskewing operation"""
    original_angle: float
    corrected_angle: float
    rotation_applied: bool
    method_used: str
    processing_time: float
    quality_improvement: float
    image_size_change: Tuple[int, int]  # (width_change, height_change)
    confidence: float


class DeskewingProcessor:
    """
    Professional deskewing processor for healthcare documents.
    Uses multiple detection methods for robust skew correction.
    """
    
    def __init__(self,
                 angle_threshold: float = 0.1,
                 max_angle: float = 45.0,
                 min_line_length: int = 100,
                 confidence_threshold: float = 0.6):
        """
        Initialize deskewing processor
        
        Args:
            angle_threshold: Minimum angle (degrees) to trigger correction
            max_angle: Maximum expected skew angle
            min_line_length: Minimum line length for Hough detection
            confidence_threshold: Minimum confidence for correction
        """
        self.angle_threshold = angle_threshold
        self.max_angle = max_angle
        self.min_line_length = min_line_length
        self.confidence_threshold = confidence_threshold
        
        # Hough transform parameters
        self.hough_rho = 1
        self.hough_theta = np.pi / 180
        self.hough_threshold = 80
        
        logger.debug(f"Deskewing processor initialized: threshold={angle_threshold}°")
    
    def detect_skew(self, 
                    image: Union[np.ndarray, Image.Image],
                    method: str = 'combined') -> SkewDetectionResult:
        """
        Detect document skew angle using specified method
        
        Args:
            image: Input image (PIL Image or numpy array)
            method: Detection method ('hough', 'projection', 'combined')
            
        Returns:
            SkewDetectionResult with detected angle and confidence
        """
        try:
            # Convert image to numpy array if needed
            img_array = self._prepare_image(image)
            
            analysis_notes = []
            
            if method == 'hough':
                result = self._detect_skew_hough(img_array, analysis_notes)
            elif method == 'projection':
                result = self._detect_skew_projection(img_array, analysis_notes)
            elif method == 'combined':
                result = self._detect_skew_combined(img_array, analysis_notes)
            else:
                raise ValueError(f"Unknown detection method: {method}")
            
            result.analysis_notes = analysis_notes
            result.is_reliable = (
                result.confidence >= self.confidence_threshold and
                abs(result.angle_degrees) <= self.max_angle
            )
            
            logger.debug(f"Skew detection ({method}): {result.angle_degrees:.2f}° "
                        f"(confidence: {result.confidence:.2f})")
            
            return result
            
        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise EngineFailureException(
                engine_name="skew_detector",
                message=f"Skew detection failed: {str(e)}",
                context={"method": method}
            )
    
    def deskew_image(self,
                     image: Union[np.ndarray, Image.Image],
                     skew_result: Optional[SkewDetectionResult] = None,
                     method: str = 'combined') -> Tuple[np.ndarray, DeskewingResult]:
        """
        Deskew image based on detected or provided skew angle
        
        Args:
            image: Input image to deskew
            skew_result: Pre-detected skew result (will detect if None)
            method: Detection method if skew_result is None
            
        Returns:
            Tuple of (deskewed_image, deskewing_result)
        """
        import time
        start_time = time.time()
        
        try:
            img_array = self._prepare_image(image)
            original_shape = img_array.shape
            
            # Detect skew if not provided
            if skew_result is None:
                skew_result = self.detect_skew(img_array, method)
            
            angle = skew_result.angle_degrees
            
            # Check if correction is needed
            if abs(angle) < self.angle_threshold or not skew_result.is_reliable:
                processing_time = time.time() - start_time
                
                return img_array, DeskewingResult(
                    original_angle=angle,
                    corrected_angle=0.0,
                    rotation_applied=False,
                    method_used=skew_result.method,
                    processing_time=processing_time,
                    quality_improvement=0.0,
                    image_size_change=(0, 0),
                    confidence=skew_result.confidence
                )
            
            # Apply rotation correction
            corrected_image = self._rotate_image(img_array, angle)
            
            # Calculate metrics
            processing_time = time.time() - start_time
            new_shape = corrected_image.shape
            size_change = (new_shape[1] - original_shape[1], 
                          new_shape[0] - original_shape[0])
            
            # Estimate quality improvement (simplified)
            quality_improvement = min(abs(angle) / 10.0, 1.0) * skew_result.confidence
            
            result = DeskewingResult(
                original_angle=angle,
                corrected_angle=0.0,  # Corrected to 0
                rotation_applied=True,
                method_used=skew_result.method,
                processing_time=processing_time,
                quality_improvement=quality_improvement,
                image_size_change=size_change,
                confidence=skew_result.confidence
            )
            
            logger.info(f"Deskewing applied: {angle:.2f}° correction "
                       f"({processing_time:.3f}s)")
            
            return corrected_image, result
            
        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise EngineFailureException(
                engine_name="deskewing_processor",
                message=f"Deskewing failed: {str(e)}",
                context={"angle": angle if 'angle' in locals() else None}
            )
    
    def _prepare_image(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        """Convert image to grayscale numpy array for processing"""
        if isinstance(image, Image.Image):
            # Convert PIL image to numpy
            if image.mode != 'L':
                image = image.convert('L')
            img_array = np.array(image)
        elif isinstance(image, np.ndarray):
            # Handle numpy array
            if len(image.shape) == 3:
                # Convert color to grayscale
                img_array = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                img_array = image.copy()
        else:
            raise DocumentInvalidException(
                f"Unsupported image type: {type(image)}"
            )
        
        return img_array
    
    def _detect_skew_hough(self, img_array: np.ndarray,
                          notes: List[str]) -> SkewDetectionResult:
        """Detect skew using Hough line transform"""
        try:
            # Edge detection for line finding
            edges = cv2.Canny(img_array, 50, 150, apertureSize=3)
            
            # Hough line detection
            lines = cv2.HoughLinesP(
                edges,
                rho=self.hough_rho,
                theta=self.hough_theta,
                threshold=self.hough_threshold,
                minLineLength=self.min_line_length,
                maxLineGap=10
            )
            
            if lines is None or len(lines) < 3:
                notes.append("Insufficient lines detected for Hough analysis")
                return SkewDetectionResult(0.0, 0.1, 'hough', 0, 0.0, False, [])
            
            # Analyze line angles
            angles = []
            horizontal_lines = 0
            
            for line in lines:
                x1, y1, x2, y2 = line[0]
                
                # Skip very short lines
                line_length = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                if line_length < self.min_line_length:
                    continue
                
                # Calculate angle
                angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                
                # Normalize to [-90, 90] range
                if angle > 90:
                    angle -= 180
                elif angle < -90:
                    angle += 180
                
                # Focus on near-horizontal lines (within 45 degrees)
                if abs(angle) < 45:
                    angles.append(angle)
                    horizontal_lines += 1
            
            notes.append(f"Hough: {len(lines)} total lines, {horizontal_lines} horizontal")
            
            if len(angles) < 3:
                notes.append("Insufficient horizontal lines for reliable Hough detection")
                return SkewDetectionResult(0.0, 0.2, 'hough', len(lines), 0.2, False, [])
            
            # Statistical analysis of angles
            angles = np.array(angles)
            median_angle = np.median(angles)
            std_dev = np.std(angles)
            
            # Confidence based on consistency of angles
            confidence = max(0.0, 1.0 - std_dev / 10.0)  # Normalize by 10 degrees
            
            # Quality score based on number of supporting lines
            quality_score = min(len(angles) / 10.0, 1.0)
            
            notes.append(f"Hough angle: {median_angle:.2f}° ± {std_dev:.2f}°")
            
            return SkewDetectionResult(
                angle_degrees=float(median_angle),
                confidence=confidence,
                method='hough',
                detected_lines=len(angles),
                quality_score=quality_score,
                is_reliable=confidence > 0.5,
                analysis_notes=[]
            )
            
        except Exception as e:
            logger.debug(f"Hough skew detection failed: {e}")
            return SkewDetectionResult(0.0, 0.0, 'hough', 0, 0.0, False, [])
    
    def _detect_skew_projection(self, img_array: np.ndarray,
                               notes: List[str]) -> SkewDetectionResult:
        """Detect skew using horizontal projection analysis"""
        try:
            height, width = img_array.shape
            
            # Binarize image for projection
            _, binary = cv2.threshold(
                img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )
            
            # Invert so text is white (foreground)
            binary = cv2.bitwise_not(binary)
            
            # Test range of angles
            angle_range = np.arange(-self.max_angle/4, self.max_angle/4, 0.5)
            projection_scores = []
            
            for test_angle in angle_range:
                # Rotate image by test angle
                center = (width // 2, height // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, test_angle, 1.0)
                
                rotated = cv2.warpAffine(
                    binary, rotation_matrix, (width, height),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )
                
                # Calculate horizontal projection
                horizontal_proj = np.sum(rotated, axis=1)
                
                # Score based on projection variance (higher = more aligned text lines)
                score = np.var(horizontal_proj)
                projection_scores.append(score)
            
            # Find angle with maximum projection variance
            max_idx = np.argmax(projection_scores)
            best_angle = angle_range[max_idx]
            max_score = projection_scores[max_idx]
            
            # Calculate confidence based on score distinctiveness
            scores_array = np.array(projection_scores)
            mean_score = np.mean(scores_array)
            confidence = min((max_score - mean_score) / mean_score, 1.0) if mean_score > 0 else 0.0
            
            notes.append(f"Projection: tested {len(angle_range)} angles")
            notes.append(f"Best angle: {best_angle:.2f}° (score: {max_score:.0f})")
            
            return SkewDetectionResult(
                angle_degrees=float(best_angle),
                confidence=confidence,
                method='projection',
                detected_lines=len(angle_range),  # Number of angles tested
                quality_score=confidence,
                is_reliable=confidence > 0.3,
                analysis_notes=[]
            )
            
        except Exception as e:
            logger.debug(f"Projection skew detection failed: {e}")
            return SkewDetectionResult(0.0, 0.0, 'projection', 0, 0.0, False, [])
    
    def _detect_skew_combined(self, img_array: np.ndarray,
                             notes: List[str]) -> SkewDetectionResult:
        """Detect skew using combined Hough and projection methods"""
        try:
            # Get results from both methods
            hough_result = self._detect_skew_hough(img_array, notes)
            projection_result = self._detect_skew_projection(img_array, notes)
            
            notes.append("Combined method: averaging Hough and projection results")
            
            # Weight results by confidence
            hough_weight = hough_result.confidence
            projection_weight = projection_result.confidence
            total_weight = hough_weight + projection_weight
            
            if total_weight == 0:
                return SkewDetectionResult(0.0, 0.0, 'combined', 0, 0.0, False, [])
            
            # Weighted average of angles
            combined_angle = (
                hough_result.angle_degrees * hough_weight +
                projection_result.angle_degrees * projection_weight
            ) / total_weight
            
            # Combined confidence (average with bonus for agreement)
            angle_agreement = 1.0 - abs(hough_result.angle_degrees - projection_result.angle_degrees) / 10.0
            angle_agreement = max(0.0, angle_agreement)
            
            combined_confidence = (hough_result.confidence + projection_result.confidence) / 2
            combined_confidence *= (0.5 + 0.5 * angle_agreement)  # Bonus for agreement
            
            # Combined quality score
            quality_score = max(hough_result.quality_score, projection_result.quality_score)
            
            notes.append(f"Combined result: {combined_angle:.2f}° "
                        f"(Hough: {hough_result.angle_degrees:.2f}°, "
                        f"Projection: {projection_result.angle_degrees:.2f}°)")
            
            return SkewDetectionResult(
                angle_degrees=float(combined_angle),
                confidence=combined_confidence,
                method='combined',
                detected_lines=hough_result.detected_lines + projection_result.detected_lines,
                quality_score=quality_score,
                is_reliable=combined_confidence > self.confidence_threshold,
                analysis_notes=[]
            )
            
        except Exception as e:
            logger.debug(f"Combined skew detection failed: {e}")
            return SkewDetectionResult(0.0, 0.0, 'combined', 0, 0.0, False, [])
    
    def _rotate_image(self, img_array: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by specified angle with quality preservation"""
        try:
            height, width = img_array.shape
            
            # Calculate rotation matrix
            center = (width // 2, height // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            
            # Calculate new image dimensions to fit rotated content
            cos = np.abs(rotation_matrix[0, 0])
            sin = np.abs(rotation_matrix[0, 1])
            
            new_width = int((height * sin) + (width * cos))
            new_height = int((height * cos) + (width * sin))
            
            # Adjust rotation matrix for new image size
            rotation_matrix[0, 2] += (new_width / 2) - center[0]
            rotation_matrix[1, 2] += (new_height / 2) - center[1]
            
            # Apply rotation with high-quality interpolation
            rotated = cv2.warpAffine(
                img_array,
                rotation_matrix,
                (new_width, new_height),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=255  # White background
            )
            
            return rotated
            
        except Exception as e:
            logger.error(f"Image rotation failed: {e}")
            return img_array  # Return original on failure
    
    def process_document_pages(self,
                              pages: List[Union[np.ndarray, Image.Image]],
                              method: str = 'combined',
                              consistent_angle: bool = True) -> List[Tuple[np.ndarray, DeskewingResult]]:
        """
        Process multiple document pages with optional consistency enforcement
        
        Args:
            pages: List of images to process
            method: Skew detection method
            consistent_angle: If True, use same angle for all pages
            
        Returns:
            List of (deskewed_image, result) tuples
        """
        if not pages:
            return []
        
        logger.info(f"Processing {len(pages)} pages for deskewing")
        
        results = []
        consistent_skew = None
        
        # First pass: detect skew for all pages
        skew_detections = []
        for i, page in enumerate(pages):
            try:
                skew_result = self.detect_skew(page, method)
                skew_detections.append(skew_result)
                logger.debug(f"Page {i+1}: {skew_result.angle_degrees:.2f}° "
                           f"(conf: {skew_result.confidence:.2f})")
            except Exception as e:
                logger.error(f"Skew detection failed for page {i+1}: {e}")
                skew_detections.append(None)
        
        # Calculate consistent angle if requested
        if consistent_angle:
            valid_angles = [
                s.angle_degrees for s in skew_detections 
                if s and s.is_reliable
            ]
            if valid_angles:
                consistent_skew = np.median(valid_angles)
                logger.info(f"Using consistent angle: {consistent_skew:.2f}° "
                           f"(from {len(valid_angles)} reliable detections)")
        
        # Second pass: apply deskewing
        for i, (page, skew_result) in enumerate(zip(pages, skew_detections)):
            try:
                if consistent_angle and consistent_skew is not None:
                    # Use consistent angle
                    mock_result = SkewDetectionResult(
                        consistent_skew, 0.8, 'consistent', 1, 0.8, True, []
                    )
                    deskewed, result = self.deskew_image(page, mock_result, method)
                else:
                    # Use individual detection
                    deskewed, result = self.deskew_image(page, skew_result, method)
                
                results.append((deskewed, result))
                
            except Exception as e:
                logger.error(f"Deskewing failed for page {i+1}: {e}")
                # Add original image with failed result
                img_array = self._prepare_image(page)
                failed_result = DeskewingResult(
                    0.0, 0.0, False, 'failed', 0.0, 0.0, (0, 0), 0.0
                )
                results.append((img_array, failed_result))
        
        successful = sum(1 for _, r in results if r.rotation_applied)
        logger.info(f"Deskewing complete: {successful}/{len(pages)} pages corrected")
        
        return results


def create_deskewing_processor(angle_threshold: float = 0.1) -> DeskewingProcessor:
    """Factory function to create deskewing processor"""
    return DeskewingProcessor(angle_threshold=angle_threshold)