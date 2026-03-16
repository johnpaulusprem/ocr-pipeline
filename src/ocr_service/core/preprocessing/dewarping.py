"""
Document dewarping processor for perspective correction of camera shots.
Handles curved documents, perspective distortion, and camera angle corrections.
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
class WarpDetection:
    """Result of document warp detection"""
    has_perspective_distortion: bool
    corner_points: Optional[np.ndarray]  # 4 corner points if detected
    confidence: float
    warp_severity: float  # 0.0 = no warp, 1.0 = severe warp
    detection_method: str
    page_bounds: Optional[Tuple[int, int, int, int]]  # (x, y, w, h)
    analysis_notes: List[str]


@dataclass
class DewarpingResult:
    """Result of dewarping operation"""
    correction_applied: bool
    original_corners: Optional[np.ndarray]
    corrected_corners: Optional[np.ndarray]
    transformation_matrix: Optional[np.ndarray]
    warp_reduction: float  # 0.0-1.0 improvement score
    output_dimensions: Tuple[int, int]
    processing_time: float
    method_used: str
    quality_score: float


class DewarpingProcessor:
    """
    Professional document dewarping for camera-captured medical documents.
    Corrects perspective distortion and curved document surfaces.
    """
    
    def __init__(self,
                 min_contour_area: int = 10000,
                 epsilon_factor: float = 0.02,
                 gaussian_blur_kernel: int = 5,
                 canny_low: int = 50,
                 canny_high: int = 200):
        """
        Initialize dewarping processor
        
        Args:
            min_contour_area: Minimum contour area for document detection
            epsilon_factor: Contour approximation accuracy factor
            gaussian_blur_kernel: Gaussian blur kernel size for preprocessing
            canny_low: Low threshold for Canny edge detection
            canny_high: High threshold for Canny edge detection
        """
        self.min_contour_area = min_contour_area
        self.epsilon_factor = epsilon_factor
        self.gaussian_blur_kernel = gaussian_blur_kernel
        self.canny_low = canny_low
        self.canny_high = canny_high
        
        # Quality thresholds
        self.min_confidence_threshold = 0.6
        self.min_warp_severity = 0.1  # Only dewarp if warp is significant
        
        logger.debug("Dewarping processor initialized")
    
    def detect_document_warp(self, 
                           image: Union[np.ndarray, Image.Image],
                           method: str = 'contour') -> WarpDetection:
        """
        Detect document warping and perspective distortion
        
        Args:
            image: Input image (PIL Image or numpy array)
            method: Detection method ('contour', 'line', 'combined')
            
        Returns:
            WarpDetection result with corner points and confidence
        """
        try:
            img_array = self._prepare_image(image)
            
            analysis_notes = []
            
            if method == 'contour':
                result = self._detect_warp_by_contour(img_array, analysis_notes)
            elif method == 'line':
                result = self._detect_warp_by_lines(img_array, analysis_notes)
            elif method == 'combined':
                result = self._detect_warp_combined(img_array, analysis_notes)
            else:
                raise ValueError(f"Unknown detection method: {method}")
            
            result.analysis_notes = analysis_notes
            
            logger.debug(f"Warp detection ({method}): distortion={result.has_perspective_distortion}, "
                        f"confidence={result.confidence:.2f}, severity={result.warp_severity:.2f}")
            
            return result
            
        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise EngineFailureException(
                engine_name="warp_detector",
                message=f"Warp detection failed: {str(e)}",
                context={"method": method}
            )
    
    def dewarp_document(self,
                       image: Union[np.ndarray, Image.Image],
                       warp_detection: Optional[WarpDetection] = None,
                       target_aspect_ratio: Optional[float] = None) -> Tuple[np.ndarray, DewarpingResult]:
        """
        Apply dewarping correction to document image
        
        Args:
            image: Input image to dewarp
            warp_detection: Pre-detected warp result (will detect if None)
            target_aspect_ratio: Target aspect ratio (e.g., 8.5/11 for US Letter)
            
        Returns:
            Tuple of (dewarped_image, dewarping_result)
        """
        import time
        start_time = time.time()
        
        try:
            img_array = self._prepare_image(image)
            original_shape = img_array.shape
            
            # Detect warp if not provided
            if warp_detection is None:
                warp_detection = self.detect_document_warp(img_array)
            
            # Check if dewarping is needed
            if (not warp_detection.has_perspective_distortion or
                warp_detection.confidence < self.min_confidence_threshold or
                warp_detection.warp_severity < self.min_warp_severity):
                
                processing_time = time.time() - start_time
                
                return img_array, DewarpingResult(
                    correction_applied=False,
                    original_corners=warp_detection.corner_points,
                    corrected_corners=None,
                    transformation_matrix=None,
                    warp_reduction=0.0,
                    output_dimensions=(img_array.shape[1], img_array.shape[0]),
                    processing_time=processing_time,
                    method_used=warp_detection.detection_method,
                    quality_score=0.0
                )
            
            # Apply perspective correction
            dewarped_image, transform_matrix, output_corners = self._apply_perspective_correction(
                img_array, warp_detection.corner_points, target_aspect_ratio
            )
            
            # Calculate quality metrics
            processing_time = time.time() - start_time
            warp_reduction = self._calculate_warp_reduction(
                warp_detection, dewarped_image
            )
            quality_score = self._calculate_quality_score(
                img_array, dewarped_image, warp_reduction
            )
            
            result = DewarpingResult(
                correction_applied=True,
                original_corners=warp_detection.corner_points,
                corrected_corners=output_corners,
                transformation_matrix=transform_matrix,
                warp_reduction=warp_reduction,
                output_dimensions=(dewarped_image.shape[1], dewarped_image.shape[0]),
                processing_time=processing_time,
                method_used=warp_detection.detection_method,
                quality_score=quality_score
            )
            
            logger.info(f"Dewarping applied: reduction={warp_reduction:.2f}, "
                       f"quality={quality_score:.2f} ({processing_time:.3f}s)")
            
            return dewarped_image, result
            
        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise EngineFailureException(
                engine_name="dewarping_processor",
                message=f"Dewarping failed: {str(e)}",
                context={"has_detection": warp_detection is not None}
            )
    
    def _prepare_image(self, image: Union[np.ndarray, Image.Image]) -> np.ndarray:
        """Convert image to grayscale numpy array for processing"""
        if isinstance(image, Image.Image):
            if image.mode != 'L':
                image = image.convert('L')
            img_array = np.array(image)
        elif isinstance(image, np.ndarray):
            if len(image.shape) == 3:
                img_array = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                img_array = image.copy()
        else:
            raise DocumentInvalidException(
                f"Unsupported image type: {type(image)}"
            )
        
        return img_array
    
    def _detect_warp_by_contour(self, img_array: np.ndarray, 
                               notes: List[str]) -> WarpDetection:
        """Detect document boundaries using contour analysis"""
        try:
            height, width = img_array.shape
            
            # Preprocessing
            blurred = cv2.GaussianBlur(img_array, 
                                     (self.gaussian_blur_kernel, self.gaussian_blur_kernel), 0)
            
            # Edge detection
            edges = cv2.Canny(blurred, self.canny_low, self.canny_high)
            
            # Morphological operations to close gaps
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            
            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if not contours:
                notes.append("No contours found")
                return self._create_no_warp_detection(width, height)
            
            # Find the largest contour that could be the document
            valid_contours = [c for c in contours if cv2.contourArea(c) > self.min_contour_area]
            
            if not valid_contours:
                notes.append(f"No contours larger than {self.min_contour_area} pixels")
                return self._create_no_warp_detection(width, height)
            
            # Get the largest contour
            document_contour = max(valid_contours, key=cv2.contourArea)
            contour_area = cv2.contourArea(document_contour)
            
            notes.append(f"Document contour area: {contour_area:.0f} pixels")
            
            # Approximate contour to polygon
            epsilon = self.epsilon_factor * cv2.arcLength(document_contour, True)
            approx_contour = cv2.approxPolyDP(document_contour, epsilon, True)
            
            # We need exactly 4 corners for perspective correction
            if len(approx_contour) != 4:
                notes.append(f"Contour has {len(approx_contour)} points, need 4 for rectangle")
                
                # Try to force a 4-point approximation
                corner_points = self._force_four_corners(document_contour, width, height)
                if corner_points is None:
                    return self._create_no_warp_detection(width, height)
            else:
                corner_points = approx_contour.reshape(4, 2).astype(np.float32)
            
            # Order corners: top-left, top-right, bottom-right, bottom-left
            ordered_corners = self._order_corners(corner_points)
            
            # Calculate confidence and warp severity
            confidence = self._calculate_contour_confidence(
                ordered_corners, width, height, contour_area
            )
            warp_severity = self._calculate_warp_severity(ordered_corners, width, height)
            
            has_distortion = (confidence >= self.min_confidence_threshold and 
                            warp_severity >= self.min_warp_severity)
            
            notes.append(f"Contour confidence: {confidence:.2f}, warp severity: {warp_severity:.2f}")
            
            # Calculate page bounds
            x, y, w, h = cv2.boundingRect(ordered_corners.astype(int))
            
            return WarpDetection(
                has_perspective_distortion=has_distortion,
                corner_points=ordered_corners,
                confidence=confidence,
                warp_severity=warp_severity,
                detection_method='contour',
                page_bounds=(x, y, w, h),
                analysis_notes=[]
            )
            
        except Exception as e:
            logger.debug(f"Contour warp detection failed: {e}")
            return self._create_no_warp_detection(img_array.shape[1], img_array.shape[0])
    
    def _detect_warp_by_lines(self, img_array: np.ndarray,
                             notes: List[str]) -> WarpDetection:
        """Detect document boundaries using line detection"""
        try:
            height, width = img_array.shape
            
            # Edge detection
            edges = cv2.Canny(img_array, self.canny_low, self.canny_high)
            
            # Hough line detection
            lines = cv2.HoughLinesP(
                edges, rho=1, theta=np.pi/180, threshold=100,
                minLineLength=min(width, height) // 4, maxLineGap=50
            )
            
            if lines is None or len(lines) < 4:
                notes.append("Insufficient lines detected for boundary detection")
                return self._create_no_warp_detection(width, height)
            
            # Separate horizontal and vertical lines
            horizontal_lines = []
            vertical_lines = []
            
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
                
                if abs(angle) < 45 or abs(angle) > 135:  # Horizontal-ish
                    horizontal_lines.append(line[0])
                else:  # Vertical-ish
                    vertical_lines.append(line[0])
            
            notes.append(f"Found {len(horizontal_lines)} horizontal, {len(vertical_lines)} vertical lines")
            
            # Need at least 2 of each for rectangle detection
            if len(horizontal_lines) < 2 or len(vertical_lines) < 2:
                notes.append("Insufficient horizontal/vertical lines for rectangle")
                return self._create_no_warp_detection(width, height)
            
            # Find document boundaries from lines
            corner_points = self._extract_corners_from_lines(
                horizontal_lines, vertical_lines, width, height
            )
            
            if corner_points is None:
                notes.append("Could not extract valid corners from lines")
                return self._create_no_warp_detection(width, height)
            
            # Calculate metrics
            confidence = 0.7  # Line-based detection is generally less confident
            warp_severity = self._calculate_warp_severity(corner_points, width, height)
            
            has_distortion = warp_severity >= self.min_warp_severity
            
            notes.append(f"Line-based detection: confidence={confidence:.2f}, warp={warp_severity:.2f}")
            
            # Calculate page bounds
            x, y, w, h = cv2.boundingRect(corner_points.astype(int))
            
            return WarpDetection(
                has_perspective_distortion=has_distortion,
                corner_points=corner_points,
                confidence=confidence,
                warp_severity=warp_severity,
                detection_method='line',
                page_bounds=(x, y, w, h),
                analysis_notes=[]
            )
            
        except Exception as e:
            logger.debug(f"Line warp detection failed: {e}")
            return self._create_no_warp_detection(width, height)
    
    def _detect_warp_combined(self, img_array: np.ndarray,
                             notes: List[str]) -> WarpDetection:
        """Combined warp detection using both contour and line methods"""
        
        # Get results from both methods
        contour_result = self._detect_warp_by_contour(img_array, notes)
        line_result = self._detect_warp_by_lines(img_array, notes)
        
        notes.append("Combined detection: averaging contour and line results")
        
        # Choose the better result based on confidence
        if contour_result.confidence > line_result.confidence:
            primary_result = contour_result
            secondary_result = line_result
        else:
            primary_result = line_result
            secondary_result = contour_result
        
        # Combine confidence scores
        combined_confidence = (primary_result.confidence * 0.7 + 
                             secondary_result.confidence * 0.3)
        
        # Use primary result's corners but combined confidence
        return WarpDetection(
            has_perspective_distortion=primary_result.has_perspective_distortion,
            corner_points=primary_result.corner_points,
            confidence=combined_confidence,
            warp_severity=primary_result.warp_severity,
            detection_method='combined',
            page_bounds=primary_result.page_bounds,
            analysis_notes=[]
        )
    
    def _create_no_warp_detection(self, width: int, height: int) -> WarpDetection:
        """Create a result indicating no warp was detected"""
        return WarpDetection(
            has_perspective_distortion=False,
            corner_points=None,
            confidence=0.0,
            warp_severity=0.0,
            detection_method='none',
            page_bounds=(0, 0, width, height),
            analysis_notes=[]
        )
    
    def _force_four_corners(self, contour: np.ndarray, 
                           width: int, height: int) -> Optional[np.ndarray]:
        """Force a contour to have exactly 4 corner points"""
        try:
            # Get convex hull
            hull = cv2.convexHull(contour)
            
            # Use Douglas-Peucker algorithm with increasing epsilon until we get 4 points
            for epsilon_mult in [0.01, 0.02, 0.03, 0.05, 0.1]:
                epsilon = epsilon_mult * cv2.arcLength(hull, True)
                approx = cv2.approxPolyDP(hull, epsilon, True)
                
                if len(approx) == 4:
                    return approx.reshape(4, 2).astype(np.float32)
                elif len(approx) < 4:
                    # Too aggressive, use previous result or fallback
                    break
            
            # Fallback: use bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            return np.array([
                [x, y],           # top-left
                [x + w, y],       # top-right
                [x + w, y + h],   # bottom-right
                [x, y + h]        # bottom-left
            ], dtype=np.float32)
            
        except Exception:
            return None
    
    def _order_corners(self, corners: np.ndarray) -> np.ndarray:
        """Order corner points as: top-left, top-right, bottom-right, bottom-left"""
        
        # Calculate center point
        center_x = np.mean(corners[:, 0])
        center_y = np.mean(corners[:, 1])
        
        # Sort by polar angle from center
        def angle_from_center(point):
            return math.atan2(point[1] - center_y, point[0] - center_x)
        
        # Sort corners by angle (starting from top-left quadrant)
        corners_with_angles = [(corner, angle_from_center(corner)) for corner in corners]
        corners_with_angles.sort(key=lambda x: x[1])
        
        # Extract sorted corners
        sorted_corners = np.array([corner for corner, _ in corners_with_angles])
        
        # Ensure proper ordering: top-left, top-right, bottom-right, bottom-left
        # Find top-left (minimum sum of coordinates)
        sum_coords = np.sum(sorted_corners, axis=1)
        top_left_idx = np.argmin(sum_coords)
        
        # Reorder starting from top-left
        ordered = np.roll(sorted_corners, -top_left_idx, axis=0)
        
        return ordered.astype(np.float32)
    
    def _calculate_contour_confidence(self, corners: np.ndarray, 
                                    width: int, height: int,
                                    contour_area: float) -> float:
        """Calculate confidence score for contour detection"""
        try:
            # Check if corners form a reasonable rectangle
            # Calculate side lengths
            side_lengths = []
            for i in range(4):
                p1 = corners[i]
                p2 = corners[(i + 1) % 4]
                length = np.linalg.norm(p2 - p1)
                side_lengths.append(length)
            
            # Check rectangle properties
            horizontal_sides = [side_lengths[0], side_lengths[2]]  # top, bottom
            vertical_sides = [side_lengths[1], side_lengths[3]]    # right, left
            
            # Calculate ratios for rectangular shape validation
            h_ratio = min(horizontal_sides) / max(horizontal_sides) if max(horizontal_sides) > 0 else 0
            v_ratio = min(vertical_sides) / max(vertical_sides) if max(vertical_sides) > 0 else 0
            
            shape_score = (h_ratio + v_ratio) / 2  # Higher = more rectangular
            
            # Check area ratio
            rect_area = width * height
            area_ratio = contour_area / rect_area if rect_area > 0 else 0
            
            # Area should be significant but not the entire image
            area_score = min(area_ratio, 1.0) if 0.1 <= area_ratio <= 0.9 else 0.3
            
            # Check if corners are within reasonable bounds
            bounds_score = 1.0
            for corner in corners:
                x, y = corner
                if x < 0 or x >= width or y < 0 or y >= height:
                    bounds_score *= 0.5
            
            # Combined confidence
            confidence = (shape_score * 0.5 + area_score * 0.3 + bounds_score * 0.2)
            
            return min(confidence, 1.0)
            
        except Exception:
            return 0.0
    
    def _calculate_warp_severity(self, corners: np.ndarray, 
                               width: int, height: int) -> float:
        """Calculate how severely the document is warped"""
        try:
            # Create ideal rectangle corners
            ideal_corners = np.array([
                [0, 0],           # top-left
                [width, 0],       # top-right
                [width, height],  # bottom-right
                [0, height]       # bottom-left
            ], dtype=np.float32)
            
            # Scale detected corners to same coordinate system
            # Find bounding box of detected corners
            x_min, y_min = np.min(corners, axis=0)
            x_max, y_max = np.max(corners, axis=0)
            
            detected_width = x_max - x_min
            detected_height = y_max - y_min
            
            if detected_width <= 0 or detected_height <= 0:
                return 0.0
            
            # Normalize detected corners to [0, width] x [0, height]
            normalized_corners = corners.copy()
            normalized_corners[:, 0] = (corners[:, 0] - x_min) * width / detected_width
            normalized_corners[:, 1] = (corners[:, 1] - y_min) * height / detected_height
            
            # Calculate deviation from ideal rectangle
            deviations = np.linalg.norm(normalized_corners - ideal_corners, axis=1)
            avg_deviation = np.mean(deviations)
            
            # Normalize deviation by image diagonal
            image_diagonal = math.sqrt(width * width + height * height)
            normalized_deviation = avg_deviation / image_diagonal
            
            # Convert to 0-1 severity scale
            severity = min(normalized_deviation * 2, 1.0)
            
            return severity
            
        except Exception:
            return 0.0
    
    def _extract_corners_from_lines(self, horizontal_lines: List, 
                                   vertical_lines: List,
                                   width: int, height: int) -> Optional[np.ndarray]:
        """Extract corner points from horizontal and vertical lines"""
        try:
            # Find extreme lines (top, bottom, left, right)
            top_line = min(horizontal_lines, key=lambda line: (line[1] + line[3]) / 2)
            bottom_line = max(horizontal_lines, key=lambda line: (line[1] + line[3]) / 2)
            left_line = min(vertical_lines, key=lambda line: (line[0] + line[2]) / 2)
            right_line = max(vertical_lines, key=lambda line: (line[0] + line[2]) / 2)
            
            # Calculate intersection points
            def line_intersection(line1, line2):
                """Calculate intersection of two lines"""
                x1, y1, x2, y2 = line1
                x3, y3, x4, y4 = line2
                
                denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
                if abs(denom) < 1e-6:  # Lines are parallel
                    return None
                
                px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
                py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
                
                return (px, py)
            
            # Find corner intersections
            top_left = line_intersection(top_line, left_line)
            top_right = line_intersection(top_line, right_line)
            bottom_right = line_intersection(bottom_line, right_line)
            bottom_left = line_intersection(bottom_line, left_line)
            
            corners = [top_left, top_right, bottom_right, bottom_left]
            
            # Validate all intersections were found
            if any(corner is None for corner in corners):
                return None
            
            # Convert to numpy array and validate bounds
            corner_points = np.array(corners, dtype=np.float32)
            
            # Check if corners are within reasonable bounds
            for corner in corner_points:
                x, y = corner
                if x < -width * 0.1 or x > width * 1.1 or y < -height * 0.1 or y > height * 1.1:
                    return None  # Corner too far outside image
            
            return corner_points
            
        except Exception:
            return None
    
    def _apply_perspective_correction(self, img_array: np.ndarray,
                                    corner_points: np.ndarray,
                                    target_aspect_ratio: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply perspective transformation to correct document distortion"""
        
        height, width = img_array.shape
        
        # Calculate output dimensions
        if target_aspect_ratio:
            # Use target aspect ratio
            if width / height > target_aspect_ratio:
                output_width = width
                output_height = int(width / target_aspect_ratio)
            else:
                output_width = int(height * target_aspect_ratio)
                output_height = height
        else:
            # Calculate dimensions from corner distances
            # Use the maximum width and height from the detected corners
            top_width = np.linalg.norm(corner_points[1] - corner_points[0])
            bottom_width = np.linalg.norm(corner_points[2] - corner_points[3])
            left_height = np.linalg.norm(corner_points[3] - corner_points[0])
            right_height = np.linalg.norm(corner_points[2] - corner_points[1])
            
            output_width = int(max(top_width, bottom_width))
            output_height = int(max(left_height, right_height))
        
        # Define destination points (perfect rectangle)
        dst_points = np.array([
            [0, 0],                               # top-left
            [output_width - 1, 0],               # top-right
            [output_width - 1, output_height - 1], # bottom-right
            [0, output_height - 1]               # bottom-left
        ], dtype=np.float32)
        
        # Calculate perspective transformation matrix
        transform_matrix = cv2.getPerspectiveTransform(corner_points, dst_points)
        
        # Apply transformation
        corrected_image = cv2.warpPerspective(
            img_array, transform_matrix, (output_width, output_height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255  # White background
        )
        
        return corrected_image, transform_matrix, dst_points
    
    def _calculate_warp_reduction(self, warp_detection: WarpDetection,
                                 dewarped_image: np.ndarray) -> float:
        """Calculate how much the warp was reduced by the correction"""
        
        # Simple heuristic: reduction is proportional to original warp severity
        # In practice, this could be enhanced with actual measurements
        
        original_severity = warp_detection.warp_severity
        
        # Assume good correction reduces warp by 70-90% of original severity
        reduction_factor = 0.8  # Could be made adaptive based on quality metrics
        
        return original_severity * reduction_factor
    
    def _calculate_quality_score(self, original: np.ndarray,
                                corrected: np.ndarray,
                                warp_reduction: float) -> float:
        """Calculate overall quality score for the dewarping operation"""
        
        try:
            # Text line straightness (simplified metric)
            corrected_edges = cv2.Canny(corrected, 50, 150)
            
            # Hough line detection on corrected image
            lines = cv2.HoughLines(corrected_edges, 1, np.pi/180, threshold=50)
            
            if lines is not None and len(lines) > 0:
                # Calculate how horizontal the lines are
                angles = []
                for line in lines[:20]:  # Limit for performance
                    rho, theta = line[0]
                    angle = math.degrees(theta) - 90
                    angles.append(abs(angle))
                
                avg_deviation = np.mean(angles)
                straightness_score = max(0, 1.0 - avg_deviation / 10.0)  # Normalize by 10 degrees
            else:
                straightness_score = 0.5  # Default if no lines detected
            
            # Combine metrics
            quality_score = (warp_reduction * 0.6 + straightness_score * 0.4)
            
            return min(quality_score, 1.0)
            
        except Exception:
            # Fallback to warp reduction only
            return warp_reduction


def create_dewarping_processor(min_contour_area: int = 10000) -> DewarpingProcessor:
    """Factory function to create dewarping processor"""
    return DewarpingProcessor(min_contour_area=min_contour_area)