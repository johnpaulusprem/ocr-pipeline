"""
Checkbox Detection Module for Healthcare OCR
Provides advanced checkbox detection and fill status analysis
for medical forms, consent forms, and questionnaires.
"""

import logging
from typing import Union, Optional, Tuple, Dict, Any, List
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from enum import Enum
import time

from ...core.exceptions import ImageProcessingError, ValidationError
from ...core.types import ProcessingResult

# Configure logging
logger = logging.getLogger(__name__)

class CheckboxType(Enum):
    SQUARE = "square"
    CIRCLE = "circle"
    ROUNDED_SQUARE = "rounded_square"
    DIAMOND = "diamond"
    CUSTOM = "custom"

class FillType(Enum):
    EMPTY = "empty"
    CHECKED = "checked"  # ✓ mark
    CROSSED = "crossed"  # X mark
    FILLED = "filled"    # Solid fill
    PARTIAL = "partial"  # Partially marked
    UNCLEAR = "unclear"  # Ambiguous marking

class CheckboxStyle(Enum):
    OUTLINED = "outlined"      # Just border
    FILLED_BACKGROUND = "filled_background"  # Pre-filled background
    HATCHED = "hatched"       # Cross-hatched pattern
    DOTTED = "dotted"         # Dotted border

@dataclass
class DetectedCheckbox:
    """Represents a detected checkbox"""
    checkbox_id: int
    checkbox_type: CheckboxType
    checkbox_style: CheckboxStyle
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    fill_type: FillType
    fill_confidence: float
    border_confidence: float
    size_category: str  # 'small', 'medium', 'large'
    associated_text: Optional[str]  # Text near the checkbox
    text_bbox: Optional[Tuple[int, int, int, int]]  # Bounding box of associated text
    properties: Dict[str, Any]

@dataclass
class CheckboxGroup:
    """Represents a group of related checkboxes (e.g., multiple choice)"""
    group_id: int
    checkboxes: List[DetectedCheckbox]
    group_type: str  # 'single_choice', 'multiple_choice', 'rating_scale'
    bounding_box: Tuple[int, int, int, int]  # Overall group bounds
    title_text: Optional[str]
    selection_pattern: str  # 'exclusive', 'inclusive', 'scale'
    consistency_score: float  # How consistent the checkboxes are in style/size

@dataclass
class CheckboxDetectionResult:
    """Results of checkbox detection analysis"""
    checkboxes: List[DetectedCheckbox]
    checkbox_groups: List[CheckboxGroup]
    total_checkboxes: int
    filled_checkboxes: int
    empty_checkboxes: int
    unclear_checkboxes: int
    processing_time: float
    detection_confidence: float
    analysis_details: Dict[str, Any]

class CheckboxDetector:
    """
    Advanced checkbox detection processor for healthcare documents.
    Identifies various checkbox types and analyzes their fill status.
    """

    def __init__(self):
        """Initialize the checkbox detector"""
        self.logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        
        # Detection parameters
        self.detection_params = {
            'min_checkbox_size': 8,
            'max_checkbox_size': 60,
            'size_variation_tolerance': 0.3,  # 30% variation allowed
            'aspect_ratio_tolerance': 0.4,   # How far from square is acceptable
            'fill_threshold': 0.2,           # Minimum fill to consider "marked"
            'border_thickness_tolerance': 0.2,
            'text_association_distance': 100,  # Max distance for text association
            'grouping_distance': 50,         # Max distance between related checkboxes
        }
        
        # Checkbox recognition templates
        self.shape_descriptors = {
            CheckboxType.SQUARE: {'min_vertices': 4, 'max_vertices': 6, 'circularity_max': 0.7},
            CheckboxType.CIRCLE: {'min_vertices': 8, 'max_vertices': 20, 'circularity_min': 0.7},
            CheckboxType.ROUNDED_SQUARE: {'min_vertices': 6, 'max_vertices': 12, 'circularity_range': (0.4, 0.7)},
            CheckboxType.DIAMOND: {'min_vertices': 4, 'max_vertices': 6, 'rotation_angle': 45},
        }

    def detect_checkboxes(self, image: Union[np.ndarray, Image.Image]) -> CheckboxDetectionResult:
        """
        Detect checkboxes and analyze their fill status
        
        Args:
            image: Input document image
            
        Returns:
            CheckboxDetectionResult: Comprehensive checkbox detection results
            
        Raises:
            ImageProcessingError: If checkbox detection fails
        """
        try:
            start_time = time.time()
            
            # Convert to numpy array if needed
            if isinstance(image, Image.Image):
                image_array = np.array(image)
            else:
                image_array = image.copy()
                
            # Convert to grayscale for analysis
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array.copy()
            
            # Preprocess image for checkbox detection
            processed_image = self._preprocess_for_checkbox_detection(gray)
            
            # Detect potential checkbox shapes
            checkbox_candidates = self._detect_checkbox_candidates(processed_image, gray)
            
            # Filter and classify checkboxes
            validated_checkboxes = self._validate_and_classify_checkboxes(
                checkbox_candidates, gray, processed_image
            )
            
            # Analyze fill status for each checkbox
            analyzed_checkboxes = self._analyze_checkbox_fill_status(validated_checkboxes, gray)
            
            # Associate checkboxes with nearby text
            checkboxes_with_text = self._associate_checkbox_text(analyzed_checkboxes, gray)
            
            # Group related checkboxes
            checkbox_groups = self._group_related_checkboxes(checkboxes_with_text, gray.shape)
            
            # Calculate statistics
            total_checkboxes = len(checkboxes_with_text)
            filled_checkboxes = len([cb for cb in checkboxes_with_text 
                                   if cb.fill_type in [FillType.CHECKED, FillType.CROSSED, FillType.FILLED]])
            empty_checkboxes = len([cb for cb in checkboxes_with_text if cb.fill_type == FillType.EMPTY])
            unclear_checkboxes = len([cb for cb in checkboxes_with_text 
                                    if cb.fill_type in [FillType.PARTIAL, FillType.UNCLEAR]])
            
            # Calculate detection confidence
            detection_confidence = self._calculate_detection_confidence(
                checkboxes_with_text, checkbox_groups
            )
            
            processing_time = time.time() - start_time
            
            # Create analysis details
            analysis_details = {
                'candidates_found': len(checkbox_candidates),
                'validated_checkboxes': len(validated_checkboxes),
                'checkboxes_with_text': len([cb for cb in checkboxes_with_text if cb.associated_text]),
                'checkbox_groups_found': len(checkbox_groups),
                'avg_checkbox_size': np.mean([cb.bounding_box[2] * cb.bounding_box[3] 
                                            for cb in checkboxes_with_text]) if checkboxes_with_text else 0,
                'size_categories': self._analyze_size_distribution(checkboxes_with_text),
                'type_distribution': self._analyze_type_distribution(checkboxes_with_text),
            }
            
            result = CheckboxDetectionResult(
                checkboxes=checkboxes_with_text,
                checkbox_groups=checkbox_groups,
                total_checkboxes=total_checkboxes,
                filled_checkboxes=filled_checkboxes,
                empty_checkboxes=empty_checkboxes,
                unclear_checkboxes=unclear_checkboxes,
                processing_time=processing_time,
                detection_confidence=detection_confidence,
                analysis_details=analysis_details
            )
            
            self.logger.info(f"Checkbox detection completed: {total_checkboxes} checkboxes found, "
                           f"{filled_checkboxes} filled, {empty_checkboxes} empty, "
                           f"confidence={detection_confidence:.3f}")
            
            return result
            
        except Exception as e:
            raise ImageProcessingError(f"Checkbox detection failed: {str(e)}")

    def _preprocess_for_checkbox_detection(self, gray: np.ndarray) -> np.ndarray:
        """Preprocess image for optimal checkbox detection"""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Adaptive threshold to handle varying lighting conditions
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Remove very small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        return cleaned

    def _detect_checkbox_candidates(self, binary_image: np.ndarray, 
                                  gray: np.ndarray) -> List[Dict[str, Any]]:
        """Detect potential checkbox shapes using contour analysis"""
        # Find contours
        contours, hierarchy = cv2.findContours(
            binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        candidates = []
        min_size = self.detection_params['min_checkbox_size']
        max_size = self.detection_params['max_checkbox_size']
        aspect_tolerance = self.detection_params['aspect_ratio_tolerance']
        
        for i, contour in enumerate(contours):
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            
            # Filter by size
            if not (min_size <= w <= max_size and min_size <= h <= max_size):
                continue
            
            # Filter by aspect ratio (should be roughly square)
            aspect_ratio = w / max(h, 1)
            if not (1 - aspect_tolerance <= aspect_ratio <= 1 + aspect_tolerance):
                continue
            
            # Filter by area ratio (contour area vs bounding box area)
            bbox_area = w * h
            area_ratio = area / max(bbox_area, 1)
            if area_ratio < 0.3:  # Too sparse
                continue
            
            # Analyze shape properties
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            
            # Approximate contour to polygon
            epsilon = 0.02 * perimeter
            approx = cv2.approxPolyDP(contour, epsilon, True)
            vertices = len(approx)
            
            # Calculate additional geometric properties
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / max(hull_area, 1) if hull_area > 0 else 0
            
            candidate = {
                'contour': contour,
                'bbox': (x, y, w, h),
                'area': area,
                'perimeter': perimeter,
                'circularity': circularity,
                'vertices': vertices,
                'approx_contour': approx,
                'aspect_ratio': aspect_ratio,
                'area_ratio': area_ratio,
                'solidity': solidity,
                'hierarchy_index': i
            }
            
            candidates.append(candidate)
        
        return candidates

    def _validate_and_classify_checkboxes(self, candidates: List[Dict[str, Any]], 
                                        gray: np.ndarray, 
                                        binary: np.ndarray) -> List[Dict[str, Any]]:
        """Validate checkbox candidates and classify their type and style"""
        validated_checkboxes = []
        checkbox_id = 0
        
        for candidate in candidates:
            # Classify checkbox type based on shape
            checkbox_type = self._classify_checkbox_type(candidate)
            if checkbox_type == CheckboxType.CUSTOM:
                continue  # Skip unrecognizable shapes
            
            # Analyze checkbox style
            checkbox_style = self._analyze_checkbox_style(candidate, gray, binary)
            
            # Calculate border confidence
            border_confidence = self._calculate_border_confidence(candidate, binary)
            
            # Determine size category
            w, h = candidate['bbox'][2], candidate['bbox'][3]
            size_category = self._categorize_checkbox_size(max(w, h))
            
            # Additional validation checks
            if not self._passes_validation_checks(candidate, checkbox_type, border_confidence):
                continue
            
            validated_checkbox = {
                'checkbox_id': checkbox_id,
                'checkbox_type': checkbox_type,
                'checkbox_style': checkbox_style,
                'bbox': candidate['bbox'],
                'contour': candidate['contour'],
                'border_confidence': border_confidence,
                'size_category': size_category,
                'geometric_properties': {
                    'area': candidate['area'],
                    'circularity': candidate['circularity'],
                    'vertices': candidate['vertices'],
                    'solidity': candidate['solidity']
                }
            }
            
            validated_checkboxes.append(validated_checkbox)
            checkbox_id += 1
        
        return validated_checkboxes

    def _classify_checkbox_type(self, candidate: Dict[str, Any]) -> CheckboxType:
        """Classify the type of checkbox based on geometric properties"""
        circularity = candidate['circularity']
        vertices = candidate['vertices']
        
        # Circle detection
        if circularity >= self.shape_descriptors[CheckboxType.CIRCLE]['circularity_min']:
            if vertices >= self.shape_descriptors[CheckboxType.CIRCLE]['min_vertices']:
                return CheckboxType.CIRCLE
        
        # Square detection
        if vertices <= self.shape_descriptors[CheckboxType.SQUARE]['max_vertices']:
            if circularity <= self.shape_descriptors[CheckboxType.SQUARE]['circularity_max']:
                return CheckboxType.SQUARE
        
        # Rounded square detection
        circ_range = self.shape_descriptors[CheckboxType.ROUNDED_SQUARE]['circularity_range']
        if (circ_range[0] <= circularity <= circ_range[1] and
            self.shape_descriptors[CheckboxType.ROUNDED_SQUARE]['min_vertices'] <= vertices <= 
            self.shape_descriptors[CheckboxType.ROUNDED_SQUARE]['max_vertices']):
            return CheckboxType.ROUNDED_SQUARE
        
        return CheckboxType.CUSTOM

    def _analyze_checkbox_style(self, candidate: Dict[str, Any], 
                               gray: np.ndarray, binary: np.ndarray) -> CheckboxStyle:
        """Analyze the style of the checkbox (outlined, filled, etc.)"""
        x, y, w, h = candidate['bbox']
        roi_gray = gray[y:y+h, x:x+w]
        roi_binary = binary[y:y+h, x:x+w]
        
        # Analyze border vs interior content
        border_thickness = max(1, min(w, h) // 8)
        
        # Extract border region
        border_mask = np.zeros_like(roi_binary)
        border_mask[:border_thickness, :] = 1  # Top
        border_mask[-border_thickness:, :] = 1  # Bottom
        border_mask[:, :border_thickness] = 1  # Left
        border_mask[:, -border_thickness:] = 1  # Right
        
        # Extract interior region
        interior_mask = 1 - border_mask
        
        # Calculate content ratios
        border_content = np.sum(roi_binary * border_mask) / max(np.sum(border_mask), 1)
        interior_content = np.sum(roi_binary * interior_mask) / max(np.sum(interior_mask), 1)
        
        # Classify style based on content distribution
        if border_content > interior_content * 2:
            return CheckboxStyle.OUTLINED
        elif interior_content > 0.7 * 255:  # High interior content
            return CheckboxStyle.FILLED_BACKGROUND
        elif self._has_hatched_pattern(roi_binary):
            return CheckboxStyle.HATCHED
        else:
            return CheckboxStyle.OUTLINED  # Default

    def _analyze_checkbox_fill_status(self, checkboxes: List[Dict[str, Any]], 
                                    gray: np.ndarray) -> List[DetectedCheckbox]:
        """Analyze the fill status of each checkbox"""
        analyzed_checkboxes = []
        
        for checkbox_data in checkboxes:
            x, y, w, h = checkbox_data['bbox']
            roi_gray = gray[y:y+h, x:x+w]
            
            # Analyze fill type and confidence
            fill_type, fill_confidence = self._determine_fill_type(roi_gray, checkbox_data)
            
            # Create DetectedCheckbox object
            detected_checkbox = DetectedCheckbox(
                checkbox_id=checkbox_data['checkbox_id'],
                checkbox_type=checkbox_data['checkbox_type'],
                checkbox_style=checkbox_data['checkbox_style'],
                bounding_box=checkbox_data['bbox'],
                fill_type=fill_type,
                fill_confidence=fill_confidence,
                border_confidence=checkbox_data['border_confidence'],
                size_category=checkbox_data['size_category'],
                associated_text=None,  # Will be filled later
                text_bbox=None,
                properties={
                    'geometric_properties': checkbox_data['geometric_properties'],
                    'roi_stats': self._calculate_roi_statistics(roi_gray)
                }
            )
            
            analyzed_checkboxes.append(detected_checkbox)
        
        return analyzed_checkboxes

    def _determine_fill_type(self, roi_gray: np.ndarray, 
                           checkbox_data: Dict[str, Any]) -> Tuple[FillType, float]:
        """Determine the type of fill and confidence"""
        if roi_gray.size == 0:
            return FillType.EMPTY, 0.0
        
        h, w = roi_gray.shape
        
        # Create masks for different regions
        center_region = roi_gray[h//4:3*h//4, w//4:3*w//4] if h > 8 and w > 8 else roi_gray
        
        # Calculate content metrics
        total_pixels = roi_gray.size
        dark_pixels = np.sum(roi_gray < 128)
        dark_ratio = dark_pixels / total_pixels
        
        # Center region analysis
        center_pixels = center_region.size
        center_dark_pixels = np.sum(center_region < 128) if center_pixels > 0 else 0
        center_dark_ratio = center_dark_pixels / max(center_pixels, 1)
        
        # Analyze fill patterns
        if center_dark_ratio < 0.1:
            return FillType.EMPTY, 1.0 - center_dark_ratio
        
        elif center_dark_ratio > 0.8:
            return FillType.FILLED, center_dark_ratio
        
        elif 0.1 <= center_dark_ratio <= 0.8:
            # Check for specific patterns
            if self._has_check_mark_pattern(roi_gray):
                return FillType.CHECKED, 0.8
            elif self._has_cross_pattern(roi_gray):
                return FillType.CROSSED, 0.8
            elif 0.3 <= center_dark_ratio <= 0.7:
                return FillType.PARTIAL, center_dark_ratio
            else:
                return FillType.UNCLEAR, 0.5
        
        return FillType.UNCLEAR, 0.3

    def _has_check_mark_pattern(self, roi_gray: np.ndarray) -> bool:
        """Detect if ROI contains a check mark pattern"""
        if roi_gray.size < 64:  # Too small for reliable pattern detection
            return False
        
        # Apply edge detection to find check mark lines
        edges = cv2.Canny(roi_gray, 50, 150)
        
        # Use Hough line transform to detect check mark lines
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=max(3, min(roi_gray.shape)//3))
        
        if lines is None or len(lines) < 2:
            return False
        
        # Check for two lines that could form a check mark
        # This is a simplified check - could be more sophisticated
        angles = []
        for line in lines:
            rho, theta = line[0]
            angle = theta * 180 / np.pi
            angles.append(angle)
        
        # Look for two different line orientations (characteristic of check mark)
        angles = np.array(angles)
        if len(np.unique(np.round(angles / 10) * 10)) >= 2:  # At least 2 different orientations
            return True
        
        return False

    def _has_cross_pattern(self, roi_gray: np.ndarray) -> bool:
        """Detect if ROI contains an X or cross pattern"""
        if roi_gray.size < 64:
            return False
        
        edges = cv2.Canny(roi_gray, 50, 150)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=max(3, min(roi_gray.shape)//3))
        
        if lines is None or len(lines) < 2:
            return False
        
        # Look for intersecting lines (characteristic of X pattern)
        # Simplified detection based on line count and orientation diversity
        if len(lines) >= 2:
            angles = [line[0][1] * 180 / np.pi for line in lines]
            angle_range = max(angles) - min(angles)
            if angle_range > 30:  # Lines with different orientations
                return True
        
        return False

    def _associate_checkbox_text(self, checkboxes: List[DetectedCheckbox], 
                               gray: np.ndarray) -> List[DetectedCheckbox]:
        """Associate checkboxes with nearby text labels"""
        # This is a simplified implementation
        # In practice, would use OCR and more sophisticated text detection
        
        # Find text regions using connected components
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
        
        # Remove checkbox regions from text detection
        text_binary = binary.copy()
        for checkbox in checkboxes:
            x, y, w, h = checkbox.bounding_box
            text_binary[y:y+h, x:x+w] = 0
        
        # Find text components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            text_binary, connectivity=8
        )
        
        # Associate text with checkboxes
        max_distance = self.detection_params['text_association_distance']
        
        for i, checkbox in enumerate(checkboxes):
            cb_center = (checkbox.bounding_box[0] + checkbox.bounding_box[2]//2,
                        checkbox.bounding_box[1] + checkbox.bounding_box[3]//2)
            
            best_text_region = None
            best_distance = float('inf')
            
            for j in range(1, num_labels):  # Skip background
                text_x, text_y, text_w, text_h, text_area = stats[j]
                
                # Filter text regions by size
                if text_area < 50 or text_w < 20:
                    continue
                
                text_center = (text_x + text_w//2, text_y + text_h//2)
                distance = np.sqrt((cb_center[0] - text_center[0])**2 + 
                                 (cb_center[1] - text_center[1])**2)
                
                if distance < best_distance and distance <= max_distance:
                    best_distance = distance
                    best_text_region = (text_x, text_y, text_w, text_h)
            
            # Update checkbox with associated text
            if best_text_region:
                # In practice, would extract actual text using OCR
                checkboxes[i] = DetectedCheckbox(
                    checkbox_id=checkbox.checkbox_id,
                    checkbox_type=checkbox.checkbox_type,
                    checkbox_style=checkbox.checkbox_style,
                    bounding_box=checkbox.bounding_box,
                    fill_type=checkbox.fill_type,
                    fill_confidence=checkbox.fill_confidence,
                    border_confidence=checkbox.border_confidence,
                    size_category=checkbox.size_category,
                    associated_text="checkbox_label",  # Placeholder
                    text_bbox=best_text_region,
                    properties=checkbox.properties
                )
        
        return checkboxes

    def _group_related_checkboxes(self, checkboxes: List[DetectedCheckbox], 
                                image_shape: Tuple[int, int]) -> List[CheckboxGroup]:
        """Group related checkboxes (e.g., multiple choice questions)"""
        if len(checkboxes) < 2:
            return []
        
        groups = []
        group_id = 0
        used_checkboxes = set()
        max_grouping_distance = self.detection_params['grouping_distance']
        
        for i, checkbox in enumerate(checkboxes):
            if i in used_checkboxes:
                continue
            
            # Start a new group
            group_checkboxes = [checkbox]
            used_checkboxes.add(i)
            
            cb_center = (checkbox.bounding_box[0] + checkbox.bounding_box[2]//2,
                        checkbox.bounding_box[1] + checkbox.bounding_box[3]//2)
            
            # Find nearby checkboxes with similar properties
            for j, other_checkbox in enumerate(checkboxes):
                if j in used_checkboxes or j == i:
                    continue
                
                other_center = (other_checkbox.bounding_box[0] + other_checkbox.bounding_box[2]//2,
                              other_checkbox.bounding_box[1] + other_checkbox.bounding_box[3]//2)
                
                distance = np.sqrt((cb_center[0] - other_center[0])**2 + 
                                 (cb_center[1] - other_center[1])**2)
                
                # Check if checkboxes are similar and close enough
                if (distance <= max_grouping_distance and
                    self._are_checkboxes_similar(checkbox, other_checkbox)):
                    
                    group_checkboxes.append(other_checkbox)
                    used_checkboxes.add(j)
            
            # Create group if we have multiple checkboxes
            if len(group_checkboxes) >= 2:
                group = self._create_checkbox_group(group_checkboxes, group_id)
                groups.append(group)
                group_id += 1
        
        return groups

    def _create_checkbox_group(self, checkboxes: List[DetectedCheckbox], 
                             group_id: int) -> CheckboxGroup:
        """Create a checkbox group from a list of checkboxes"""
        # Calculate group bounding box
        min_x = min(cb.bounding_box[0] for cb in checkboxes)
        min_y = min(cb.bounding_box[1] for cb in checkboxes)
        max_x = max(cb.bounding_box[0] + cb.bounding_box[2] for cb in checkboxes)
        max_y = max(cb.bounding_box[1] + cb.bounding_box[3] for cb in checkboxes)
        
        group_bbox = (min_x, min_y, max_x - min_x, max_y - min_y)
        
        # Determine group type based on fill pattern
        filled_count = len([cb for cb in checkboxes 
                          if cb.fill_type in [FillType.CHECKED, FillType.CROSSED, FillType.FILLED]])
        
        if filled_count <= 1:
            group_type = 'single_choice'
            selection_pattern = 'exclusive'
        else:
            group_type = 'multiple_choice'
            selection_pattern = 'inclusive'
        
        # Calculate consistency score
        consistency_score = self._calculate_group_consistency(checkboxes)
        
        return CheckboxGroup(
            group_id=group_id,
            checkboxes=checkboxes,
            group_type=group_type,
            bounding_box=group_bbox,
            title_text=None,  # Would be determined from text analysis
            selection_pattern=selection_pattern,
            consistency_score=consistency_score
        )

    # Helper methods
    def _calculate_border_confidence(self, candidate: Dict[str, Any], 
                                   binary: np.ndarray) -> float:
        """Calculate confidence that the shape has a clear border"""
        contour = candidate['contour']
        x, y, w, h = candidate['bbox']
        
        # Create a mask for the contour
        mask = np.zeros((h, w), dtype=np.uint8)
        adjusted_contour = contour - [x, y]
        cv2.drawContours(mask, [adjusted_contour], -1, 255, 1)
        
        # Check how much of the border is present
        roi_binary = binary[y:y+h, x:x+w]
        border_overlap = np.sum((mask > 0) & (roi_binary > 0))
        total_border_pixels = np.sum(mask > 0)
        
        return border_overlap / max(total_border_pixels, 1)

    def _categorize_checkbox_size(self, max_dimension: int) -> str:
        """Categorize checkbox size"""
        if max_dimension <= 15:
            return 'small'
        elif max_dimension <= 30:
            return 'medium'
        else:
            return 'large'

    def _passes_validation_checks(self, candidate: Dict[str, Any], 
                                checkbox_type: CheckboxType, 
                                border_confidence: float) -> bool:
        """Additional validation checks for checkbox candidates"""
        # Check border confidence
        if border_confidence < 0.3:
            return False
        
        # Check solidity (how filled the convex hull is)
        if candidate['solidity'] < 0.5:
            return False
        
        # Check area ratio (contour area vs bounding box area)
        if candidate['area_ratio'] < 0.4:
            return False
        
        return True

    def _has_hatched_pattern(self, roi_binary: np.ndarray) -> bool:
        """Check if the ROI has a hatched/crosshatch pattern"""
        # This is a simplified implementation
        # Could use more sophisticated pattern detection
        
        # Look for regular line patterns
        if roi_binary.size < 100:
            return False
        
        # Check for alternating patterns in multiple directions
        horizontal_lines = cv2.morphologyEx(
            roi_binary, cv2.MORPH_OPEN, 
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
        )
        
        vertical_lines = cv2.morphologyEx(
            roi_binary, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5))
        )
        
        h_line_density = np.sum(horizontal_lines > 0) / roi_binary.size
        v_line_density = np.sum(vertical_lines > 0) / roi_binary.size
        
        # Hatched pattern has both horizontal and vertical elements
        return h_line_density > 0.1 and v_line_density > 0.1

    def _calculate_roi_statistics(self, roi_gray: np.ndarray) -> Dict[str, float]:
        """Calculate statistical properties of the ROI"""
        return {
            'mean_intensity': float(np.mean(roi_gray)),
            'std_intensity': float(np.std(roi_gray)),
            'min_intensity': float(np.min(roi_gray)),
            'max_intensity': float(np.max(roi_gray)),
            'intensity_range': float(np.max(roi_gray) - np.min(roi_gray))
        }

    def _are_checkboxes_similar(self, cb1: DetectedCheckbox, cb2: DetectedCheckbox) -> bool:
        """Check if two checkboxes are similar enough to be grouped"""
        # Same type
        if cb1.checkbox_type != cb2.checkbox_type:
            return False
        
        # Similar size
        size1 = max(cb1.bounding_box[2], cb1.bounding_box[3])
        size2 = max(cb2.bounding_box[2], cb2.bounding_box[3])
        size_ratio = min(size1, size2) / max(size1, size2)
        
        if size_ratio < (1 - self.detection_params['size_variation_tolerance']):
            return False
        
        return True

    def _calculate_group_consistency(self, checkboxes: List[DetectedCheckbox]) -> float:
        """Calculate how consistent checkboxes are within a group"""
        if len(checkboxes) < 2:
            return 1.0
        
        consistency_factors = []
        
        # Size consistency
        sizes = [max(cb.bounding_box[2], cb.bounding_box[3]) for cb in checkboxes]
        size_std = np.std(sizes)
        size_mean = np.mean(sizes)
        size_consistency = max(0.0, 1.0 - (size_std / max(size_mean, 1)))
        consistency_factors.append(size_consistency)
        
        # Type consistency
        types = [cb.checkbox_type for cb in checkboxes]
        type_consistency = 1.0 if len(set(types)) == 1 else 0.5
        consistency_factors.append(type_consistency)
        
        # Style consistency
        styles = [cb.checkbox_style for cb in checkboxes]
        style_consistency = 1.0 if len(set(styles)) == 1 else 0.7
        consistency_factors.append(style_consistency)
        
        return np.mean(consistency_factors)

    def _calculate_detection_confidence(self, checkboxes: List[DetectedCheckbox], 
                                      groups: List[CheckboxGroup]) -> float:
        """Calculate overall detection confidence"""
        if not checkboxes:
            return 0.0
        
        confidence_factors = []
        
        # Average checkbox confidence (fill + border)
        checkbox_confidences = [(cb.fill_confidence + cb.border_confidence) / 2 
                              for cb in checkboxes]
        avg_checkbox_confidence = np.mean(checkbox_confidences)
        confidence_factors.append(avg_checkbox_confidence)
        
        # Group consistency (if groups exist)
        if groups:
            group_consistencies = [g.consistency_score for g in groups]
            avg_group_consistency = np.mean(group_consistencies)
            confidence_factors.append(avg_group_consistency)
        
        # Size consistency across all checkboxes
        sizes = [max(cb.bounding_box[2], cb.bounding_box[3]) for cb in checkboxes]
        if len(sizes) > 1:
            size_cv = np.std(sizes) / max(np.mean(sizes), 1)  # Coefficient of variation
            size_consistency = max(0.0, 1.0 - size_cv)
            confidence_factors.append(size_consistency)
        
        return np.mean(confidence_factors)

    def _analyze_size_distribution(self, checkboxes: List[DetectedCheckbox]) -> Dict[str, int]:
        """Analyze the distribution of checkbox sizes"""
        size_counts = {'small': 0, 'medium': 0, 'large': 0}
        for cb in checkboxes:
            size_counts[cb.size_category] += 1
        return size_counts

    def _analyze_type_distribution(self, checkboxes: List[DetectedCheckbox]) -> Dict[str, int]:
        """Analyze the distribution of checkbox types"""
        type_counts = {}
        for cb in checkboxes:
            type_name = cb.checkbox_type.value
            type_counts[type_name] = type_counts.get(type_name, 0) + 1
        return type_counts

def detect_document_checkboxes(image_path: Union[str, Path]) -> CheckboxDetectionResult:
    """
    Convenience function to detect checkboxes in a medical document image
    
    Args:
        image_path: Path to the image file
        
    Returns:
        CheckboxDetectionResult: Comprehensive checkbox detection results
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Initialize detector
        detector = CheckboxDetector()
        
        # Detect checkboxes
        result = detector.detect_checkboxes(image)
        
        return result
        
    except Exception as e:
        raise ImageProcessingError(f"Failed to detect checkboxes in medical document: {str(e)}")