"""
Region Detection Module for Healthcare OCR
Provides advanced document layout analysis to identify headers, footers, 
paragraphs, tables, and other structural elements in medical documents.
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

class RegionType(Enum):
    HEADER = "header"
    FOOTER = "footer"
    TITLE = "title"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    LIST = "list"
    SIGNATURE = "signature"
    LOGO = "logo"
    WATERMARK = "watermark"
    FORM_FIELD = "form_field"
    CHECKBOX = "checkbox"
    BARCODE = "barcode"
    IMAGE = "image"
    HANDWRITING = "handwriting"
    UNKNOWN = "unknown"

class LayoutPattern(Enum):
    SINGLE_COLUMN = "single_column"
    MULTI_COLUMN = "multi_column"
    FORM_BASED = "form_based"
    TABLE_HEAVY = "table_heavy"
    MIXED_LAYOUT = "mixed_layout"
    HEADER_FOOTER = "header_footer"

@dataclass
class DetectedRegion:
    """Represents a detected region in the document"""
    region_type: RegionType
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float
    text_density: float
    line_count: int
    average_line_height: float
    font_size_estimate: float
    alignment: str  # 'left', 'center', 'right', 'justified'
    properties: Dict[str, Any]

@dataclass
class RegionAnalysisResult:
    """Results of region analysis"""
    regions: List[DetectedRegion]
    layout_pattern: LayoutPattern
    reading_order: List[int]  # Indices of regions in reading order
    column_structure: List[Tuple[int, int]]  # Column boundaries (x_start, x_end)
    text_flow_confidence: float
    processing_time: float
    analysis_details: Dict[str, Any]

class RegionDetector:
    """
    Advanced region detection processor for healthcare documents.
    Identifies document structure and categorizes regions by type.
    """

    def __init__(self):
        """Initialize the region detector"""
        self.logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        
        # Region detection parameters
        self.detection_params = {
            'min_region_area': 100,
            'text_density_threshold': 0.1,
            'line_spacing_tolerance': 0.3,
            'column_gap_min_width': 20,
            'header_footer_margin': 0.15,  # 15% of page height
            'title_font_size_ratio': 1.5,  # Relative to body text
        }
        
        # Morphological kernel sizes for different operations
        self.kernels = {
            'horizontal_line': cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1)),
            'vertical_line': cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40)),
            'text_block': cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
            'word_connection': cv2.getStructuringElement(cv2.MORPH_RECT, (10, 3)),
        }

    def detect_regions(self, image: Union[np.ndarray, Image.Image]) -> RegionAnalysisResult:
        """
        Detect and classify regions in the document
        
        Args:
            image: Input document image
            
        Returns:
            RegionAnalysisResult: Comprehensive region analysis results
            
        Raises:
            ImageProcessingError: If region detection fails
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
            
            # Preprocess image for region detection
            processed_image = self._preprocess_for_detection(gray)
            
            # Extract connected components (potential text regions)
            components = self._extract_text_components(processed_image)
            
            # Group components into logical regions
            candidate_regions = self._group_components_to_regions(components, gray.shape)
            
            # Classify each region
            classified_regions = self._classify_regions(candidate_regions, gray)
            
            # Analyze layout pattern
            layout_pattern = self._analyze_layout_pattern(classified_regions, gray.shape)
            
            # Determine reading order
            reading_order = self._determine_reading_order(classified_regions, layout_pattern)
            
            # Detect column structure
            column_structure = self._detect_column_structure(classified_regions, gray.shape[1])
            
            # Calculate text flow confidence
            text_flow_confidence = self._calculate_text_flow_confidence(
                classified_regions, reading_order, layout_pattern
            )
            
            processing_time = time.time() - start_time
            
            # Create analysis details
            analysis_details = {
                'total_regions': len(classified_regions),
                'region_type_counts': self._count_region_types(classified_regions),
                'average_region_confidence': np.mean([r.confidence for r in classified_regions]) if classified_regions else 0.0,
                'layout_complexity_score': self._calculate_layout_complexity(classified_regions, layout_pattern),
            }
            
            result = RegionAnalysisResult(
                regions=classified_regions,
                layout_pattern=layout_pattern,
                reading_order=reading_order,
                column_structure=column_structure,
                text_flow_confidence=text_flow_confidence,
                processing_time=processing_time,
                analysis_details=analysis_details
            )
            
            self.logger.info(f"Region detection completed: {len(classified_regions)} regions found, "
                           f"pattern={layout_pattern.value}, confidence={text_flow_confidence:.3f}")
            
            return result
            
        except Exception as e:
            raise ImageProcessingError(f"Region detection failed: {str(e)}")

    def _preprocess_for_detection(self, gray: np.ndarray) -> np.ndarray:
        """Preprocess image for optimal region detection"""
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Adaptive thresholding for better text separation
        binary = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Remove small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        return cleaned

    def _extract_text_components(self, binary_image: np.ndarray) -> List[Dict[str, Any]]:
        """Extract connected components that likely represent text"""
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_image, connectivity=8
        )
        
        components = []
        min_area = self.detection_params['min_region_area']
        
        for i in range(1, num_labels):  # Skip background (label 0)
            x, y, w, h, area = stats[i]
            
            # Filter by area
            if area < min_area:
                continue
            
            # Filter by aspect ratio (remove very thin lines unless they're long)
            aspect_ratio = w / max(h, 1)
            if aspect_ratio > 20 or aspect_ratio < 0.05:
                if area < min_area * 5:  # Allow thin lines only if they're large
                    continue
            
            # Calculate component properties
            component_mask = (labels == i).astype(np.uint8)
            contour, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contour:
                component = {
                    'id': i,
                    'bbox': (x, y, w, h),
                    'area': area,
                    'centroid': centroids[i],
                    'contour': contour[0],
                    'aspect_ratio': aspect_ratio,
                    'solidity': self._calculate_solidity(contour[0]),
                    'extent': area / (w * h)
                }
                components.append(component)
        
        return components

    def _group_components_to_regions(self, components: List[Dict[str, Any]], 
                                   image_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """Group nearby components into logical regions"""
        if not components:
            return []
        
        # Sort components by vertical position (top to bottom)
        components.sort(key=lambda c: c['bbox'][1])
        
        regions = []
        used_components = set()
        
        for i, comp in enumerate(components):
            if i in used_components:
                continue
            
            # Start a new region with this component
            region_components = [comp]
            region_bbox = list(comp['bbox'])  # [x, y, w, h]
            used_components.add(i)
            
            # Find nearby components to merge
            comp_center_y = comp['bbox'][1] + comp['bbox'][3] // 2
            search_radius = max(comp['bbox'][3] * 2, 30)  # Adaptive search radius
            
            for j, other_comp in enumerate(components):
                if j in used_components or j == i:
                    continue
                
                other_center_y = other_comp['bbox'][1] + other_comp['bbox'][3] // 2
                
                # Check vertical proximity
                if abs(comp_center_y - other_center_y) <= search_radius:
                    # Check horizontal overlap or proximity
                    if self._check_horizontal_alignment(comp['bbox'], other_comp['bbox']):
                        region_components.append(other_comp)
                        used_components.add(j)
                        
                        # Update region bounding box
                        region_bbox = self._merge_bounding_boxes(region_bbox, other_comp['bbox'])
            
            # Create region descriptor
            region = {
                'components': region_components,
                'bbox': tuple(region_bbox),
                'component_count': len(region_components),
                'total_area': sum(c['area'] for c in region_components),
                'density': self._calculate_region_density(region_components, region_bbox)
            }
            regions.append(region)
        
        return regions

    def _classify_regions(self, regions: List[Dict[str, Any]], gray: np.ndarray) -> List[DetectedRegion]:
        """Classify each region by type"""
        classified_regions = []
        image_height, image_width = gray.shape
        
        for region in regions:
            bbox = region['bbox']
            x, y, w, h = bbox
            
            # Extract region properties
            text_density = region['density']
            line_count = self._estimate_line_count(region, gray)
            avg_line_height = h / max(line_count, 1)
            font_size_estimate = self._estimate_font_size(region, gray)
            alignment = self._detect_text_alignment(region, gray)
            
            # Classify region type
            region_type, confidence = self._determine_region_type(
                region, bbox, image_height, image_width, text_density, line_count, font_size_estimate
            )
            
            # Additional properties based on region type
            properties = self._extract_region_properties(region, region_type, gray)
            
            detected_region = DetectedRegion(
                region_type=region_type,
                bounding_box=bbox,
                confidence=confidence,
                text_density=text_density,
                line_count=line_count,
                average_line_height=avg_line_height,
                font_size_estimate=font_size_estimate,
                alignment=alignment,
                properties=properties
            )
            
            classified_regions.append(detected_region)
        
        return classified_regions

    def _determine_region_type(self, region: Dict[str, Any], bbox: Tuple[int, int, int, int],
                             image_height: int, image_width: int, text_density: float,
                             line_count: int, font_size_estimate: float) -> Tuple[RegionType, float]:
        """Determine the type of a region based on various features"""
        x, y, w, h = bbox
        
        # Position-based classification
        header_footer_margin = int(image_height * self.detection_params['header_footer_margin'])
        
        # Header detection
        if y < header_footer_margin:
            if line_count <= 3 and text_density > 0.3:
                return RegionType.HEADER, 0.8
        
        # Footer detection
        if y + h > image_height - header_footer_margin:
            if line_count <= 2 and text_density > 0.2:
                return RegionType.FOOTER, 0.8
        
        # Title detection (large font, centered, few lines)
        if line_count <= 3 and font_size_estimate > 20:
            if x > image_width * 0.2 and x + w < image_width * 0.8:  # Roughly centered
                return RegionType.TITLE, 0.9
        
        # Table detection (regular structure, high density)
        if self._is_table_like(region, bbox):
            return RegionType.TABLE, 0.7
        
        # Form field detection (small, isolated regions)
        if w < image_width * 0.3 and h < 50 and text_density > 0.5:
            return RegionType.FORM_FIELD, 0.6
        
        # Checkbox detection (small, square-ish regions)
        if w < 100 and h < 100 and abs(w - h) < min(w, h) * 0.3:
            if text_density < 0.3:  # Low text density for checkboxes
                return RegionType.CHECKBOX, 0.7
        
        # Signature detection (irregular shape, low text density)
        if text_density < 0.2 and w > 100 and h > 30:
            if region['component_count'] > 5:  # Complex shape
                return RegionType.SIGNATURE, 0.6
        
        # List detection (multiple short lines)
        if line_count > 3 and h / line_count < 30:  # Short lines
            return RegionType.LIST, 0.7
        
        # Default to paragraph
        if text_density > 0.3 and line_count >= 2:
            return RegionType.PARAGRAPH, 0.8
        
        return RegionType.UNKNOWN, 0.3

    def _analyze_layout_pattern(self, regions: List[DetectedRegion], 
                              image_shape: Tuple[int, int]) -> LayoutPattern:
        """Analyze overall layout pattern of the document"""
        if not regions:
            return LayoutPattern.SINGLE_COLUMN
        
        image_height, image_width = image_shape
        
        # Count region types
        type_counts = self._count_region_types(regions)
        
        # Check for header/footer pattern
        has_header = type_counts.get(RegionType.HEADER, 0) > 0
        has_footer = type_counts.get(RegionType.FOOTER, 0) > 0
        
        if has_header or has_footer:
            layout = LayoutPattern.HEADER_FOOTER
        else:
            layout = LayoutPattern.SINGLE_COLUMN
        
        # Check for table-heavy documents
        table_count = type_counts.get(RegionType.TABLE, 0)
        if table_count > len(regions) * 0.3:
            layout = LayoutPattern.TABLE_HEAVY
        
        # Check for form-based layout
        form_field_count = type_counts.get(RegionType.FORM_FIELD, 0)
        checkbox_count = type_counts.get(RegionType.CHECKBOX, 0)
        if (form_field_count + checkbox_count) > len(regions) * 0.4:
            layout = LayoutPattern.FORM_BASED
        
        # Check for multi-column layout
        if self._detect_multi_column_layout(regions, image_width):
            if layout == LayoutPattern.SINGLE_COLUMN:
                layout = LayoutPattern.MULTI_COLUMN
            else:
                layout = LayoutPattern.MIXED_LAYOUT
        
        return layout

    def _determine_reading_order(self, regions: List[DetectedRegion], 
                               layout_pattern: LayoutPattern) -> List[int]:
        """Determine the reading order of regions"""
        if not regions:
            return []
        
        # Sort regions based on layout pattern
        if layout_pattern in [LayoutPattern.SINGLE_COLUMN, LayoutPattern.HEADER_FOOTER]:
            # Simple top-to-bottom order
            order = sorted(range(len(regions)), 
                         key=lambda i: regions[i].bounding_box[1])  # Sort by y-coordinate
        
        elif layout_pattern == LayoutPattern.MULTI_COLUMN:
            # Column-wise reading order
            order = self._multi_column_reading_order(regions)
        
        elif layout_pattern == LayoutPattern.FORM_BASED:
            # Form reading order (left-to-right, top-to-bottom within sections)
            order = self._form_reading_order(regions)
        
        else:
            # Default to top-to-bottom
            order = sorted(range(len(regions)), 
                         key=lambda i: regions[i].bounding_box[1])
        
        return order

    def _detect_column_structure(self, regions: List[DetectedRegion], 
                               image_width: int) -> List[Tuple[int, int]]:
        """Detect column boundaries in the document"""
        if not regions:
            return [(0, image_width)]
        
        # Collect x-coordinates of region boundaries
        left_edges = []
        right_edges = []
        
        for region in regions:
            x, y, w, h = region.bounding_box
            left_edges.append(x)
            right_edges.append(x + w)
        
        # Find common column boundaries
        left_edges.sort()
        right_edges.sort()
        
        # Use histogram approach to find column gaps
        x_histogram = np.zeros(image_width, dtype=int)
        
        for region in regions:
            x, y, w, h = region.bounding_box
            x_histogram[x:x+w] += 1
        
        # Find gaps (regions with low occupancy)
        gap_threshold = max(1, len(regions) * 0.1)
        gaps = []
        
        in_gap = False
        gap_start = 0
        
        for i, count in enumerate(x_histogram):
            if count < gap_threshold and not in_gap:
                in_gap = True
                gap_start = i
            elif count >= gap_threshold and in_gap:
                in_gap = False
                gap_width = i - gap_start
                if gap_width >= self.detection_params['column_gap_min_width']:
                    gaps.append((gap_start, i))
        
        # Convert gaps to column boundaries
        if not gaps:
            return [(0, image_width)]
        
        columns = []
        prev_end = 0
        
        for gap_start, gap_end in gaps:
            if gap_start > prev_end:
                columns.append((prev_end, gap_start))
            prev_end = gap_end
        
        # Add final column
        if prev_end < image_width:
            columns.append((prev_end, image_width))
        
        return columns if columns else [(0, image_width)]

    def _calculate_text_flow_confidence(self, regions: List[DetectedRegion], 
                                      reading_order: List[int],
                                      layout_pattern: LayoutPattern) -> float:
        """Calculate confidence in the detected text flow"""
        if not regions or not reading_order:
            return 0.0
        
        confidence_factors = []
        
        # Region classification confidence
        avg_region_confidence = np.mean([r.confidence for r in regions])
        confidence_factors.append(avg_region_confidence)
        
        # Layout pattern consistency
        pattern_confidence = self._evaluate_layout_consistency(regions, layout_pattern)
        confidence_factors.append(pattern_confidence)
        
        # Reading order naturalness
        order_confidence = self._evaluate_reading_order_naturalness(regions, reading_order)
        confidence_factors.append(order_confidence)
        
        # Text density consistency
        densities = [r.text_density for r in regions if r.region_type == RegionType.PARAGRAPH]
        if densities:
            density_std = np.std(densities)
            density_confidence = max(0.0, 1.0 - density_std)
            confidence_factors.append(density_confidence)
        
        return np.mean(confidence_factors)

    # Helper methods
    def _calculate_solidity(self, contour: np.ndarray) -> float:
        """Calculate solidity of a contour"""
        area = cv2.contourArea(contour)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        return area / max(hull_area, 1)

    def _check_horizontal_alignment(self, bbox1: Tuple[int, int, int, int], 
                                  bbox2: Tuple[int, int, int, int]) -> bool:
        """Check if two bounding boxes are horizontally aligned"""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Check for horizontal overlap or proximity
        horizontal_gap = max(0, max(x1, x2) - min(x1 + w1, x2 + w2))
        max_gap = max(w1, w2) * 0.5  # Allow gap up to 50% of wider box
        
        return horizontal_gap <= max_gap

    def _merge_bounding_boxes(self, bbox1: List[int], bbox2: Tuple[int, int, int, int]) -> List[int]:
        """Merge two bounding boxes"""
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        left = min(x1, x2)
        top = min(y1, y2)
        right = max(x1 + w1, x2 + w2)
        bottom = max(y1 + h1, y2 + h2)
        
        return [left, top, right - left, bottom - top]

    def _calculate_region_density(self, components: List[Dict[str, Any]], 
                                bbox: Tuple[int, int, int, int]) -> float:
        """Calculate text density within a region"""
        total_area = sum(c['area'] for c in components)
        region_area = bbox[2] * bbox[3]  # width * height
        return total_area / max(region_area, 1)

    def _estimate_line_count(self, region: Dict[str, Any], gray: np.ndarray) -> int:
        """Estimate number of text lines in a region"""
        x, y, w, h = region['bbox']
        region_roi = gray[y:y+h, x:x+w]
        
        # Project pixels horizontally to find line structure
        horizontal_projection = np.sum(region_roi < 128, axis=1)  # Count dark pixels
        
        # Smooth the projection
        kernel_size = max(3, h // 20)
        kernel = np.ones(kernel_size) / kernel_size
        smoothed = np.convolve(horizontal_projection, kernel, mode='same')
        
        # Find peaks (lines)
        threshold = np.mean(smoothed) * 0.5
        lines = 0
        in_line = False
        
        for value in smoothed:
            if value > threshold and not in_line:
                lines += 1
                in_line = True
            elif value <= threshold:
                in_line = False
        
        return max(1, lines)

    def _estimate_font_size(self, region: Dict[str, Any], gray: np.ndarray) -> float:
        """Estimate font size in a region"""
        line_count = self._estimate_line_count(region, gray)
        region_height = region['bbox'][3]
        
        # Approximate font size as a fraction of line height
        line_height = region_height / max(line_count, 1)
        font_size = line_height * 0.7  # Typical font size to line height ratio
        
        return max(8.0, font_size)  # Minimum reasonable font size

    def _detect_text_alignment(self, region: Dict[str, Any], gray: np.ndarray) -> str:
        """Detect text alignment within a region"""
        x, y, w, h = region['bbox']
        region_roi = gray[y:y+h, x:x+w]
        
        # Find text boundaries on each line
        horizontal_projection = np.sum(region_roi < 128, axis=1)
        threshold = np.mean(horizontal_projection) * 0.3
        
        left_margins = []
        right_margins = []
        
        for i, row_sum in enumerate(horizontal_projection):
            if row_sum > threshold:
                row = region_roi[i, :]
                text_pixels = np.where(row < 128)[0]
                if len(text_pixels) > 0:
                    left_margins.append(text_pixels[0])
                    right_margins.append(text_pixels[-1])
        
        if not left_margins:
            return 'left'  # Default
        
        # Analyze margin consistency
        left_std = np.std(left_margins)
        right_std = np.std(right_margins)
        
        # Determine alignment
        if left_std < w * 0.05:  # Very consistent left margin
            if right_std < w * 0.05:  # Also consistent right margin
                return 'justified'
            else:
                return 'left'
        elif right_std < w * 0.05:  # Consistent right margin
            return 'right'
        else:
            # Check for center alignment
            centers = [(l + r) / 2 for l, r in zip(left_margins, right_margins)]
            center_std = np.std(centers)
            if center_std < w * 0.1:
                return 'center'
            else:
                return 'left'  # Default

    def _is_table_like(self, region: Dict[str, Any], bbox: Tuple[int, int, int, int]) -> bool:
        """Check if a region has table-like characteristics"""
        # Tables typically have:
        # - Regular structure with aligned components
        # - High component count relative to area
        # - Components arranged in rows/columns
        
        components = region['components']
        if len(components) < 4:  # Need minimum components for table
            return False
        
        # Check for regular spacing between components
        y_positions = [c['bbox'][1] for c in components]
        y_positions.sort()
        
        if len(y_positions) < 3:
            return False
        
        # Calculate spacing between components
        spacings = [y_positions[i+1] - y_positions[i] for i in range(len(y_positions)-1)]
        spacing_std = np.std(spacings)
        avg_spacing = np.mean(spacings)
        
        # Regular spacing indicates table structure
        regularity_score = 1.0 - (spacing_std / max(avg_spacing, 1))
        
        return regularity_score > 0.7

    def _extract_region_properties(self, region: Dict[str, Any], 
                                 region_type: RegionType, gray: np.ndarray) -> Dict[str, Any]:
        """Extract additional properties based on region type"""
        properties = {}
        
        if region_type == RegionType.TABLE:
            properties.update(self._analyze_table_structure(region, gray))
        elif region_type == RegionType.FORM_FIELD:
            properties.update(self._analyze_form_field(region, gray))
        elif region_type == RegionType.CHECKBOX:
            properties.update(self._analyze_checkbox(region, gray))
        elif region_type == RegionType.SIGNATURE:
            properties.update(self._analyze_signature(region, gray))
        
        return properties

    def _analyze_table_structure(self, region: Dict[str, Any], gray: np.ndarray) -> Dict[str, Any]:
        """Analyze table structure details"""
        x, y, w, h = region['bbox']
        components = region['components']
        
        # Estimate rows and columns
        y_positions = sorted(set(c['bbox'][1] for c in components))
        x_positions = sorted(set(c['bbox'][0] for c in components))
        
        estimated_rows = len(y_positions)
        estimated_cols = len(x_positions)
        
        return {
            'estimated_rows': estimated_rows,
            'estimated_columns': estimated_cols,
            'cell_count': len(components),
            'has_borders': False,  # Would need line detection
            'table_type': 'data' if estimated_rows > 2 else 'simple'
        }

    def _analyze_form_field(self, region: Dict[str, Any], gray: np.ndarray) -> Dict[str, Any]:
        """Analyze form field characteristics"""
        x, y, w, h = region['bbox']
        
        return {
            'field_type': 'text' if w > h * 2 else 'short_text',
            'is_filled': region['density'] > 0.1,
            'estimated_capacity': w // 8  # Rough character estimate
        }

    def _analyze_checkbox(self, region: Dict[str, Any], gray: np.ndarray) -> Dict[str, Any]:
        """Analyze checkbox characteristics"""
        x, y, w, h = region['bbox']
        region_roi = gray[y:y+h, x:x+w]
        
        # Simple check for filled checkbox (high density of dark pixels)
        dark_ratio = np.sum(region_roi < 128) / (w * h)
        
        return {
            'is_checked': dark_ratio > 0.3,
            'checkbox_style': 'square' if abs(w - h) < min(w, h) * 0.2 else 'rectangular',
            'confidence': 0.8 if 0.2 < dark_ratio < 0.8 else 0.4
        }

    def _analyze_signature(self, region: Dict[str, Any], gray: np.ndarray) -> Dict[str, Any]:
        """Analyze signature characteristics"""
        components = region['components']
        
        # Signatures typically have irregular, connected strokes
        complexity_score = len(components) / max(region['bbox'][2] * region['bbox'][3] / 1000, 1)
        
        return {
            'complexity_score': complexity_score,
            'is_handwritten': True,
            'stroke_count': len(components)
        }

    def _count_region_types(self, regions: List[DetectedRegion]) -> Dict[RegionType, int]:
        """Count regions by type"""
        counts = {}
        for region in regions:
            counts[region.region_type] = counts.get(region.region_type, 0) + 1
        return counts

    def _calculate_layout_complexity(self, regions: List[DetectedRegion], 
                                   layout_pattern: LayoutPattern) -> float:
        """Calculate layout complexity score"""
        if not regions:
            return 0.0
        
        complexity_factors = []
        
        # Number of region types
        type_diversity = len(set(r.region_type for r in regions)) / len(RegionType)
        complexity_factors.append(type_diversity)
        
        # Layout pattern complexity
        pattern_complexity = {
            LayoutPattern.SINGLE_COLUMN: 0.2,
            LayoutPattern.HEADER_FOOTER: 0.4,
            LayoutPattern.MULTI_COLUMN: 0.6,
            LayoutPattern.FORM_BASED: 0.7,
            LayoutPattern.TABLE_HEAVY: 0.8,
            LayoutPattern.MIXED_LAYOUT: 1.0
        }
        complexity_factors.append(pattern_complexity.get(layout_pattern, 0.5))
        
        # Region count relative complexity
        region_density = min(1.0, len(regions) / 20)  # Normalize to 20 regions max
        complexity_factors.append(region_density)
        
        return np.mean(complexity_factors)

    def _detect_multi_column_layout(self, regions: List[DetectedRegion], 
                                  image_width: int) -> bool:
        """Detect if document has multi-column layout"""
        if len(regions) < 4:
            return False
        
        # Group regions by vertical position
        region_groups = {}
        tolerance = 50  # Pixel tolerance for same row
        
        for i, region in enumerate(regions):
            y = region.bounding_box[1]
            
            # Find existing group or create new one
            group_key = None
            for existing_y in region_groups:
                if abs(y - existing_y) <= tolerance:
                    group_key = existing_y
                    break
            
            if group_key is None:
                group_key = y
                region_groups[group_key] = []
            
            region_groups[group_key].append(i)
        
        # Check if any row has multiple columns
        for group in region_groups.values():
            if len(group) >= 2:
                # Sort by x position
                group_regions = [regions[i] for i in group]
                group_regions.sort(key=lambda r: r.bounding_box[0])
                
                # Check for column gap
                for i in range(len(group_regions) - 1):
                    r1 = group_regions[i]
                    r2 = group_regions[i + 1]
                    
                    gap = r2.bounding_box[0] - (r1.bounding_box[0] + r1.bounding_box[2])
                    if gap >= self.detection_params['column_gap_min_width']:
                        return True
        
        return False

    def _multi_column_reading_order(self, regions: List[DetectedRegion]) -> List[int]:
        """Determine reading order for multi-column layout"""
        # Group regions by approximate rows
        rows = []
        tolerance = 30
        
        for i, region in enumerate(regions):
            y = region.bounding_box[1]
            
            # Find existing row or create new one
            assigned = False
            for row in rows:
                if any(abs(y - regions[j].bounding_box[1]) <= tolerance for j in row):
                    row.append(i)
                    assigned = True
                    break
            
            if not assigned:
                rows.append([i])
        
        # Sort rows by vertical position
        rows.sort(key=lambda row: min(regions[i].bounding_box[1] for i in row))
        
        # Within each row, sort by horizontal position (left to right)
        reading_order = []
        for row in rows:
            row.sort(key=lambda i: regions[i].bounding_box[0])
            reading_order.extend(row)
        
        return reading_order

    def _form_reading_order(self, regions: List[DetectedRegion]) -> List[int]:
        """Determine reading order for form-based layout"""
        # Similar to multi-column but with preference for form flow
        # (top to bottom, then left to right within sections)
        
        # Group by vertical sections
        sections = []
        current_section = []
        prev_y = None
        section_gap_threshold = 50
        
        sorted_indices = sorted(range(len(regions)), 
                              key=lambda i: regions[i].bounding_box[1])
        
        for i in sorted_indices:
            y = regions[i].bounding_box[1]
            
            if prev_y is not None and y - prev_y > section_gap_threshold:
                if current_section:
                    sections.append(current_section)
                    current_section = []
            
            current_section.append(i)
            prev_y = y
        
        if current_section:
            sections.append(current_section)
        
        # Within each section, sort left to right
        reading_order = []
        for section in sections:
            section.sort(key=lambda i: regions[i].bounding_box[0])
            reading_order.extend(section)
        
        return reading_order

    def _evaluate_layout_consistency(self, regions: List[DetectedRegion], 
                                   layout_pattern: LayoutPattern) -> float:
        """Evaluate how consistent the regions are with the detected layout pattern"""
        if not regions:
            return 0.0
        
        type_counts = self._count_region_types(regions)
        
        # Define expected patterns
        if layout_pattern == LayoutPattern.HEADER_FOOTER:
            has_header = RegionType.HEADER in type_counts
            has_footer = RegionType.FOOTER in type_counts
            return 0.5 + 0.25 * has_header + 0.25 * has_footer
        
        elif layout_pattern == LayoutPattern.FORM_BASED:
            form_regions = type_counts.get(RegionType.FORM_FIELD, 0) + type_counts.get(RegionType.CHECKBOX, 0)
            ratio = form_regions / len(regions)
            return min(1.0, ratio * 2.5)  # Scale so 40% form regions = 1.0 confidence
        
        elif layout_pattern == LayoutPattern.TABLE_HEAVY:
            table_ratio = type_counts.get(RegionType.TABLE, 0) / len(regions)
            return min(1.0, table_ratio * 3.33)  # Scale so 30% tables = 1.0 confidence
        
        else:
            # For other patterns, use region confidence average
            return np.mean([r.confidence for r in regions])

    def _evaluate_reading_order_naturalness(self, regions: List[DetectedRegion], 
                                          reading_order: List[int]) -> float:
        """Evaluate how natural the reading order is"""
        if len(reading_order) < 2:
            return 1.0
        
        # Check if reading order follows general top-to-bottom, left-to-right pattern
        violations = 0
        
        for i in range(len(reading_order) - 1):
            current_idx = reading_order[i]
            next_idx = reading_order[i + 1]
            
            current_region = regions[current_idx]
            next_region = regions[next_idx]
            
            current_y = current_region.bounding_box[1]
            next_y = next_region.bounding_box[1]
            
            current_x = current_region.bounding_box[0]
            next_x = next_region.bounding_box[0]
            
            # Check for major violations (going significantly backward)
            if next_y < current_y - 50:  # Moving up significantly
                violations += 1
            elif abs(next_y - current_y) < 50 and next_x < current_x - 100:  # Moving left significantly on same line
                violations += 1
        
        # Calculate naturalness score
        violation_ratio = violations / (len(reading_order) - 1)
        return max(0.0, 1.0 - violation_ratio * 2)  # Scale violations

def detect_document_regions(image_path: Union[str, Path]) -> RegionAnalysisResult:
    """
    Convenience function to detect regions in a medical document image
    
    Args:
        image_path: Path to the image file
        
    Returns:
        RegionAnalysisResult: Comprehensive region analysis results
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Initialize detector
        detector = RegionDetector()
        
        # Detect regions
        result = detector.detect_regions(image)
        
        return result
        
    except Exception as e:
        raise ImageProcessingError(f"Failed to detect regions in medical document: {str(e)}")