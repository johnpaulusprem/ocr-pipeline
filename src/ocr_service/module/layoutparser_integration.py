"""
LayoutParser Integration for Healthcare Document Layout Detection.
This module provides advanced deep learning-based layout detection capabilities.
Note: PaddleOCR inactive — kept for future use (code commented out below).
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import cv2

try:
    import layoutparser as lp
    HAS_LAYOUTPARSER = True
except ImportError:
    HAS_LAYOUTPARSER = False

# PaddleOCR inactive — kept for future use
# try:
#     from paddleocr import PaddleOCR
#     HAS_PADDLEOCR = True
# except ImportError:
#     HAS_PADDLEOCR = False
HAS_PADDLEOCR = False

class LayoutModel(Enum):
    """Available layout detection models."""
    LAYOUTPARSER_NEWSPAPER = "lp://PrimaLayout/mask_rcnn_X_101_32x8d_FPN_3x/config"
    LAYOUTPARSER_MAGAZINE = "lp://Magazine/faster_rcnn_R_50_FPN_3x/config"
    LAYOUTPARSER_PUBLAYNET = "lp://PubLayNet/mask_rcnn_X_101_32x8d_FPN_3x/config"
    LAYOUTPARSER_TABLEBANK = "lp://TableBank/faster_rcnn_R_101_FPN_3x/config"
    # PaddleOCR inactive — kept for future use
    # PADDLEOCR_LAYOUT = "paddleocr_layout_v1.1"
    COMBINED = "combined"

class LayoutElementType(Enum):
    """Layout element types detected by models."""
    TEXT = "text"
    TITLE = "title"
    LIST = "list"
    TABLE = "table" 
    FIGURE = "figure"
    HEADER = "header"
    FOOTER = "footer"
    CAPTION = "caption"
    FORMULA = "formula"
    REFERENCE = "reference"
    SIDEBAR = "sidebar"
    COLUMN = "column"
    PARAGRAPH = "paragraph"
    UNKNOWN = "unknown"

@dataclass
class LayoutElement:
    """Represents a detected layout element."""
    element_type: LayoutElementType
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    text_content: Optional[str] = None
    properties: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.properties is None:
            self.properties = {}

@dataclass
class LayoutDetectionResult:
    """Result of layout detection analysis."""
    elements: List[LayoutElement]
    reading_order: List[int]  # Indices of elements in reading order
    page_dimensions: Tuple[int, int]  # (width, height)
    confidence_score: float
    model_used: str
    processing_time: float
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

class LayoutDetector:
    """Advanced layout detection using LayoutParser."""

    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.layoutparser_model = None
        # PaddleOCR inactive — kept for future use
        # self.paddleocr_model = None
        self.paddleocr_model = None  # Always None while PaddleOCR is inactive
        self.current_model = LayoutModel.COMBINED
        
        # Medical document layout patterns
        self.medical_layout_patterns = {
            'letterhead': {'y_range': (0, 0.2), 'elements': ['title', 'header']},
            'patient_info': {'y_range': (0.1, 0.3), 'elements': ['text', 'table']},
            'clinical_notes': {'y_range': (0.2, 0.8), 'elements': ['paragraph', 'list']},
            'signatures': {'y_range': (0.7, 1.0), 'elements': ['figure', 'text']},
            'footer_info': {'y_range': (0.9, 1.0), 'elements': ['footer', 'text']}
        }
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize available layout detection models."""
        try:
            if HAS_LAYOUTPARSER:
                # Initialize with PubLayNet model (best for documents)
                self.layoutparser_model = lp.Detectron2LayoutModel(
                    LayoutModel.LAYOUTPARSER_PUBLAYNET.value,
                    extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.7],
                    label_map={0: "text", 1: "title", 2: "list", 3: "table", 4: "figure"}
                )
                self.logger.info("LayoutParser model initialized successfully")
            else:
                self.logger.warning("LayoutParser not available")
                
        except Exception as e:
            self.logger.error(f"Failed to initialize LayoutParser: {e}")
            
        # PaddleOCR inactive — kept for future use
        # try:
        #     if HAS_PADDLEOCR:
        #         # Initialize PaddleOCR with layout detection
        #         self.paddleocr_model = PaddleOCR(
        #             use_angle_cls=True,
        #             lang='en',
        #             det=True,
        #             rec=False,  # We only want layout detection, not OCR
        #             use_gpu=False,  # Set to True if GPU available
        #             show_log=False
        #         )
        #         self.logger.info("PaddleOCR model initialized successfully")
        #     else:
        #         self.logger.warning("PaddleOCR not available")
        #
        # except Exception as e:
        #     self.logger.error(f"Failed to initialize PaddleOCR: {e}")
    
    def detect_layout(self, image: np.ndarray, 
                     model: LayoutModel = LayoutModel.COMBINED) -> LayoutDetectionResult:
        """
        Detect layout elements in the image.
        
        Args:
            image: Input image as numpy array
            model: Layout detection model to use
            
        Returns:
            LayoutDetectionResult with detected elements
        """
        import time
        start_time = time.time()
        
        try:
            if model == LayoutModel.COMBINED:
                return self._detect_combined_layout(image)
            elif model.name.startswith('LAYOUTPARSER') and self.layoutparser_model:
                return self._detect_layoutparser_layout(image, model)
            # PaddleOCR inactive — kept for future use
            # elif model == LayoutModel.PADDLEOCR_LAYOUT and self.paddleocr_model:
            #     return self._detect_paddleocr_layout(image)
            else:
                return self._detect_fallback_layout(image)
                
        except Exception as e:
            self.logger.error(f"Layout detection failed: {e}")
            processing_time = time.time() - start_time
            return LayoutDetectionResult(
                elements=[],
                reading_order=[],
                page_dimensions=(image.shape[1], image.shape[0]),
                confidence_score=0.0,
                model_used="fallback",
                processing_time=processing_time,
                metadata={'error': str(e)}
            )
    
    def _detect_layoutparser_layout(self, image: np.ndarray, 
                                  model: LayoutModel) -> LayoutDetectionResult:
        """Detect layout using LayoutParser."""
        import time
        start_time = time.time()
        
        # Convert to RGB if needed
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image
            
        # Detect layout elements
        layout_result = self.layoutparser_model.detect(image_rgb)
        
        elements = []
        confidences = []
        
        for block in layout_result:
            element_type = self._map_layoutparser_type(block.type)
            bbox = (int(block.block.x_1), int(block.block.y_1), 
                   int(block.block.x_2), int(block.block.y_2))
            confidence = float(block.score) if hasattr(block, 'score') else 0.8
            
            element = LayoutElement(
                element_type=element_type,
                bbox=bbox,
                confidence=confidence,
                properties={
                    'area': (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
                    'aspect_ratio': (bbox[2] - bbox[0]) / max((bbox[3] - bbox[1]), 1)
                }
            )
            
            elements.append(element)
            confidences.append(confidence)
        
        # Determine reading order
        reading_order = self._calculate_reading_order(elements)
        
        # Apply medical document heuristics
        elements = self._apply_medical_heuristics(elements, image.shape)
        
        processing_time = time.time() - start_time
        avg_confidence = np.mean(confidences) if confidences else 0.0
        
        return LayoutDetectionResult(
            elements=elements,
            reading_order=reading_order,
            page_dimensions=(image.shape[1], image.shape[0]),
            confidence_score=avg_confidence,
            model_used=model.value,
            processing_time=processing_time,
            metadata={
                'num_elements': len(elements),
                'model_type': 'layoutparser'
            }
        )
    
    # PaddleOCR inactive — kept for future use
    # def _detect_paddleocr_layout(self, image: np.ndarray) -> LayoutDetectionResult:
    #     """Detect layout using PaddleOCR."""
    #     import time
    #     start_time = time.time()
    #
    #     # PaddleOCR returns detection results
    #     results = self.paddleocr_model.ocr(image, det=True, rec=False)
    #
    #     elements = []
    #     confidences = []
    #
    #     if results and results[0]:
    #         for detection in results[0]:
    #             # Extract bounding box coordinates
    #             points = np.array(detection[0])
    #             x_coords = points[:, 0]
    #             y_coords = points[:, 1]
    #
    #             bbox = (int(np.min(x_coords)), int(np.min(y_coords)),
    #                    int(np.max(x_coords)), int(np.max(y_coords)))
    #
    #             # Classify element type based on geometric properties
    #             element_type = self._classify_paddleocr_element(bbox, image.shape)
    #             confidence = 0.8  # PaddleOCR doesn't provide layout confidence
    #
    #             element = LayoutElement(
    #                 element_type=element_type,
    #                 bbox=bbox,
    #                 confidence=confidence,
    #                 properties={
    #                     'area': (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
    #                     'aspect_ratio': (bbox[2] - bbox[0]) / max((bbox[3] - bbox[1]), 1),
    #                     'detection_points': points.tolist()
    #                 }
    #             )
    #
    #             elements.append(element)
    #             confidences.append(confidence)
    #
    #     # Determine reading order
    #     reading_order = self._calculate_reading_order(elements)
    #
    #     # Apply medical document heuristics
    #     elements = self._apply_medical_heuristics(elements, image.shape)
    #
    #     processing_time = time.time() - start_time
    #     avg_confidence = np.mean(confidences) if confidences else 0.0
    #
    #     return LayoutDetectionResult(
    #         elements=elements,
    #         reading_order=reading_order,
    #         page_dimensions=(image.shape[1], image.shape[0]),
    #         confidence_score=avg_confidence,
    #         model_used="paddleocr_layout",
    #         processing_time=processing_time,
    #         metadata={
    #             'num_elements': len(elements),
    #             'model_type': 'paddleocr'
    #         }
    #     )
    
    def _detect_combined_layout(self, image: np.ndarray) -> LayoutDetectionResult:
        """Combine results from multiple layout detection methods."""
        import time
        start_time = time.time()
        
        all_elements = []
        all_confidences = []
        models_used = []
        
        # Try LayoutParser first (more accurate for document structure)
        if self.layoutparser_model:
            try:
                lp_result = self._detect_layoutparser_layout(image, LayoutModel.LAYOUTPARSER_PUBLAYNET)
                all_elements.extend(lp_result.elements)
                all_confidences.extend([e.confidence for e in lp_result.elements])
                models_used.append("layoutparser")
            except Exception as e:
                self.logger.warning(f"LayoutParser failed: {e}")
        
        # PaddleOCR inactive — kept for future use
        # # Add PaddleOCR results for additional coverage
        # if self.paddleocr_model:
        #     try:
        #         po_result = self._detect_paddleocr_layout(image)
        #         # Filter out overlapping elements
        #         filtered_elements = self._filter_overlapping_elements(
        #             all_elements, po_result.elements
        #         )
        #         all_elements.extend(filtered_elements)
        #         all_confidences.extend([e.confidence for e in filtered_elements])
        #         if filtered_elements:
        #             models_used.append("paddleocr")
        #     except Exception as e:
        #         self.logger.warning(f"PaddleOCR failed: {e}")
        
        # Fallback to geometric analysis if no models available
        if not all_elements:
            fallback_result = self._detect_fallback_layout(image)
            all_elements = fallback_result.elements
            all_confidences = [e.confidence for e in all_elements]
            models_used.append("fallback")
        
        # Merge and optimize results
        merged_elements = self._merge_similar_elements(all_elements)
        reading_order = self._calculate_reading_order(merged_elements)
        
        # Apply medical document heuristics
        final_elements = self._apply_medical_heuristics(merged_elements, image.shape)
        
        processing_time = time.time() - start_time
        avg_confidence = np.mean(all_confidences) if all_confidences else 0.0
        
        return LayoutDetectionResult(
            elements=final_elements,
            reading_order=reading_order,
            page_dimensions=(image.shape[1], image.shape[0]),
            confidence_score=avg_confidence,
            model_used="+".join(models_used),
            processing_time=processing_time,
            metadata={
                'num_elements': len(final_elements),
                'models_used': models_used,
                'model_type': 'combined'
            }
        )
    
    def _detect_fallback_layout(self, image: np.ndarray) -> LayoutDetectionResult:
        """Fallback layout detection using geometric analysis."""
        import time
        start_time = time.time()
        
        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        elements = []
        
        # Detect potential text regions using morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 2))
        morph = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            
            # Filter small regions
            if area < 1000:
                continue
            
            # Classify based on geometric properties
            aspect_ratio = w / h
            element_type = LayoutElementType.PARAGRAPH
            
            if aspect_ratio > 5.0 and h < 50:
                element_type = LayoutElementType.HEADER
            elif aspect_ratio < 0.3:
                element_type = LayoutElementType.COLUMN
            elif y < image.shape[0] * 0.1:
                element_type = LayoutElementType.HEADER
            elif y > image.shape[0] * 0.9:
                element_type = LayoutElementType.FOOTER
            
            element = LayoutElement(
                element_type=element_type,
                bbox=(x, y, x + w, y + h),
                confidence=0.6,  # Lower confidence for fallback method
                properties={
                    'area': area,
                    'aspect_ratio': aspect_ratio,
                    'method': 'geometric_fallback'
                }
            )
            
            elements.append(element)
        
        reading_order = self._calculate_reading_order(elements)
        processing_time = time.time() - start_time
        
        return LayoutDetectionResult(
            elements=elements,
            reading_order=reading_order,
            page_dimensions=(image.shape[1], image.shape[0]),
            confidence_score=0.6,
            model_used="geometric_fallback",
            processing_time=processing_time,
            metadata={
                'num_elements': len(elements),
                'model_type': 'fallback'
            }
        )
    
    def _map_layoutparser_type(self, lp_type: str) -> LayoutElementType:
        """Map LayoutParser element types to our enum."""
        mapping = {
            'text': LayoutElementType.TEXT,
            'title': LayoutElementType.TITLE,
            'list': LayoutElementType.LIST,
            'table': LayoutElementType.TABLE,
            'figure': LayoutElementType.FIGURE,
            'header': LayoutElementType.HEADER,
            'footer': LayoutElementType.FOOTER
        }
        return mapping.get(lp_type.lower(), LayoutElementType.UNKNOWN)
    
    # PaddleOCR inactive — kept for future use
    # def _classify_paddleocr_element(self, bbox: Tuple[int, int, int, int],
    #                               image_shape: Tuple[int, int, int]) -> LayoutElementType:
    #     """Classify PaddleOCR detected element based on geometry."""
    #     x1, y1, x2, y2 = bbox
    #     height, width = image_shape[:2]
    #
    #     element_width = x2 - x1
    #     element_height = y2 - y1
    #     aspect_ratio = element_width / element_height
    #
    #     # Position-based classification
    #     relative_y = y1 / height
    #
    #     if relative_y < 0.15:
    #         return LayoutElementType.HEADER
    #     elif relative_y > 0.85:
    #         return LayoutElementType.FOOTER
    #     elif aspect_ratio > 3.0 and element_height < height * 0.05:
    #         return LayoutElementType.TITLE
    #     elif aspect_ratio < 0.5:
    #         return LayoutElementType.COLUMN
    #     else:
    #         return LayoutElementType.PARAGRAPH
    
    def _calculate_reading_order(self, elements: List[LayoutElement]) -> List[int]:
        """Calculate reading order for layout elements."""
        if not elements:
            return []
        
        # Sort by Y coordinate first (top to bottom), then X coordinate (left to right)
        indexed_elements = [(i, elem) for i, elem in enumerate(elements)]
        
        # Group elements by approximate Y position (allowing for slight variations)
        y_groups = []
        sorted_by_y = sorted(indexed_elements, key=lambda x: x[1].bbox[1])
        
        current_group = [sorted_by_y[0]]
        current_y = sorted_by_y[0][1].bbox[1]
        
        for idx_elem in sorted_by_y[1:]:
            y_pos = idx_elem[1].bbox[1]
            # If element is within 20 pixels vertically, consider it same row
            if abs(y_pos - current_y) <= 20:
                current_group.append(idx_elem)
            else:
                # Sort current group by X coordinate
                current_group.sort(key=lambda x: x[1].bbox[0])
                y_groups.append(current_group)
                current_group = [idx_elem]
                current_y = y_pos
        
        # Don't forget the last group
        if current_group:
            current_group.sort(key=lambda x: x[1].bbox[0])
            y_groups.append(current_group)
        
        # Flatten groups to get reading order indices
        reading_order = []
        for group in y_groups:
            reading_order.extend([idx for idx, _ in group])
        
        return reading_order
    
    def _apply_medical_heuristics(self, elements: List[LayoutElement], 
                                image_shape: Tuple[int, int, int]) -> List[LayoutElement]:
        """Apply medical document-specific layout heuristics."""
        height, width = image_shape[:2]
        
        for element in elements:
            x1, y1, x2, y2 = element.bbox
            relative_y_start = y1 / height
            relative_y_end = y2 / height
            
            # Check against medical layout patterns
            for pattern_name, pattern_info in self.medical_layout_patterns.items():
                y_min, y_max = pattern_info['y_range']
                
                # If element falls within pattern range
                if (relative_y_start >= y_min and relative_y_end <= y_max) or \
                   (relative_y_start <= y_min and relative_y_end >= y_max):
                    
                    # Adjust element type based on medical context
                    if pattern_name == 'letterhead' and element.element_type == LayoutElementType.TEXT:
                        element.element_type = LayoutElementType.HEADER
                    elif pattern_name == 'patient_info' and element.element_type == LayoutElementType.PARAGRAPH:
                        element.element_type = LayoutElementType.TABLE
                    elif pattern_name == 'signatures' and element.element_type == LayoutElementType.TEXT:
                        element.element_type = LayoutElementType.FIGURE
                    
                    # Add pattern information to properties
                    element.properties['medical_pattern'] = pattern_name
                    element.properties['pattern_confidence'] = 0.8
                    
                    break
        
        return elements
    
    def _filter_overlapping_elements(self, existing_elements: List[LayoutElement], 
                                   new_elements: List[LayoutElement], 
                                   iou_threshold: float = 0.5) -> List[LayoutElement]:
        """Filter out overlapping elements from new detections."""
        filtered = []
        
        for new_elem in new_elements:
            is_overlapping = False
            
            for existing_elem in existing_elements:
                iou = self._calculate_iou(new_elem.bbox, existing_elem.bbox)
                if iou > iou_threshold:
                    is_overlapping = True
                    break
            
            if not is_overlapping:
                filtered.append(new_elem)
        
        return filtered
    
    def _merge_similar_elements(self, elements: List[LayoutElement], 
                              distance_threshold: int = 10) -> List[LayoutElement]:
        """Merge elements that are very close to each other."""
        if not elements:
            return elements
        
        merged = []
        used = set()
        
        for i, elem1 in enumerate(elements):
            if i in used:
                continue
            
            # Find elements to merge with current element
            merge_candidates = [elem1]
            merge_indices = {i}
            
            for j, elem2 in enumerate(elements[i+1:], i+1):
                if j in used:
                    continue
                
                # Check if elements are close and of same type
                if (elem1.element_type == elem2.element_type and 
                    self._are_elements_adjacent(elem1.bbox, elem2.bbox, distance_threshold)):
                    merge_candidates.append(elem2)
                    merge_indices.add(j)
            
            # Merge the candidates
            if len(merge_candidates) > 1:
                merged_element = self._merge_element_list(merge_candidates)
                merged.append(merged_element)
            else:
                merged.append(elem1)
            
            used.update(merge_indices)
        
        return merged
    
    def _calculate_iou(self, bbox1: Tuple[int, int, int, int], 
                      bbox2: Tuple[int, int, int, int]) -> float:
        """Calculate Intersection over Union of two bounding boxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Calculate union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _are_elements_adjacent(self, bbox1: Tuple[int, int, int, int], 
                              bbox2: Tuple[int, int, int, int], 
                              threshold: int) -> bool:
        """Check if two bounding boxes are adjacent within threshold."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Check horizontal adjacency
        horizontal_gap = min(abs(x2_1 - x1_2), abs(x2_2 - x1_1))
        
        # Check vertical adjacency  
        vertical_gap = min(abs(y2_1 - y1_2), abs(y2_2 - y1_1))
        
        # Elements are adjacent if they're close in at least one dimension
        return horizontal_gap <= threshold or vertical_gap <= threshold
    
    def _merge_element_list(self, elements: List[LayoutElement]) -> LayoutElement:
        """Merge a list of elements into a single element."""
        if not elements:
            raise ValueError("Cannot merge empty element list")
        
        if len(elements) == 1:
            return elements[0]
        
        # Calculate bounding box that encompasses all elements
        min_x = min(elem.bbox[0] for elem in elements)
        min_y = min(elem.bbox[1] for elem in elements)
        max_x = max(elem.bbox[2] for elem in elements)
        max_y = max(elem.bbox[3] for elem in elements)
        
        # Use the element type of the largest element
        largest_elem = max(elements, key=lambda e: 
                          (e.bbox[2] - e.bbox[0]) * (e.bbox[3] - e.bbox[1]))
        
        # Average confidence
        avg_confidence = sum(elem.confidence for elem in elements) / len(elements)
        
        # Merge properties
        merged_properties = {}
        for elem in elements:
            if elem.properties:
                merged_properties.update(elem.properties)
        
        merged_properties['merged_from'] = len(elements)
        merged_properties['area'] = (max_x - min_x) * (max_y - min_y)
        merged_properties['aspect_ratio'] = (max_x - min_x) / max((max_y - min_y), 1)
        
        return LayoutElement(
            element_type=largest_elem.element_type,
            bbox=(min_x, min_y, max_x, max_y),
            confidence=avg_confidence,
            text_content=largest_elem.text_content,
            properties=merged_properties
        )
    
    def visualize_layout(self, image: np.ndarray, 
                        result: LayoutDetectionResult, 
                        show_labels: bool = True) -> np.ndarray:
        """
        Visualize detected layout elements on the image.
        
        Args:
            image: Original image
            result: Layout detection result
            show_labels: Whether to show element type labels
            
        Returns:
            Annotated image
        """
        annotated = image.copy()
        
        # Color map for different element types
        color_map = {
            LayoutElementType.TEXT: (0, 255, 0),      # Green
            LayoutElementType.TITLE: (255, 0, 0),     # Red
            LayoutElementType.PARAGRAPH: (0, 255, 0), # Green
            LayoutElementType.HEADER: (255, 0, 255),  # Magenta
            LayoutElementType.FOOTER: (255, 255, 0),  # Cyan
            LayoutElementType.TABLE: (0, 0, 255),     # Blue
            LayoutElementType.FIGURE: (128, 0, 128),  # Purple
            LayoutElementType.LIST: (255, 165, 0),    # Orange
            LayoutElementType.UNKNOWN: (128, 128, 128) # Gray
        }
        
        for i, element in enumerate(result.elements):
            x1, y1, x2, y2 = element.bbox
            color = color_map.get(element.element_type, (128, 128, 128))
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            if show_labels:
                # Add element type label
                label = f"{element.element_type.value} ({element.confidence:.2f})"
                
                # Calculate text position
                (text_width, text_height), baseline = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                
                # Draw label background
                cv2.rectangle(annotated, 
                             (x1, y1 - text_height - baseline - 5),
                             (x1 + text_width + 5, y1), 
                             color, -1)
                
                # Draw label text
                cv2.putText(annotated, label, (x1 + 2, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Add reading order number
                order_pos = result.reading_order.index(i) if i in result.reading_order else -1
                if order_pos >= 0:
                    cv2.circle(annotated, (x1 + 15, y1 + 15), 12, (0, 0, 255), -1)
                    cv2.putText(annotated, str(order_pos + 1), (x1 + 10, y1 + 20),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return annotated

def test_layout_detection():
    """Test function for layout detection."""
    # Create a test image
    test_image = np.zeros((800, 600, 3), dtype=np.uint8)
    test_image.fill(255)  # White background
    
    # Add some test rectangles to simulate document elements
    cv2.rectangle(test_image, (50, 50), (550, 100), (0, 0, 0), 2)  # Header
    cv2.rectangle(test_image, (50, 120), (280, 300), (0, 0, 0), 2) # Left column
    cv2.rectangle(test_image, (300, 120), (550, 300), (0, 0, 0), 2) # Right column
    cv2.rectangle(test_image, (50, 320), (550, 500), (0, 0, 0), 2) # Table
    cv2.rectangle(test_image, (50, 720), (550, 750), (0, 0, 0), 2) # Footer
    
    # Initialize detector
    detector = LayoutDetector()
    
    # Test detection
    result = detector.detect_layout(test_image)
    
    print(f"Detected {len(result.elements)} layout elements")
    print(f"Processing time: {result.processing_time:.3f}s")
    print(f"Model used: {result.model_used}")
    print(f"Confidence: {result.confidence_score:.3f}")
    
    for i, element in enumerate(result.elements):
        print(f"Element {i}: {element.element_type.value} at {element.bbox} "
              f"(confidence: {element.confidence:.3f})")
    
    return result

if __name__ == "__main__":
    test_layout_detection()