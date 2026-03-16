"""
Form Detection Module for Healthcare OCR
Provides advanced form key-value pair detection with bounding boxes
for medical forms, intake sheets, and structured documents.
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
import re

from ...core.exceptions import ImageProcessingError, ValidationError
from ...core.types import ProcessingResult

# Configure logging
logger = logging.getLogger(__name__)

class FieldType(Enum):
    TEXT_INPUT = "text_input"
    NUMERIC_INPUT = "numeric_input"
    DATE_INPUT = "date_input"
    CHECKBOX = "checkbox"
    RADIO_BUTTON = "radio_button"
    DROPDOWN = "dropdown"
    SIGNATURE = "signature"
    MULTI_LINE_TEXT = "multi_line_text"
    TABLE_CELL = "table_cell"
    UNKNOWN = "unknown"

class FormStructure(Enum):
    SINGLE_COLUMN = "single_column"
    MULTI_COLUMN = "multi_column"
    TABULAR = "tabular"
    MIXED = "mixed"
    INTAKE_FORM = "intake_form"
    INSURANCE_FORM = "insurance_form"
    MEDICAL_HISTORY = "medical_history"

class AssociationMethod(Enum):
    HORIZONTAL_PROXIMITY = "horizontal_proximity"
    VERTICAL_ALIGNMENT = "vertical_alignment"
    CONTAINMENT = "containment"
    LINE_FOLLOWING = "line_following"
    PATTERN_MATCHING = "pattern_matching"

@dataclass
class FormField:
    """Represents a detected form field"""
    field_id: int
    field_type: FieldType
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    is_filled: bool
    fill_confidence: float
    content_text: Optional[str]  # If pre-filled or handwritten
    expected_data_type: str  # 'text', 'number', 'date', 'boolean'
    properties: Dict[str, Any]

@dataclass
class KeyValuePair:
    """Represents a detected key-value pair in a form"""
    pair_id: int
    key_text: str
    key_bbox: Tuple[int, int, int, int]
    value_field: Optional[FormField]
    value_bbox: Tuple[int, int, int, int]
    association_method: AssociationMethod
    association_confidence: float
    spatial_relationship: str  # 'right', 'below', 'above', 'left'
    distance: float  # Distance between key and value
    properties: Dict[str, Any]

@dataclass
class FormSection:
    """Represents a logical section within a form"""
    section_id: int
    section_title: Optional[str]
    bounding_box: Tuple[int, int, int, int]
    key_value_pairs: List[KeyValuePair]
    standalone_fields: List[FormField]
    section_type: str  # 'patient_info', 'medical_history', 'insurance', etc.
    confidence: float

@dataclass
class FormDetectionResult:
    """Results of form detection analysis"""
    form_structure: FormStructure
    sections: List[FormSection]
    key_value_pairs: List[KeyValuePair]
    standalone_fields: List[FormField]
    form_completion_ratio: float
    processing_time: float
    detection_confidence: float
    analysis_details: Dict[str, Any]

class FormDetector:
    """
    Advanced form detection processor for healthcare documents.
    Identifies form structures, key-value pairs, and field types.
    """

    def __init__(self):
        """Initialize the form detector"""
        self.logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        
        # Detection parameters
        self.detection_params = {
            'min_field_area': 100,
            'max_field_aspect_ratio': 20.0,
            'key_value_max_distance': 200,
            'text_line_height_tolerance': 0.3,
            'fill_detection_threshold': 0.1,
            'association_confidence_threshold': 0.5,
        }
        
        # Medical form field patterns
        self.medical_patterns = {
            'patient_name': [r'patient\s+name', r'full\s+name', r'name:', r'^name$'],
            'date_of_birth': [r'date\s+of\s+birth', r'dob', r'birth\s+date', r'd\.o\.b'],
            'medical_record': [r'medical\s+record', r'mrn', r'patient\s+id', r'record\s+number'],
            'insurance_id': [r'insurance\s+id', r'policy\s+number', r'member\s+id'],
            'phone': [r'phone', r'telephone', r'contact\s+number'],
            'address': [r'address', r'street', r'home\s+address'],
            'emergency_contact': [r'emergency\s+contact', r'in\s+case\s+of\s+emergency'],
            'allergies': [r'allergies', r'drug\s+allergies', r'medication\s+allergies'],
            'medications': [r'current\s+medications', r'medications', r'prescriptions'],
            'symptoms': [r'symptoms', r'chief\s+complaint', r'present\s+illness'],
            'date': [r'date', r'\d{1,2}\/\d{1,2}\/\d{2,4}', r'\d{1,2}-\d{1,2}-\d{2,4}'],
        }

    def detect_forms(self, image: Union[np.ndarray, Image.Image]) -> FormDetectionResult:
        """
        Detect form structure and key-value pairs in the document
        
        Args:
            image: Input document image
            
        Returns:
            FormDetectionResult: Comprehensive form detection results
            
        Raises:
            ImageProcessingError: If form detection fails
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
            
            # Preprocess image for form detection
            processed_image = self._preprocess_for_form_detection(gray)
            
            # Detect text regions (potential keys and labels)
            text_regions = self._detect_text_regions(processed_image)
            
            # Detect form fields (input areas)
            form_fields = self._detect_form_fields(processed_image, gray)
            
            # Associate keys with values using multiple methods
            key_value_pairs = self._associate_keys_with_values(text_regions, form_fields, gray)
            
            # Group into logical sections
            form_sections = self._group_into_sections(key_value_pairs, form_fields, gray.shape)
            
            # Analyze overall form structure
            form_structure = self._analyze_form_structure(form_sections, key_value_pairs, gray.shape)
            
            # Calculate form completion ratio
            completion_ratio = self._calculate_completion_ratio(key_value_pairs, form_fields)
            
            # Calculate detection confidence
            detection_confidence = self._calculate_detection_confidence(
                key_value_pairs, form_sections, form_fields
            )
            
            processing_time = time.time() - start_time
            
            # Identify standalone fields (not part of key-value pairs)
            standalone_fields = self._identify_standalone_fields(form_fields, key_value_pairs)
            
            # Create analysis details
            analysis_details = {
                'total_text_regions': len(text_regions),
                'total_form_fields': len(form_fields),
                'successful_associations': len(key_value_pairs),
                'standalone_fields': len(standalone_fields),
                'form_sections': len(form_sections),
                'average_association_confidence': np.mean([kv.association_confidence for kv in key_value_pairs]) if key_value_pairs else 0.0,
            }
            
            result = FormDetectionResult(
                form_structure=form_structure,
                sections=form_sections,
                key_value_pairs=key_value_pairs,
                standalone_fields=standalone_fields,
                form_completion_ratio=completion_ratio,
                processing_time=processing_time,
                detection_confidence=detection_confidence,
                analysis_details=analysis_details
            )
            
            self.logger.info(f"Form detection completed: {len(key_value_pairs)} key-value pairs found, "
                           f"{len(form_sections)} sections, confidence={detection_confidence:.3f}")
            
            return result
            
        except Exception as e:
            raise ImageProcessingError(f"Form detection failed: {str(e)}")

    def _preprocess_for_form_detection(self, gray: np.ndarray) -> np.ndarray:
        """Preprocess image for optimal form element detection"""
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Adaptive thresholding for better separation
        binary = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Remove small noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        return cleaned

    def _detect_text_regions(self, binary_image: np.ndarray) -> List[Dict[str, Any]]:
        """Detect text regions that could be form labels or keys"""
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_image, connectivity=8
        )
        
        text_regions = []
        
        for i in range(1, num_labels):  # Skip background
            x, y, w, h, area = stats[i]
            
            # Filter by size and aspect ratio (typical for text)
            if area < 50:  # Too small
                continue
            
            aspect_ratio = w / max(h, 1)
            if aspect_ratio > 15 or aspect_ratio < 0.1:  # Too extreme
                continue
            
            # Extract the component
            component_mask = (labels == i).astype(np.uint8) * 255
            
            text_region = {
                'id': i,
                'bbox': (x, y, w, h),
                'area': area,
                'aspect_ratio': aspect_ratio,
                'centroid': centroids[i],
                'mask': component_mask[y:y+h, x:x+w],
                'is_potential_key': self._is_potential_form_key(w, h, area),
                'estimated_text_length': w // 8,  # Rough character estimate
            }
            
            text_regions.append(text_region)
        
        return text_regions

    def _detect_form_fields(self, binary_image: np.ndarray, gray: np.ndarray) -> List[FormField]:
        """Detect form input fields (text boxes, checkboxes, etc.)"""
        form_fields = []
        field_id = 0
        
        # Method 1: Detect rectangular outlines (text boxes)
        text_fields = self._detect_text_input_fields(binary_image, gray)
        for field_data in text_fields:
            field = FormField(
                field_id=field_id,
                field_type=field_data['type'],
                bounding_box=field_data['bbox'],
                is_filled=field_data['is_filled'],
                fill_confidence=field_data['fill_confidence'],
                content_text=field_data.get('content'),
                expected_data_type=field_data['data_type'],
                properties=field_data.get('properties', {})
            )
            form_fields.append(field)
            field_id += 1
        
        # Method 2: Detect checkboxes and radio buttons
        choice_fields = self._detect_choice_fields(binary_image, gray)
        for field_data in choice_fields:
            field = FormField(
                field_id=field_id,
                field_type=field_data['type'],
                bounding_box=field_data['bbox'],
                is_filled=field_data['is_filled'],
                fill_confidence=field_data['fill_confidence'],
                content_text=None,
                expected_data_type='boolean',
                properties=field_data.get('properties', {})
            )
            form_fields.append(field)
            field_id += 1
        
        # Method 3: Detect signature areas
        signature_fields = self._detect_signature_fields(binary_image, gray)
        for field_data in signature_fields:
            field = FormField(
                field_id=field_id,
                field_type=FieldType.SIGNATURE,
                bounding_box=field_data['bbox'],
                is_filled=field_data['is_filled'],
                fill_confidence=field_data['fill_confidence'],
                content_text=None,
                expected_data_type='signature',
                properties=field_data.get('properties', {})
            )
            form_fields.append(field)
            field_id += 1
        
        return form_fields

    def _detect_text_input_fields(self, binary_image: np.ndarray, gray: np.ndarray) -> List[Dict[str, Any]]:
        """Detect text input fields (boxes, lines, areas)"""
        text_fields = []
        
        # Method 1: Detect horizontal lines (underlines for text input)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        horizontal_lines = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Find line contours
        contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter for reasonable input line dimensions
            if w > 50 and h <= 5 and w > h * 5:  # Long, thin lines
                # Expand to create input area (add height above the line)
                input_area = (x, max(0, y - 20), w, 25)
                
                # Analyze content above the line
                content_area = gray[max(0, y-20):y, x:x+w] if y > 20 else None
                is_filled, fill_confidence = self._analyze_field_content(content_area)
                
                field_data = {
                    'type': FieldType.TEXT_INPUT,
                    'bbox': input_area,
                    'is_filled': is_filled,
                    'fill_confidence': fill_confidence,
                    'data_type': 'text',
                    'properties': {'line_based': True, 'line_length': w}
                }
                text_fields.append(field_data)
        
        # Method 2: Detect rectangular boxes
        # Create kernel to find rectangular structures
        rect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        morph = cv2.morphologyEx(binary_image, cv2.MORPH_CLOSE, rect_kernel)
        
        contours, _ = cv2.findContours(morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            
            # Filter for text box dimensions
            if (50 <= w <= 400 and 15 <= h <= 100 and 
                area > self.detection_params['min_field_area'] and
                w / h <= self.detection_params['max_field_aspect_ratio']):
                
                # Check if it's likely a text input box
                if self._is_likely_text_box(contour, binary_image[y:y+h, x:x+w]):
                    # Analyze content
                    content_area = gray[y:y+h, x:x+w]
                    is_filled, fill_confidence = self._analyze_field_content(content_area)
                    
                    # Determine likely data type based on size and context
                    data_type = self._infer_data_type_from_dimensions(w, h)
                    field_type = self._infer_field_type_from_data_type(data_type)
                    
                    field_data = {
                        'type': field_type,
                        'bbox': (x, y, w, h),
                        'is_filled': is_filled,
                        'fill_confidence': fill_confidence,
                        'data_type': data_type,
                        'properties': {'box_based': True, 'area': area}
                    }
                    text_fields.append(field_data)
        
        return text_fields

    def _detect_choice_fields(self, binary_image: np.ndarray, gray: np.ndarray) -> List[Dict[str, Any]]:
        """Detect checkboxes and radio buttons"""
        choice_fields = []
        
        # Find small square/circular regions
        contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            
            # Filter for checkbox/radio button size
            if (10 <= w <= 50 and 10 <= h <= 50 and 
                abs(w - h) <= min(w, h) * 0.3):  # Roughly square
                
                # Analyze the shape
                approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
                
                # Determine if checkbox (square) or radio button (circular)
                if len(approx) >= 8:  # More vertices = more circular
                    field_type = FieldType.RADIO_BUTTON
                else:
                    field_type = FieldType.CHECKBOX
                
                # Check if filled
                roi = gray[y:y+h, x:x+w]
                is_filled, fill_confidence = self._analyze_checkbox_fill(roi)
                
                field_data = {
                    'type': field_type,
                    'bbox': (x, y, w, h),
                    'is_filled': is_filled,
                    'fill_confidence': fill_confidence,
                    'properties': {
                        'shape_vertices': len(approx),
                        'shape_area': cv2.contourArea(contour),
                        'solidity': cv2.contourArea(contour) / cv2.contourArea(cv2.convexHull(contour))
                    }
                }
                choice_fields.append(field_data)
        
        return choice_fields

    def _detect_signature_fields(self, binary_image: np.ndarray, gray: np.ndarray) -> List[Dict[str, Any]]:
        """Detect signature areas"""
        signature_fields = []
        
        # Look for horizontal lines that might indicate signature areas
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (100, 1))
        horizontal_lines = cv2.morphologyEx(binary_image, cv2.MORPH_OPEN, horizontal_kernel)
        
        contours, _ = cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Signature lines are typically long and thin
            if w > 100 and h <= 3:
                # Create signature area above the line
                sig_height = 40  # Standard signature height
                sig_area = (x, max(0, y - sig_height), w, sig_height)
                
                # Check for signature content
                content_area = gray[max(0, y-sig_height):y, x:x+w] if y > sig_height else None
                is_filled, fill_confidence = self._analyze_signature_content(content_area)
                
                field_data = {
                    'type': FieldType.SIGNATURE,
                    'bbox': sig_area,
                    'is_filled': is_filled,
                    'fill_confidence': fill_confidence,
                    'properties': {'line_based': True, 'signature_width': w}
                }
                signature_fields.append(field_data)
        
        return signature_fields

    def _associate_keys_with_values(self, text_regions: List[Dict[str, Any]], 
                                  form_fields: List[FormField], 
                                  gray: np.ndarray) -> List[KeyValuePair]:
        """Associate text labels (keys) with form fields (values)"""
        key_value_pairs = []
        pair_id = 0
        
        for text_region in text_regions:
            if not text_region['is_potential_key']:
                continue
            
            text_bbox = text_region['bbox']
            text_center = (text_bbox[0] + text_bbox[2]//2, text_bbox[1] + text_bbox[3]//2)
            
            # Try to associate with nearby form fields
            best_field = None
            best_confidence = 0.0
            best_method = None
            best_relationship = None
            best_distance = float('inf')
            
            for field in form_fields:
                field_bbox = field.bounding_box
                field_center = (field_bbox[0] + field_bbox[2]//2, field_bbox[1] + field_bbox[3]//2)
                
                # Calculate distance
                distance = np.sqrt((text_center[0] - field_center[0])**2 + 
                                 (text_center[1] - field_center[1])**2)
                
                if distance > self.detection_params['key_value_max_distance']:
                    continue
                
                # Try different association methods
                association_results = self._try_association_methods(
                    text_region, field, text_center, field_center, distance
                )
                
                for method, confidence, relationship in association_results:
                    if confidence > best_confidence and confidence > self.detection_params['association_confidence_threshold']:
                        best_field = field
                        best_confidence = confidence
                        best_method = method
                        best_relationship = relationship
                        best_distance = distance
            
            # Create key-value pair if association found
            if best_field and best_confidence > self.detection_params['association_confidence_threshold']:
                # Extract key text (simplified - would use OCR in practice)
                key_text = self._extract_key_text(text_region, gray)
                
                kv_pair = KeyValuePair(
                    pair_id=pair_id,
                    key_text=key_text,
                    key_bbox=text_bbox,
                    value_field=best_field,
                    value_bbox=best_field.bounding_box,
                    association_method=best_method,
                    association_confidence=best_confidence,
                    spatial_relationship=best_relationship,
                    distance=best_distance,
                    properties={
                        'key_area': text_region['area'],
                        'field_type': best_field.field_type.value,
                        'medical_category': self._classify_medical_field(key_text)
                    }
                )
                
                key_value_pairs.append(kv_pair)
                pair_id += 1
        
        return key_value_pairs

    def _try_association_methods(self, text_region: Dict[str, Any], field: FormField,
                               text_center: Tuple[int, int], field_center: Tuple[int, int], 
                               distance: float) -> List[Tuple[AssociationMethod, float, str]]:
        """Try different methods to associate a key with a value"""
        results = []
        
        text_bbox = text_region['bbox']
        field_bbox = field.bounding_box
        
        # Method 1: Horizontal proximity (key to the left of field)
        if (field_center[0] > text_center[0] and  # Field is to the right
            abs(field_center[1] - text_center[1]) < 30):  # Similar vertical position
            
            horizontal_distance = field_center[0] - text_center[0]
            confidence = max(0.0, 1.0 - horizontal_distance / 200.0)  # Closer = higher confidence
            results.append((AssociationMethod.HORIZONTAL_PROXIMITY, confidence, 'right'))
        
        # Method 2: Vertical alignment (key above field)
        if (text_center[1] < field_center[1] and  # Text is above field
            abs(text_center[0] - field_center[0]) < 50):  # Similar horizontal position
            
            vertical_distance = field_center[1] - text_center[1]
            confidence = max(0.0, 1.0 - vertical_distance / 100.0)
            results.append((AssociationMethod.VERTICAL_ALIGNMENT, confidence, 'below'))
        
        # Method 3: Line following (for underline-based fields)
        if field.field_type == FieldType.TEXT_INPUT and field.properties.get('line_based', False):
            # Check if text is directly above the line
            if (text_bbox[1] + text_bbox[3] <= field_bbox[1] and  # Text ends above field
                abs(text_bbox[0] - field_bbox[0]) < 20):  # Horizontally aligned
                
                confidence = 0.9  # High confidence for line-following pattern
                results.append((AssociationMethod.LINE_FOLLOWING, confidence, 'below'))
        
        # Method 4: Containment (key and field in same container)
        # This would require more complex analysis of surrounding structure
        
        return results

    def _group_into_sections(self, key_value_pairs: List[KeyValuePair], 
                           form_fields: List[FormField], 
                           image_shape: Tuple[int, int]) -> List[FormSection]:
        """Group key-value pairs into logical form sections"""
        if not key_value_pairs and not form_fields:
            return []
        
        # Simple sectioning based on vertical position
        sections = []
        section_id = 0
        
        # Combine all elements for sectioning
        all_elements = []
        for kv in key_value_pairs:
            all_elements.append({
                'type': 'kv_pair',
                'object': kv,
                'y_pos': kv.key_bbox[1],
                'bbox': kv.key_bbox
            })
        
        for field in form_fields:
            # Check if field is already part of a key-value pair
            if not any(kv.value_field and kv.value_field.field_id == field.field_id for kv in key_value_pairs):
                all_elements.append({
                    'type': 'standalone_field',
                    'object': field,
                    'y_pos': field.bounding_box[1],
                    'bbox': field.bounding_box
                })
        
        if not all_elements:
            return []
        
        # Sort by vertical position
        all_elements.sort(key=lambda x: x['y_pos'])
        
        # Group into sections based on vertical gaps
        current_section_elements = []
        section_gap_threshold = image_shape[0] * 0.1  # 10% of image height
        
        for i, element in enumerate(all_elements):
            if (i > 0 and 
                element['y_pos'] - all_elements[i-1]['y_pos'] > section_gap_threshold):
                
                # Create section from current elements
                if current_section_elements:
                    section = self._create_section_from_elements(current_section_elements, section_id)
                    sections.append(section)
                    section_id += 1
                    current_section_elements = []
            
            current_section_elements.append(element)
        
        # Add final section
        if current_section_elements:
            section = self._create_section_from_elements(current_section_elements, section_id)
            sections.append(section)
        
        return sections

    def _create_section_from_elements(self, elements: List[Dict[str, Any]], 
                                    section_id: int) -> FormSection:
        """Create a form section from a list of elements"""
        section_kv_pairs = []
        standalone_fields = []
        
        # Calculate bounding box
        min_x = min(e['bbox'][0] for e in elements)
        min_y = min(e['bbox'][1] for e in elements)
        max_x = max(e['bbox'][0] + e['bbox'][2] for e in elements)
        max_y = max(e['bbox'][1] + e['bbox'][3] for e in elements)
        
        section_bbox = (min_x, min_y, max_x - min_x, max_y - min_y)
        
        # Separate elements by type
        for element in elements:
            if element['type'] == 'kv_pair':
                section_kv_pairs.append(element['object'])
            else:
                standalone_fields.append(element['object'])
        
        # Determine section type based on content
        section_type = self._classify_section_type(section_kv_pairs, standalone_fields)
        
        # Calculate section confidence
        confidence = self._calculate_section_confidence(section_kv_pairs, standalone_fields)
        
        return FormSection(
            section_id=section_id,
            section_title=None,  # Would be determined from content analysis
            bounding_box=section_bbox,
            key_value_pairs=section_kv_pairs,
            standalone_fields=standalone_fields,
            section_type=section_type,
            confidence=confidence
        )

    # Helper methods
    def _is_potential_form_key(self, width: int, height: int, area: int) -> bool:
        """Determine if a text region could be a form key/label"""
        # Form keys are typically:
        # - Not too large (not paragraphs)
        # - Reasonable aspect ratio
        # - Sufficient area to contain meaningful text
        
        if area < 200 or area > 5000:
            return False
        
        aspect_ratio = width / max(height, 1)
        if aspect_ratio < 0.5 or aspect_ratio > 10:
            return False
        
        # Prefer shorter, wider text (typical for labels)
        return width > height

    def _is_likely_text_box(self, contour: np.ndarray, roi: np.ndarray) -> bool:
        """Check if a contour represents a text input box"""
        # Check rectangularity
        rect_area = cv2.contourArea(contour)
        bbox_area = cv2.boundingRect(contour)[2] * cv2.boundingRect(contour)[3]
        
        if bbox_area > 0:
            rectangularity = rect_area / bbox_area
            if rectangularity < 0.7:  # Not rectangular enough
                return False
        
        # Check if the interior is mostly empty (typical for input boxes)
        fill_ratio = np.sum(roi > 0) / roi.size if roi.size > 0 else 0
        return fill_ratio < 0.3  # Less than 30% filled

    def _analyze_field_content(self, content_area: Optional[np.ndarray]) -> Tuple[bool, float]:
        """Analyze if a form field contains content"""
        if content_area is None or content_area.size == 0:
            return False, 0.0
        
        # Calculate content density
        content_pixels = np.sum(content_area < 128)  # Dark pixels
        total_pixels = content_area.size
        
        content_ratio = content_pixels / total_pixels
        
        # Threshold for "filled" field
        is_filled = content_ratio > self.detection_params['fill_detection_threshold']
        confidence = min(1.0, content_ratio * 3)  # Scale confidence
        
        return is_filled, confidence

    def _analyze_checkbox_fill(self, roi: np.ndarray) -> Tuple[bool, float]:
        """Analyze if a checkbox is filled/checked"""
        if roi.size == 0:
            return False, 0.0
        
        # For checkboxes, look for marks in the center area
        h, w = roi.shape
        center_area = roi[h//4:3*h//4, w//4:3*w//4]
        
        if center_area.size == 0:
            return False, 0.0
        
        # Check for dark pixels in center (check mark or X)
        dark_pixels = np.sum(center_area < 128)
        center_pixels = center_area.size
        
        fill_ratio = dark_pixels / center_pixels
        
        is_filled = fill_ratio > 0.2  # 20% threshold for checkbox
        confidence = min(1.0, fill_ratio * 2)
        
        return is_filled, confidence

    def _analyze_signature_content(self, content_area: Optional[np.ndarray]) -> Tuple[bool, float]:
        """Analyze if a signature area contains a signature"""
        if content_area is None or content_area.size == 0:
            return False, 0.0
        
        # Signatures have irregular, connected strokes
        # Look for content with moderate density and complexity
        content_ratio = np.sum(content_area < 128) / content_area.size
        
        # Signatures typically have 5-40% coverage
        if 0.05 <= content_ratio <= 0.4:
            # Additional complexity check could be added
            confidence = min(1.0, content_ratio * 5)
            return True, confidence
        
        return False, 0.0

    def _infer_data_type_from_dimensions(self, width: int, height: int) -> str:
        """Infer expected data type from field dimensions"""
        aspect_ratio = width / max(height, 1)
        
        if width < 100:
            return 'short_text'  # Short fields like initials, codes
        elif aspect_ratio > 8:
            return 'text'  # Long text fields
        elif height > width:
            return 'multi_line_text'  # Tall fields for multiple lines
        elif 50 <= width <= 150:
            return 'date'  # Common date field size
        else:
            return 'text'  # Default

    def _infer_field_type_from_data_type(self, data_type: str) -> FieldType:
        """Convert data type to field type enum"""
        mapping = {
            'short_text': FieldType.TEXT_INPUT,
            'text': FieldType.TEXT_INPUT,
            'multi_line_text': FieldType.MULTI_LINE_TEXT,
            'date': FieldType.DATE_INPUT,
            'number': FieldType.NUMERIC_INPUT,
        }
        return mapping.get(data_type, FieldType.TEXT_INPUT)

    def _extract_key_text(self, text_region: Dict[str, Any], gray: np.ndarray) -> str:
        """Extract text from a key region (simplified - would use OCR)"""
        # This would normally use OCR to extract actual text
        # For now, return a placeholder based on region properties
        
        bbox = text_region['bbox']
        estimated_chars = text_region['estimated_text_length']
        
        # Return placeholder text based on estimated length
        if estimated_chars < 5:
            return "label"
        elif estimated_chars < 15:
            return "form_field_key"
        else:
            return "long_form_field_description"

    def _classify_medical_field(self, key_text: str) -> str:
        """Classify a field as a specific medical category"""
        key_lower = key_text.lower()
        
        for category, patterns in self.medical_patterns.items():
            for pattern in patterns:
                if re.search(pattern, key_lower):
                    return category
        
        return 'general'

    def _analyze_form_structure(self, sections: List[FormSection], 
                              kv_pairs: List[KeyValuePair], 
                              image_shape: Tuple[int, int]) -> FormStructure:
        """Analyze overall form structure"""
        if not sections and not kv_pairs:
            return FormStructure.SINGLE_COLUMN
        
        # Simple heuristics for structure classification
        if len(sections) == 1:
            return FormStructure.SINGLE_COLUMN
        elif len(sections) > 3:
            # Check for medical form patterns
            section_types = [s.section_type for s in sections]
            if 'patient_info' in section_types or 'medical_history' in section_types:
                return FormStructure.MEDICAL_HISTORY
            elif 'insurance' in section_types:
                return FormStructure.INSURANCE_FORM
            else:
                return FormStructure.INTAKE_FORM
        else:
            return FormStructure.MULTI_COLUMN

    def _calculate_completion_ratio(self, kv_pairs: List[KeyValuePair], 
                                  form_fields: List[FormField]) -> float:
        """Calculate how much of the form is completed"""
        total_fields = len(form_fields)
        if total_fields == 0:
            return 0.0
        
        filled_fields = sum(1 for field in form_fields if field.is_filled)
        return filled_fields / total_fields

    def _calculate_detection_confidence(self, kv_pairs: List[KeyValuePair], 
                                      sections: List[FormSection], 
                                      form_fields: List[FormField]) -> float:
        """Calculate overall detection confidence"""
        confidence_factors = []
        
        # Key-value association confidence
        if kv_pairs:
            avg_kv_confidence = np.mean([kv.association_confidence for kv in kv_pairs])
            confidence_factors.append(avg_kv_confidence)
        
        # Section organization confidence
        if sections:
            avg_section_confidence = np.mean([s.confidence for s in sections])
            confidence_factors.append(avg_section_confidence)
        
        # Field detection confidence
        if form_fields:
            avg_field_confidence = np.mean([f.fill_confidence for f in form_fields])
            confidence_factors.append(avg_field_confidence * 0.5)  # Weight lower
        
        # Association success rate
        total_possible = len(form_fields)
        successful_associations = len(kv_pairs)
        if total_possible > 0:
            association_rate = successful_associations / total_possible
            confidence_factors.append(association_rate)
        
        return np.mean(confidence_factors) if confidence_factors else 0.0

    def _identify_standalone_fields(self, form_fields: List[FormField], 
                                  kv_pairs: List[KeyValuePair]) -> List[FormField]:
        """Identify fields that are not part of any key-value pair"""
        associated_field_ids = set()
        for kv in kv_pairs:
            if kv.value_field:
                associated_field_ids.add(kv.value_field.field_id)
        
        standalone = []
        for field in form_fields:
            if field.field_id not in associated_field_ids:
                standalone.append(field)
        
        return standalone

    def _classify_section_type(self, kv_pairs: List[KeyValuePair], 
                             standalone_fields: List[FormField]) -> str:
        """Classify the type of a form section"""
        # Analyze key texts to determine section type
        key_texts = [kv.key_text.lower() for kv in kv_pairs]
        combined_text = ' '.join(key_texts)
        
        # Look for medical form patterns
        if any(pattern in combined_text for pattern in ['patient', 'name', 'dob', 'address']):
            return 'patient_info'
        elif any(pattern in combined_text for pattern in ['insurance', 'policy', 'coverage']):
            return 'insurance'
        elif any(pattern in combined_text for pattern in ['allergy', 'medication', 'symptom']):
            return 'medical_history'
        elif any(pattern in combined_text for pattern in ['emergency', 'contact']):
            return 'emergency_contact'
        else:
            return 'general'

    def _calculate_section_confidence(self, kv_pairs: List[KeyValuePair], 
                                    standalone_fields: List[FormField]) -> float:
        """Calculate confidence score for a form section"""
        confidence_factors = []
        
        # Key-value pair quality
        if kv_pairs:
            avg_kv_confidence = np.mean([kv.association_confidence for kv in kv_pairs])
            confidence_factors.append(avg_kv_confidence)
        
        # Section completeness (fewer standalone fields = better organization)
        total_elements = len(kv_pairs) + len(standalone_fields)
        if total_elements > 0:
            organization_score = len(kv_pairs) / total_elements
            confidence_factors.append(organization_score)
        
        # Minimum confidence for having any content
        if not confidence_factors:
            return 0.3
        
        return np.mean(confidence_factors)

def detect_document_forms(image_path: Union[str, Path]) -> FormDetectionResult:
    """
    Convenience function to detect form structure in a medical document image
    
    Args:
        image_path: Path to the image file
        
    Returns:
        FormDetectionResult: Comprehensive form detection results
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Initialize detector
        detector = FormDetector()
        
        # Detect forms
        result = detector.detect_forms(image)
        
        return result
        
    except Exception as e:
        raise ImageProcessingError(f"Failed to detect forms in medical document: {str(e)}")