"""
Tesseract PSM (Page Segmentation Mode) Router for Healthcare Documents.
Intelligently routes different document regions to optimal PSM configurations.
"""

import logging
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import cv2
from .tesseract_engine import TesseractPSM, TesseractOEM, OCRConfig, FieldType

class RegionType(Enum):
    """Types of document regions for PSM routing."""
    HEADER = "header"
    FOOTER = "footer"
    TITLE = "title"
    PARAGRAPH = "paragraph"
    TABLE_CELL = "table_cell"
    FORM_FIELD = "form_field"
    CHECKBOX = "checkbox"
    SIGNATURE = "signature"
    HANDWRITING = "handwriting"
    BARCODE = "barcode"
    STAMP = "stamp"
    WATERMARK = "watermark"
    LIST_ITEM = "list_item"
    COLUMN = "column"
    UNKNOWN = "unknown"

class DocumentType(Enum):
    """Types of medical documents for context-aware routing."""
    CLINICAL_NOTES = "clinical_notes"
    LAB_REPORT = "lab_report"
    PRESCRIPTION = "prescription"
    INSURANCE_FORM = "insurance_form"
    DISCHARGE_SUMMARY = "discharge_summary"
    RADIOLOGY_REPORT = "radiology_report"
    PATHOLOGY_REPORT = "pathology_report"
    CONSENT_FORM = "consent_form"
    MEDICATION_LIST = "medication_list"
    PATIENT_REGISTRATION = "patient_registration"
    UNKNOWN = "unknown"

@dataclass
class PSMRoutingRule:
    """Rule for PSM routing based on region characteristics."""
    region_type: RegionType
    document_type: Optional[DocumentType]
    field_type: Optional[FieldType]
    psm: TesseractPSM
    oem: TesseractOEM
    confidence: float
    conditions: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.conditions is None:
            self.conditions = {}

@dataclass
class RegionAnalysis:
    """Analysis of a document region for PSM routing."""
    region_type: RegionType
    bbox: Tuple[int, int, int, int]
    width: int
    height: int
    aspect_ratio: float
    text_density: float
    line_count: int
    word_count: int
    has_structure: bool
    is_handwritten: bool
    is_printed: bool
    confidence: float
    properties: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.properties is None:
            self.properties = {}

class PSMRouter:
    """Intelligent PSM routing system for healthcare documents."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Initialize routing rules
        self.routing_rules = self._initialize_routing_rules()
        
        # Document type patterns for context
        self.document_patterns = self._initialize_document_patterns()
        
        # Region analysis thresholds
        self.analysis_thresholds = {
            'min_text_density': 0.1,
            'max_aspect_ratio_single_line': 10.0,
            'min_aspect_ratio_column': 0.3,
            'handwriting_confidence_threshold': 0.7
        }
    
    def _initialize_routing_rules(self) -> List[PSMRoutingRule]:
        """Initialize PSM routing rules based on medical document analysis."""
        rules = []
        
        # Header regions - typically single or few lines
        rules.append(PSMRoutingRule(
            region_type=RegionType.HEADER,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.9,
            conditions={'max_lines': 3, 'position': 'top'}
        ))
        
        # Footer regions - similar to headers
        rules.append(PSMRoutingRule(
            region_type=RegionType.FOOTER,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.9,
            conditions={'max_lines': 3, 'position': 'bottom'}
        ))
        
        # Titles - single line, larger text
        rules.append(PSMRoutingRule(
            region_type=RegionType.TITLE,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.95,
            conditions={'max_lines': 1}
        ))
        
        # Paragraph text - block of text
        rules.append(PSMRoutingRule(
            region_type=RegionType.PARAGRAPH,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SINGLE_UNIFORM_BLOCK,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.85,
            conditions={'min_lines': 3}
        ))
        
        # Table cells - single words or short phrases
        rules.append(PSMRoutingRule(
            region_type=RegionType.TABLE_CELL,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SINGLE_WORD,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.8,
            conditions={'max_words': 5}
        ))
        
        # Form fields - specific field types
        rules.append(PSMRoutingRule(
            region_type=RegionType.FORM_FIELD,
            document_type=None,
            field_type=FieldType.PATIENT_NAME,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.9
        ))
        
        rules.append(PSMRoutingRule(
            region_type=RegionType.FORM_FIELD,
            document_type=None,
            field_type=FieldType.DATE,
            psm=TesseractPSM.SINGLE_WORD,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.95
        ))
        
        rules.append(PSMRoutingRule(
            region_type=RegionType.FORM_FIELD,
            document_type=None,
            field_type=FieldType.MRN,
            psm=TesseractPSM.SINGLE_WORD,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.95
        ))
        
        rules.append(PSMRoutingRule(
            region_type=RegionType.FORM_FIELD,
            document_type=None,
            field_type=FieldType.NUMERIC,
            psm=TesseractPSM.SINGLE_WORD,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.95
        ))
        
        # Checkboxes - single character recognition
        rules.append(PSMRoutingRule(
            region_type=RegionType.CHECKBOX,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SINGLE_CHARACTER,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.7
        ))
        
        # Signatures - sparse text mode
        rules.append(PSMRoutingRule(
            region_type=RegionType.SIGNATURE,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SPARSE_TEXT,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.6
        ))
        
        # Handwriting - single text line or sparse
        rules.append(PSMRoutingRule(
            region_type=RegionType.HANDWRITING,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            oem=TesseractOEM.LEGACY_PLUS_LSTM,
            confidence=0.7,
            conditions={'prefer_legacy': True}
        ))
        
        # List items - single vertical block
        rules.append(PSMRoutingRule(
            region_type=RegionType.LIST_ITEM,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SINGLE_VERTICAL_BLOCK,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.8
        ))
        
        # Columns - single column mode
        rules.append(PSMRoutingRule(
            region_type=RegionType.COLUMN,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.SINGLE_COLUMN,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.85
        ))
        
        # Document-specific rules
        
        # Lab reports - often have structured data
        rules.append(PSMRoutingRule(
            region_type=RegionType.TABLE_CELL,
            document_type=DocumentType.LAB_REPORT,
            field_type=None,
            psm=TesseractPSM.SINGLE_WORD,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.9
        ))
        
        # Prescriptions - medication names
        rules.append(PSMRoutingRule(
            region_type=RegionType.FORM_FIELD,
            document_type=DocumentType.PRESCRIPTION,
            field_type=FieldType.MEDICATION,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.85
        ))
        
        # Default fallback rule
        rules.append(PSMRoutingRule(
            region_type=RegionType.UNKNOWN,
            document_type=None,
            field_type=None,
            psm=TesseractPSM.AUTO,
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            confidence=0.5
        ))
        
        return rules
    
    def _initialize_document_patterns(self) -> Dict[DocumentType, Dict[str, Any]]:
        """Initialize patterns for document type detection."""
        return {
            DocumentType.LAB_REPORT: {
                'keywords': ['laboratory', 'lab results', 'specimen', 'reference range'],
                'structure': ['table', 'numeric_values', 'units'],
                'confidence_threshold': 0.7
            },
            DocumentType.PRESCRIPTION: {
                'keywords': ['prescription', 'rx', 'medication', 'dosage', 'refills'],
                'structure': ['medication_names', 'dosage_info'],
                'confidence_threshold': 0.8
            },
            DocumentType.CLINICAL_NOTES: {
                'keywords': ['patient', 'diagnosis', 'treatment', 'history', 'examination'],
                'structure': ['narrative_text', 'sections'],
                'confidence_threshold': 0.6
            },
            DocumentType.DISCHARGE_SUMMARY: {
                'keywords': ['discharge', 'summary', 'admission', 'diagnosis', 'medications'],
                'structure': ['sections', 'medication_list'],
                'confidence_threshold': 0.75
            }
        }
    
    def analyze_region(self, image: np.ndarray, 
                      bbox: Tuple[int, int, int, int],
                      context: Optional[Dict[str, Any]] = None) -> RegionAnalysis:
        """
        Analyze a document region to determine its characteristics.
        
        Args:
            image: Full document image
            bbox: Bounding box of the region (x1, y1, x2, y2)
            context: Additional context information
            
        Returns:
            RegionAnalysis with region characteristics
        """
        x1, y1, x2, y2 = bbox
        region = image[y1:y2, x1:x2]
        
        if region.size == 0:
            return RegionAnalysis(
                region_type=RegionType.UNKNOWN,
                bbox=bbox,
                width=0,
                height=0,
                aspect_ratio=1.0,
                text_density=0.0,
                line_count=0,
                word_count=0,
                has_structure=False,
                is_handwritten=False,
                is_printed=False,
                confidence=0.0
            )
        
        # Basic measurements
        height, width = region.shape[:2]
        aspect_ratio = width / height if height > 0 else 1.0
        
        # Convert to grayscale if needed
        if len(region.shape) == 3:
            gray_region = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        else:
            gray_region = region.copy()
        
        # Analyze text density
        text_density = self._calculate_text_density(gray_region)
        
        # Analyze structure
        line_count = self._estimate_line_count(gray_region)
        word_count = self._estimate_word_count(gray_region)
        has_structure = self._detect_structure(gray_region)
        
        # Handwriting vs printed detection
        is_handwritten, handwriting_confidence = self._detect_handwriting(gray_region)
        is_printed = not is_handwritten
        
        # Determine region type
        region_type = self._classify_region_type(
            width, height, aspect_ratio, text_density, line_count, 
            word_count, has_structure, is_handwritten, context
        )
        
        # Calculate overall confidence
        confidence = self._calculate_region_confidence(
            region_type, text_density, line_count, word_count, handwriting_confidence
        )
        
        return RegionAnalysis(
            region_type=region_type,
            bbox=bbox,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            text_density=text_density,
            line_count=line_count,
            word_count=word_count,
            has_structure=has_structure,
            is_handwritten=is_handwritten,
            is_printed=is_printed,
            confidence=confidence,
            properties={
                'handwriting_confidence': handwriting_confidence,
                'context': context or {}
            }
        )
    
    def route_psm(self, region_analysis: RegionAnalysis,
                  document_type: Optional[DocumentType] = None,
                  field_type: Optional[FieldType] = None) -> OCRConfig:
        """
        Route region to optimal PSM configuration.
        
        Args:
            region_analysis: Analysis of the region
            document_type: Type of document (if known)
            field_type: Type of field (if known)
            
        Returns:
            OCRConfig with optimal settings
        """
        best_rule = None
        best_score = 0.0
        
        for rule in self.routing_rules:
            score = self._calculate_rule_score(
                rule, region_analysis, document_type, field_type
            )
            
            if score > best_score:
                best_rule = rule
                best_score = score
        
        if best_rule:
            # Create OCR config from rule
            config = OCRConfig(
                oem=best_rule.oem,
                psm=best_rule.psm,
                language='eng'
            )
            
            # Apply field-specific configurations
            if field_type:
                config = self._apply_field_specific_config(config, field_type)
            
            # Apply region-specific optimizations
            config = self._apply_region_optimizations(
                config, region_analysis, best_rule
            )
            
            return config
        
        # Fallback to AUTO mode
        return OCRConfig(
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            psm=TesseractPSM.AUTO,
            language='eng'
        )
    
    def _calculate_text_density(self, image: np.ndarray) -> float:
        """Calculate text density in the image."""
        if image.size == 0:
            return 0.0
        
        # Threshold the image
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Calculate text pixel ratio
        text_pixels = np.sum(binary > 0)
        total_pixels = image.size
        
        return text_pixels / total_pixels if total_pixels > 0 else 0.0
    
    def _estimate_line_count(self, image: np.ndarray) -> int:
        """Estimate number of text lines in the image."""
        if image.size == 0:
            return 0
        
        # Horizontal projection
        horizontal_projection = np.sum(image < 128, axis=1)
        
        # Find line boundaries
        line_threshold = np.max(horizontal_projection) * 0.3
        in_line = False
        line_count = 0
        
        for projection in horizontal_projection:
            if projection > line_threshold and not in_line:
                line_count += 1
                in_line = True
            elif projection <= line_threshold:
                in_line = False
        
        return max(line_count, 1)
    
    def _estimate_word_count(self, image: np.ndarray) -> int:
        """Estimate number of words in the image."""
        if image.size == 0:
            return 0
        
        # Simple contour-based word counting
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Morphological operations to connect letters
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1))
        connected = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # Find contours
        contours, _ = cv2.findContours(connected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter small contours
        min_area = 50
        word_contours = [c for c in contours if cv2.contourArea(c) > min_area]
        
        return len(word_contours)
    
    def _detect_structure(self, image: np.ndarray) -> bool:
        """Detect if the region has structured layout (tables, forms)."""
        if image.size == 0:
            return False
        
        # Look for horizontal and vertical lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        
        horizontal_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, vertical_kernel)
        
        # Check if significant lines are present
        h_line_pixels = np.sum(horizontal_lines < 128)
        v_line_pixels = np.sum(vertical_lines < 128)
        
        total_pixels = image.size
        structure_threshold = 0.01  # 1% of pixels
        
        return (h_line_pixels / total_pixels > structure_threshold or
                v_line_pixels / total_pixels > structure_threshold)
    
    def _detect_handwriting(self, image: np.ndarray) -> Tuple[bool, float]:
        """Detect if the region contains handwriting."""
        if image.size == 0:
            return False, 0.0
        
        # Simple handwriting detection based on stroke characteristics
        # In production, this would use ML models
        
        # Calculate stroke variation
        # Threshold image
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return False, 0.0
        
        # Analyze stroke characteristics
        irregularity_scores = []
        
        for contour in contours:
            if cv2.contourArea(contour) < 100:
                continue
            
            # Calculate contour perimeter to area ratio (irregularity)
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            if area > 0:
                irregularity = (perimeter * perimeter) / (4 * np.pi * area)
                irregularity_scores.append(irregularity)
        
        if not irregularity_scores:
            return False, 0.0
        
        avg_irregularity = np.mean(irregularity_scores)
        
        # Handwriting tends to be more irregular (higher score)
        handwriting_threshold = 2.0
        confidence = min((avg_irregularity - 1.0) / handwriting_threshold, 1.0)
        is_handwritten = avg_irregularity > handwriting_threshold
        
        return is_handwritten, max(confidence, 0.0)
    
    def _classify_region_type(self, width: int, height: int, aspect_ratio: float,
                             text_density: float, line_count: int, word_count: int,
                             has_structure: bool, is_handwritten: bool,
                             context: Optional[Dict[str, Any]]) -> RegionType:
        """Classify the type of region based on characteristics."""
        
        # Use context hints if available
        if context and 'region_hint' in context:
            hint = context['region_hint'].lower()
            if 'header' in hint:
                return RegionType.HEADER
            elif 'footer' in hint:
                return RegionType.FOOTER
            elif 'signature' in hint:
                return RegionType.SIGNATURE
            elif 'checkbox' in hint:
                return RegionType.CHECKBOX
        
        # Handwriting detection
        if is_handwritten:
            if word_count <= 2 and aspect_ratio > 3.0:
                return RegionType.SIGNATURE
            else:
                return RegionType.HANDWRITING
        
        # Very small regions
        if width < 50 or height < 20:
            return RegionType.CHECKBOX
        
        # Single line characteristics
        if line_count == 1 or (aspect_ratio > 8.0 and height < 50):
            if context and context.get('position') == 'top':
                return RegionType.HEADER
            elif context and context.get('position') == 'bottom':
                return RegionType.FOOTER
            elif word_count <= 3:
                return RegionType.FORM_FIELD
            else:
                return RegionType.TITLE
        
        # Table characteristics
        if has_structure and word_count <= 5:
            return RegionType.TABLE_CELL
        
        # Column characteristics
        if aspect_ratio < 0.5 and line_count > 5:
            return RegionType.COLUMN
        
        # List characteristics
        if line_count > 2 and word_count / line_count < 3:
            return RegionType.LIST_ITEM
        
        # Default to paragraph for multi-line text
        if line_count > 2:
            return RegionType.PARAGRAPH
        
        return RegionType.UNKNOWN
    
    def _calculate_region_confidence(self, region_type: RegionType, 
                                   text_density: float, line_count: int,
                                   word_count: int, handwriting_confidence: float) -> float:
        """Calculate confidence score for region classification."""
        base_confidence = 0.7
        
        # Adjust based on text density
        if text_density > 0.1:
            base_confidence += 0.1
        elif text_density < 0.05:
            base_confidence -= 0.2
        
        # Adjust based on content
        if region_type == RegionType.HANDWRITING:
            base_confidence = handwriting_confidence
        elif region_type in [RegionType.HEADER, RegionType.FOOTER, RegionType.TITLE]:
            if line_count <= 2:
                base_confidence += 0.1
        elif region_type == RegionType.TABLE_CELL:
            if word_count <= 5:
                base_confidence += 0.1
        
        return min(base_confidence, 1.0)
    
    def _calculate_rule_score(self, rule: PSMRoutingRule,
                             region_analysis: RegionAnalysis,
                             document_type: Optional[DocumentType],
                             field_type: Optional[FieldType]) -> float:
        """Calculate how well a rule matches the region."""
        score = 0.0
        
        # Region type match
        if rule.region_type == region_analysis.region_type:
            score += 0.4
        elif rule.region_type == RegionType.UNKNOWN:
            score += 0.1  # Fallback rule
        
        # Document type match
        if rule.document_type is None or rule.document_type == document_type:
            score += 0.3
        
        # Field type match
        if rule.field_type is None or rule.field_type == field_type:
            score += 0.2
        
        # Condition checks
        if rule.conditions:
            condition_score = self._check_rule_conditions(rule.conditions, region_analysis)
            score += condition_score * 0.1
        
        # Rule confidence
        score *= rule.confidence
        
        return score
    
    def _check_rule_conditions(self, conditions: Dict[str, Any],
                              region_analysis: RegionAnalysis) -> float:
        """Check if region meets rule conditions."""
        score = 1.0
        
        if 'max_lines' in conditions:
            if region_analysis.line_count > conditions['max_lines']:
                score *= 0.5
        
        if 'min_lines' in conditions:
            if region_analysis.line_count < conditions['min_lines']:
                score *= 0.5
        
        if 'max_words' in conditions:
            if region_analysis.word_count > conditions['max_words']:
                score *= 0.7
        
        if 'position' in conditions:
            # This would require position information in the analysis
            pass
        
        return score
    
    def _apply_field_specific_config(self, config: OCRConfig, 
                                   field_type: FieldType) -> OCRConfig:
        """Apply field-specific OCR configurations."""
        if field_type == FieldType.DATE:
            config.whitelist = '0123456789/-.'
        elif field_type == FieldType.MRN:
            config.whitelist = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
        elif field_type == FieldType.NUMERIC:
            config.whitelist = '0123456789.-'
        elif field_type == FieldType.PHONE:
            config.whitelist = '0123456789()- .'
        elif field_type == FieldType.PATIENT_NAME:
            config.whitelist = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz -\''
        
        return config
    
    def _apply_region_optimizations(self, config: OCRConfig,
                                  region_analysis: RegionAnalysis,
                                  rule: PSMRoutingRule) -> OCRConfig:
        """Apply region-specific optimizations."""
        
        # Handwriting optimizations
        if region_analysis.is_handwritten:
            config.oem = TesseractOEM.LEGACY_PLUS_LSTM
            config.custom_config['textord_really_old_xheight'] = '1'
        
        # Small text optimizations
        if region_analysis.height < 30:
            config.custom_config['textord_min_xheight'] = '10'
        
        # Sparse text optimizations
        if region_analysis.text_density < 0.05:
            config.psm = TesseractPSM.SPARSE_TEXT
        
        # Table cell optimizations
        if region_analysis.region_type == RegionType.TABLE_CELL:
            config.custom_config['preserve_interword_spaces'] = '1'
        
        return config

def test_psm_router():
    """Test function for PSM router."""
    router = PSMRouter()
    
    # Create test image
    test_image = np.zeros((200, 400, 3), dtype=np.uint8)
    test_image.fill(255)  # White background
    
    # Add different types of content
    cv2.putText(test_image, "MEDICAL REPORT", (50, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)  # Title
    
    cv2.putText(test_image, "Patient: John Doe", (50, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)  # Single line
    
    cv2.putText(test_image, "This is a paragraph of text that spans", (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)  # Paragraph
    cv2.putText(test_image, "multiple lines and contains detailed", (50, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(test_image, "information about the patient.", (50, 140),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    cv2.putText(test_image, "123", (350, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)  # Short field
    
    # Test different regions
    regions = [
        ((50, 10, 200, 50), "title"),      # Title
        ((50, 50, 200, 90), "single_line"), # Single line
        ((50, 90, 300, 160), "paragraph"),  # Paragraph
        ((350, 50, 380, 90), "short_field") # Short field
    ]
    
    print("Testing PSM Router:")
    print("-" * 50)
    
    for bbox, description in regions:
        # Analyze region
        analysis = router.analyze_region(test_image, bbox)
        
        # Route PSM
        config = router.route_psm(analysis)
        
        print(f"Region: {description}")
        print(f"  Type: {analysis.region_type.value}")
        print(f"  Dimensions: {analysis.width}x{analysis.height}")
        print(f"  Aspect ratio: {analysis.aspect_ratio:.2f}")
        print(f"  Lines: {analysis.line_count}, Words: {analysis.word_count}")
        print(f"  Text density: {analysis.text_density:.3f}")
        print(f"  Handwritten: {analysis.is_handwritten}")
        print(f"  PSM: {config.psm.value} ({config.psm.name})")
        print(f"  OEM: {config.oem.value} ({config.oem.name})")
        print(f"  Confidence: {analysis.confidence:.3f}")
        print()
    
    return router

if __name__ == "__main__":
    test_psm_router()