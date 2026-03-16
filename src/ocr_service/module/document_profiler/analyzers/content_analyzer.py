"""
Content Analysis Component
Analyzes document type, layout, text regions, and structural elements
"""

import cv2
import numpy as np
from typing import Optional, List, Tuple
from .base_analyzer import BaseAnalyzer
from ...profile_models import ContentAnalysis, DocumentType, LayoutType


class ContentAnalyzer(BaseAnalyzer):
    """Analyzes document content structure and layout"""
    
    def analyze(self, image_path: str, image: Optional[np.ndarray] = None) -> ContentAnalysis:
        """Analyze document content and structure"""
        self.start_timing()
        
        if image is None:
            image = self.load_image(image_path)
            
        gray = self.convert_to_grayscale(image)
        
        # Analyze document structure
        document_type = self._detect_document_type(gray)
        layout_type = self._analyze_layout_type(gray)
        
        # Analyze text characteristics
        handwritten_ratio, printed_ratio = self._analyze_text_characteristics(gray)
        text_density = self._calculate_text_density(gray)
        text_regions_count = self._count_text_regions(gray)
        
        # Detect structural elements
        has_tables = self._detect_tables(gray)
        has_forms = self._detect_forms(gray)
        has_checkboxes = self._detect_checkboxes(gray)
        
        return ContentAnalysis(
            document_type=document_type,
            layout_type=layout_type,
            handwritten_ratio=handwritten_ratio,
            printed_ratio=printed_ratio,
            text_density=text_density,
            has_tables=has_tables,
            has_forms=has_forms,
            has_checkboxes=has_checkboxes,
            text_regions_count=text_regions_count,
            analysis_time=self.get_analysis_time()
        )
    
    def _detect_document_type(self, gray: np.ndarray) -> DocumentType:
        """Detect medical document type based on layout patterns"""
        # This is a simplified heuristic approach
        # In production, this would use trained ML models
        
        height, width = gray.shape
        
        # Look for prescription-like patterns
        if self._has_prescription_patterns(gray):
            return DocumentType.PRESCRIPTION
            
        # Look for lab report patterns
        if self._has_lab_report_patterns(gray):
            return DocumentType.LAB_REPORT
            
        # Look for discharge summary patterns
        if self._has_discharge_summary_patterns(gray):
            return DocumentType.DISCHARGE_SUMMARY
            
        # Look for form patterns
        if self._has_form_patterns(gray):
            return DocumentType.FORM
            
        return DocumentType.UNKNOWN
    
    def _has_prescription_patterns(self, gray: np.ndarray) -> bool:
        """Check for prescription-specific patterns"""
        # Look for Rx symbol, medication names, dosage patterns
        # Simplified implementation
        text_regions = self._get_text_regions(gray)
        
        # Check aspect ratio (prescriptions are often tall and narrow)
        height, width = gray.shape
        aspect_ratio = height / width
        
        # Prescriptions typically have specific layout characteristics
        return aspect_ratio > 1.2 and len(text_regions) > 5
    
    def _has_lab_report_patterns(self, gray: np.ndarray) -> bool:
        """Check for lab report patterns"""
        # Look for tabular data, test names, reference ranges
        has_tables = self._detect_tables(gray)
        text_regions = self._get_text_regions(gray)
        
        # Lab reports typically have tabular structure
        return has_tables and len(text_regions) > 10
    
    def _has_discharge_summary_patterns(self, gray: np.ndarray) -> bool:
        """Check for discharge summary patterns"""
        # Look for structured sections, longer text blocks
        text_regions = self._get_text_regions(gray)
        
        # Calculate average text block size
        if not text_regions:
            return False
            
        avg_area = np.mean([w * h for _, _, w, h in text_regions])
        
        # Discharge summaries have longer text blocks
        return avg_area > 1000 and len(text_regions) > 8
    
    def _has_form_patterns(self, gray: np.ndarray) -> bool:
        """Check for medical form patterns"""
        has_checkboxes = self._detect_checkboxes(gray)
        has_forms = self._detect_forms(gray)
        
        return has_checkboxes or has_forms
    
    def _analyze_layout_type(self, gray: np.ndarray) -> LayoutType:
        """Analyze document layout structure"""
        has_tables = self._detect_tables(gray)
        has_forms = self._detect_forms(gray)
        text_regions = self._get_text_regions(gray)
        
        if has_forms:
            return LayoutType.STRUCTURED_FORM
            
        if has_tables:
            return LayoutType.TABLE_DOMINANT
            
        if len(text_regions) < 3:
            return LayoutType.FREE_TEXT
            
        # Check for handwritten content
        handwritten_ratio, _ = self._analyze_text_characteristics(gray)
        if handwritten_ratio > 0.3:
            return LayoutType.HANDWRITTEN_NOTES
            
        return LayoutType.MIXED_LAYOUT
    
    def _analyze_text_characteristics(self, gray: np.ndarray) -> Tuple[float, float]:
        """Analyze handwritten vs printed text ratio"""
        # Simplified heuristic approach
        # In production, this would use trained classifiers
        
        text_regions = self._get_text_regions(gray)
        if not text_regions:
            return 0.0, 1.0
        
        handwritten_count = 0
        printed_count = 0
        
        for x, y, w, h in text_regions:
            text_roi = gray[y:y+h, x:x+w]
            
            # Analyze text characteristics
            if self._is_likely_handwritten(text_roi):
                handwritten_count += 1
            else:
                printed_count += 1
        
        total = handwritten_count + printed_count
        if total == 0:
            return 0.0, 1.0
            
        handwritten_ratio = handwritten_count / total
        printed_ratio = printed_count / total
        
        return handwritten_ratio, printed_ratio
    
    def _is_likely_handwritten(self, text_roi: np.ndarray) -> bool:
        """Determine if text region is likely handwritten"""
        # Handwritten text typically has:
        # - More irregular edges
        # - Variable stroke width
        # - Less uniform spacing
        
        # Calculate edge irregularity
        edges = cv2.Canny(text_roi, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return False
            
        # Measure contour complexity (approximation ratio)
        complexity_scores = []
        for contour in contours:
            if len(contour) > 10:
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)
                complexity = len(contour) / max(len(approx), 1)
                complexity_scores.append(complexity)
        
        if not complexity_scores:
            return False
            
        avg_complexity = np.mean(complexity_scores)
        
        # Handwritten text typically has higher complexity
        return avg_complexity > 3.0
    
    def _calculate_text_density(self, gray: np.ndarray) -> float:
        """Calculate text density in the document"""
        # Binarize image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Calculate text pixel ratio
        text_pixels = np.sum(binary == 255)
        total_pixels = binary.size
        
        density = text_pixels / total_pixels
        return density
    
    def _count_text_regions(self, gray: np.ndarray) -> int:
        """Count distinct text regions"""
        text_regions = self._get_text_regions(gray)
        return len(text_regions)
    
    def _get_text_regions(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Get bounding boxes of text regions"""
        # Binarize image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find connected components
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        text_regions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter by size to get reasonable text regions
            if w > 10 and h > 10 and w < gray.shape[1] * 0.8:
                text_regions.append((x, y, w, h))
        
        return text_regions
    
    def _detect_tables(self, gray: np.ndarray) -> bool:
        """Detect presence of tables using line detection"""
        # Detect horizontal and vertical lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        
        # Binarize
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Detect horizontal lines
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Detect vertical lines
        vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
        
        # Check if we have significant line structure
        h_line_pixels = np.sum(horizontal_lines == 255)
        v_line_pixels = np.sum(vertical_lines == 255)
        
        total_pixels = binary.size
        line_ratio = (h_line_pixels + v_line_pixels) / total_pixels
        
        # Tables typically have > 1% line pixels
        return line_ratio > 0.01
    
    def _detect_forms(self, gray: np.ndarray) -> bool:
        """Detect form-like structures"""
        # Look for regular spacing and alignment patterns
        text_regions = self._get_text_regions(gray)
        
        if len(text_regions) < 4:
            return False
            
        # Analyze vertical alignment
        x_positions = [x for x, y, w, h in text_regions]
        y_positions = [y for x, y, w, h in text_regions]
        
        # Check for multiple columns (forms often have label-value pairs)
        unique_x = len(set([x // 20 for x in x_positions]))  # Group nearby x positions
        
        # Forms typically have 2-4 distinct column positions
        return 2 <= unique_x <= 4
    
    def _detect_checkboxes(self, gray: np.ndarray) -> bool:
        """Detect checkboxes or checkbox-like elements"""
        # Look for small square elements
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        checkbox_count = 0
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Check for square-like shapes of reasonable size
            aspect_ratio = w / h if h > 0 else 0
            area = w * h
            
            # Checkboxes are roughly square and small
            if (0.7 <= aspect_ratio <= 1.3 and 
                100 <= area <= 1000):
                checkbox_count += 1
        
        # Consider it has checkboxes if we find multiple square elements
        return checkbox_count >= 3