"""
Medical Features Analysis Component
Detects medical document specific features and elements
"""

import cv2
import numpy as np
from typing import Optional, List
from .base_analyzer import BaseAnalyzer
from ...profile_models import MedicalFeatures


class MedicalAnalyzer(BaseAnalyzer):
    """Analyzes medical document specific features"""
    
    def __init__(self, config: Optional[dict] = None):
        super().__init__(config)
        self.medical_keywords = self._initialize_medical_keywords()
        self.hospital_templates = self._initialize_hospital_templates()
    
    def analyze(self, image_path: str, image: Optional[np.ndarray] = None) -> MedicalFeatures:
        """Analyze medical-specific document features"""
        self.start_timing()
        
        if image is None:
            image = self.load_image(image_path)
            
        gray = self.convert_to_grayscale(image)
        
        # Detect medical document features
        has_letterhead = self._detect_letterhead(gray)
        has_stamps_watermarks = self._detect_stamps_watermarks(image)
        has_signatures = self._detect_signatures(gray)
        has_medical_forms = self._detect_medical_forms(gray)
        has_prescription_format = self._detect_prescription_format(gray)
        
        # Template matching
        hospital_template_match = self._match_hospital_template(gray)
        
        # Analyze medical complexity
        medical_complexity = self._analyze_medical_complexity(gray)
        
        # Detect medical entities (simplified)
        detected_medical_entities = self._detect_medical_entities(gray)
        
        return MedicalFeatures(
            has_letterhead=has_letterhead,
            has_stamps_watermarks=has_stamps_watermarks,
            has_signatures=has_signatures,
            has_medical_forms=has_medical_forms,
            has_prescription_format=has_prescription_format,
            hospital_template_match=hospital_template_match,
            medical_complexity=medical_complexity,
            detected_medical_entities=detected_medical_entities,
            analysis_time=self.get_analysis_time()
        )
    
    def _initialize_medical_keywords(self) -> List[str]:
        """Initialize medical keywords for detection"""
        return [
            "prescription", "rx", "medication", "dosage", "mg", "ml", "tablet",
            "capsule", "syrup", "injection", "patient", "doctor", "hospital",
            "clinic", "diagnosis", "treatment", "lab", "test", "report",
            "blood", "urine", "x-ray", "mri", "ct", "scan", "allergy",
            "medical", "health", "pharmacy", "medicine", "drug", "dose"
        ]
    
    def _initialize_hospital_templates(self) -> dict:
        """Initialize hospital template patterns"""
        return {
            "generic_hospital": {
                "header_ratio": (0.1, 0.3),  # Header takes 10-30% of page
                "has_logo_area": True,
                "has_contact_info": True
            },
            "prescription_pad": {
                "aspect_ratio": (0.6, 0.8),  # Typical prescription pad ratio
                "has_rx_symbol": True,
                "has_doctor_info": True
            },
            "lab_report": {
                "has_table_structure": True,
                "has_reference_ranges": True,
                "has_test_names": True
            }
        }
    
    def _detect_letterhead(self, gray: np.ndarray) -> bool:
        """Detect presence of letterhead in document"""
        height, width = gray.shape
        
        # Analyze top 30% of document for letterhead characteristics
        header_region = gray[:int(height * 0.3), :]
        
        # Look for logo-like elements (complex shapes in header)
        logo_detected = self._detect_logo_elements(header_region)
        
        # Look for institutional text patterns
        institutional_text = self._has_institutional_text_pattern(header_region)
        
        # Check for header formatting (centered text, different sizes)
        header_formatting = self._has_header_formatting(header_region)
        
        return logo_detected or (institutional_text and header_formatting)
    
    def _detect_logo_elements(self, header_region: np.ndarray) -> bool:
        """Detect logo-like graphical elements in header"""
        # Detect complex shapes that might be logos
        _, binary = cv2.threshold(header_region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            if area > 500 and perimeter > 100:  # Significant size
                # Check shape complexity
                epsilon = 0.02 * perimeter
                approx = cv2.approxPolyDP(contour, epsilon, True)
                
                # Complex shapes (many vertices) might be logos
                if len(approx) > 8:
                    return True
        
        return False
    
    def _has_institutional_text_pattern(self, header_region: np.ndarray) -> bool:
        """Check for institutional text patterns"""
        # This would ideally use OCR to detect words like "Hospital", "Clinic", etc.
        # For now, we'll use a simplified approach based on text distribution
        
        # Look for centered text patterns typical in letterheads
        _, binary = cv2.threshold(header_region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Analyze horizontal distribution of text
        horizontal_projection = np.sum(binary, axis=0)
        
        # Find text center of mass
        if np.sum(horizontal_projection) == 0:
            return False
        
        center_of_mass = np.average(np.arange(len(horizontal_projection)), weights=horizontal_projection)
        image_center = len(horizontal_projection) / 2
        
        # Check if text is roughly centered
        centering_ratio = 1 - abs(center_of_mass - image_center) / image_center
        
        return centering_ratio > 0.7  # Text is reasonably centered
    
    def _has_header_formatting(self, header_region: np.ndarray) -> bool:
        """Check for header-style formatting"""
        # Look for multiple text sizes (typical in letterheads)
        _, binary = cv2.threshold(header_region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        text_heights = []
        for contour in contours:
            _, _, _, h = cv2.boundingRect(contour)
            if h > 5:  # Filter noise
                text_heights.append(h)
        
        if len(text_heights) < 3:
            return False
        
        # Check for variation in text sizes
        height_std = np.std(text_heights)
        height_mean = np.mean(text_heights)
        
        # Significant variation suggests header formatting
        return height_std / height_mean > 0.3
    
    def _detect_stamps_watermarks(self, image: np.ndarray) -> bool:
        """Detect stamps and watermarks"""
        # Convert to HSV for color analysis
        if len(image.shape) == 3:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # Look for colored elements (stamps are often colored)
            # Define color ranges for typical stamp colors (red, blue, green)
            stamp_colors = [
                (np.array([0, 50, 50]), np.array([10, 255, 255])),    # Red
                (np.array([170, 50, 50]), np.array([180, 255, 255])), # Red (wrap around)
                (np.array([100, 50, 50]), np.array([130, 255, 255])), # Blue
                (np.array([40, 50, 50]), np.array([70, 255, 255]))     # Green
            ]
            
            for lower, upper in stamp_colors:
                mask = cv2.inRange(hsv, lower, upper)
                colored_pixels = np.sum(mask > 0)
                
                # If significant colored area found
                if colored_pixels > image.size * 0.01:  # More than 1% colored
                    return True
        
        # Also check for circular/oval stamp-like shapes in grayscale
        gray = self.convert_to_grayscale(image)
        return self._detect_circular_stamps(gray)
    
    def _detect_circular_stamps(self, gray: np.ndarray) -> bool:
        """Detect circular stamp patterns"""
        # Use HoughCircles to detect circular patterns
        circles = cv2.HoughCircles(
            gray, cv2.HOUGH_GRADIENT, 1, 50,
            param1=50, param2=30, minRadius=20, maxRadius=100
        )
        
        return circles is not None and len(circles[0]) > 0
    
    def _detect_signatures(self, gray: np.ndarray) -> bool:
        """Detect handwritten signatures"""
        # Signatures typically have:
        # 1. Cursive/flowing patterns
        # 2. Variable stroke width
        # 3. Located at bottom of document
        
        height, width = gray.shape
        
        # Focus on bottom 30% of document where signatures usually appear
        signature_region = gray[int(height * 0.7):, :]
        
        # Binarize
        _, binary = cv2.threshold(signature_region, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            # Analyze contour characteristics
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            if area > 200 and perimeter > 100:  # Reasonable size
                # Check for signature-like characteristics
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                
                # Signatures are often wider than tall
                if aspect_ratio > 2.0:
                    # Check contour complexity (signatures are complex)
                    epsilon = 0.01 * perimeter
                    approx = cv2.approxPolyDP(contour, epsilon, True)
                    complexity = perimeter / len(approx) if len(approx) > 0 else 0
                    
                    if complexity > 5:  # Complex enough to be a signature
                        return True
        
        return False
    
    def _detect_medical_forms(self, gray: np.ndarray) -> bool:
        """Detect medical form structures"""
        # Look for form-like elements: checkboxes, lines, structured layout
        has_checkboxes = self._detect_checkboxes(gray)
        has_fill_lines = self._detect_fill_lines(gray)
        has_structured_layout = self._has_structured_layout(gray)
        
        return has_checkboxes or (has_fill_lines and has_structured_layout)
    
    def _detect_checkboxes(self, gray: np.ndarray) -> bool:
        """Detect checkbox elements"""
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        checkbox_count = 0
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Check for square-like shapes
            aspect_ratio = w / h if h > 0 else 0
            area = w * h
            
            if (0.7 <= aspect_ratio <= 1.3 and 
                50 <= area <= 500):  # Square-ish and reasonable size
                checkbox_count += 1
        
        return checkbox_count >= 3
    
    def _detect_fill_lines(self, gray: np.ndarray) -> bool:
        """Detect fill-in lines in forms"""
        # Detect horizontal lines that might be fill-in lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        
        line_pixels = np.sum(horizontal_lines == 255)
        total_pixels = binary.size
        
        line_ratio = line_pixels / total_pixels
        
        return line_ratio > 0.005  # Significant line presence
    
    def _has_structured_layout(self, gray: np.ndarray) -> bool:
        """Check for structured form layout"""
        # Analyze text alignment and distribution
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Get text regions
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        x_positions = []
        y_positions = []
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 10 and h > 5:  # Reasonable text size
                x_positions.append(x)
                y_positions.append(y)
        
        if len(x_positions) < 4:
            return False
        
        # Check for column alignment (forms often have aligned columns)
        x_positions.sort()
        alignment_groups = 0
        threshold = 20  # Pixels
        
        i = 0
        while i < len(x_positions):
            group_start = i
            while i < len(x_positions) - 1 and x_positions[i + 1] - x_positions[i] < threshold:
                i += 1
            if i - group_start >= 2:  # At least 3 aligned elements
                alignment_groups += 1
            i += 1
        
        return alignment_groups >= 2  # At least 2 alignment groups
    
    def _detect_prescription_format(self, gray: np.ndarray) -> bool:
        """Detect prescription-specific format elements"""
        # Look for Rx symbol, medication patterns, dosage indicators
        # This is a simplified implementation
        
        height, width = gray.shape
        
        # Check aspect ratio (prescriptions are often portrait)
        aspect_ratio = height / width
        if aspect_ratio < 1.1:  # Not tall enough for typical prescription
            return False
        
        # Look for structured sections typical in prescriptions
        # Patient info (top), medications (middle), doctor info (bottom)
        top_section = gray[:int(height * 0.3), :]
        middle_section = gray[int(height * 0.3):int(height * 0.7), :]
        bottom_section = gray[int(height * 0.7):, :]
        
        # Simple heuristic: check text distribution
        top_text = self._calculate_text_density_section(top_section)
        middle_text = self._calculate_text_density_section(middle_section)
        bottom_text = self._calculate_text_density_section(bottom_section)
        
        # Prescription pattern: moderate text in all sections
        return (top_text > 0.05 and middle_text > 0.1 and bottom_text > 0.03)
    
    def _calculate_text_density_section(self, section: np.ndarray) -> float:
        """Calculate text density in a section"""
        _, binary = cv2.threshold(section, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        text_pixels = np.sum(binary == 255)
        return text_pixels / binary.size
    
    def _match_hospital_template(self, gray: np.ndarray) -> Optional[str]:
        """Match against known hospital templates"""
        # This is a simplified implementation
        # In production, you'd have actual template matching
        
        if self._detect_letterhead(gray):
            if self._detect_prescription_format(gray):
                return "prescription_pad"
            elif self._detect_medical_forms(gray):
                return "medical_form"
            else:
                return "generic_hospital"
        
        return None
    
    def _analyze_medical_complexity(self, gray: np.ndarray) -> str:
        """Analyze medical document complexity"""
        # Count different types of medical elements
        complexity_score = 0
        
        if self._detect_letterhead(gray):
            complexity_score += 1
        
        if self._detect_stamps_watermarks(gray):
            complexity_score += 1
        
        if self._detect_signatures(gray):
            complexity_score += 1
        
        if self._detect_medical_forms(gray):
            complexity_score += 2  # Forms add more complexity
        
        # Additional complexity factors
        text_regions = self._count_text_regions(gray)
        if text_regions > 10:
            complexity_score += 1
        
        if complexity_score <= 2:
            return "basic"
        elif complexity_score <= 4:
            return "intermediate"
        else:
            return "complex"
    
    def _detect_medical_entities(self, gray: np.ndarray) -> List[str]:
        """Detect medical entities in the document"""
        # This is a placeholder implementation
        # In production, this would use OCR + NLP to detect actual entities
        
        entities = []
        
        if self._detect_prescription_format(gray):
            entities.extend(["medication", "dosage", "patient_info"])
        
        if self._detect_signatures(gray):
            entities.append("doctor_signature")
        
        if self._detect_stamps_watermarks(gray):
            entities.append("official_seal")
        
        if self._detect_letterhead(gray):
            entities.append("hospital_letterhead")
        
        return entities
    
    def _count_text_regions(self, gray: np.ndarray) -> int:
        """Count text regions in document"""
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        text_regions = 0
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 10 and h > 5:  # Reasonable text size
                text_regions += 1
        
        return text_regions