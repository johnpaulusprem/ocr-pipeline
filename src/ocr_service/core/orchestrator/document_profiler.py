"""
Document Profiler - Fast analysis and profiling of prescription documents.
Analyzes document characteristics to optimize OCR engine selection.
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Any, Optional, Tuple
import math
from pathlib import Path

# Import medical classification systems
from ...module.medical.entity_extractor import SectionType, SemanticType


class DocumentType(Enum):
    """Types of medical documents."""
    PRESCRIPTION = "prescription"
    LAB_REPORT = "lab_report"
    DISCHARGE_SUMMARY = "discharge_summary"
    FORM = "medical_form"
    UNKNOWN = "unknown"


class LayoutType(Enum):
    """Document layout classifications."""
    STRUCTURED_FORM = "structured_form"
    TABLE_DOMINANT = "table_dominant"
    FREE_TEXT = "free_text"
    MIXED_LAYOUT = "mixed_layout"
    HANDWRITTEN_NOTES = "handwritten_notes"


class QualityLevel(Enum):
    """Image quality levels."""
    EXCELLENT = "excellent"  # >90%
    GOOD = "good"           # 70-90%
    FAIR = "fair"           # 50-70%
    POOR = "poor"           # <50%


@dataclass
class DocumentProfile:
    """Complete document analysis profile."""
    
    # Basic characteristics
    file_path: str
    image_dimensions: Tuple[int, int]
    file_size: int
    
    # Quality metrics
    quality_score: float  # 0-100
    quality_level: QualityLevel
    dpi_estimate: int
    noise_level: float
    contrast_ratio: float
    sharpness_score: float
    
    # Content analysis
    document_type: DocumentType
    layout_type: LayoutType
    handwritten_ratio: float  # 0-1
    printed_ratio: float      # 0-1
    text_density: float       # 0-1
    
    # Language and script detection
    detected_scripts: List[str]
    language_complexity: str  # 'single', 'multi'
    script_confidence: Dict[str, float]
    
    # Orientation and geometry
    orientation_angle: float  # degrees
    is_rotated: bool
    needs_deskewing: bool
    perspective_correction_needed: bool
    
    # Medical document specific
    has_letterhead: bool
    has_stamps_watermarks: bool
    has_signatures: bool
    has_medical_forms: bool
    hospital_template_match: Optional[str]

    # Advanced medical section analysis using UMLS standards
    detected_sections: List[str]  # SectionType classifications
    primary_section: Optional[str]  # Main document section
    semantic_types: List[str]  # SemanticType classifications found
    medical_content_confidence: float  # 0-1 confidence it's medical content
    
    # Processing recommendations
    recommended_primary_engine: str
    recommended_secondary_engine: str
    preprocessing_requirements: List[str]
    estimated_processing_time: float
    
    # Metadata
    analysis_time: float
    profiler_version: str


class DocumentProfiler:
    """
    Fast document analysis and profiling system.
    Analyzes prescription documents to determine optimal OCR processing strategy.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.version = "1.0.0"
        
        # Analysis parameters
        self.min_text_area = 50
        self.handwriting_threshold = 0.6
        self.rotation_threshold = 5.0  # degrees
        
        # Script detection patterns
        self.script_patterns = self._initialize_script_patterns()
        
        # Hospital template signatures
        self.template_signatures = self._initialize_template_signatures()
        
        # Medical form indicators
        self.form_indicators = self._initialize_form_indicators()
    
    def analyze_document(self, image_path: str) -> DocumentProfile:
        """
        Perform comprehensive document analysis.
        
        Args:
            image_path: Path to the document image
            
        Returns:
            DocumentProfile with complete analysis
        """
        import time
        start_time = time.time()
        
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            
            file_path = Path(image_path)
            
            # Basic file information
            file_size = file_path.stat().st_size
            height, width = image.shape[:2]
            
            # Perform analysis
            quality_metrics = self._analyze_image_quality(image)
            content_analysis = self._analyze_content_type(image)
            layout_analysis = self._analyze_layout_structure(image)
            script_analysis = self._detect_scripts_and_languages(image)
            geometry_analysis = self._analyze_geometry_and_orientation(image)
            medical_analysis = self._analyze_medical_characteristics(image)
            
            # Determine processing recommendations
            recommendations = self._generate_processing_recommendations(
                quality_metrics, content_analysis, layout_analysis, 
                script_analysis, geometry_analysis, medical_analysis
            )
            
            analysis_time = time.time() - start_time
            
            # Build complete profile
            profile = DocumentProfile(
                # Basic info
                file_path=str(file_path),
                image_dimensions=(width, height),
                file_size=file_size,
                
                # Quality metrics
                quality_score=quality_metrics['quality_score'],
                quality_level=quality_metrics['quality_level'],
                dpi_estimate=quality_metrics['dpi_estimate'],
                noise_level=quality_metrics['noise_level'],
                contrast_ratio=quality_metrics['contrast_ratio'],
                sharpness_score=quality_metrics['sharpness_score'],
                
                # Content analysis
                document_type=content_analysis['document_type'],
                layout_type=layout_analysis['layout_type'],
                handwritten_ratio=content_analysis['handwritten_ratio'],
                printed_ratio=content_analysis['printed_ratio'],
                text_density=content_analysis['text_density'],
                
                # Language analysis
                detected_scripts=script_analysis['detected_scripts'],
                language_complexity=script_analysis['language_complexity'],
                script_confidence=script_analysis['script_confidence'],
                
                # Geometry
                orientation_angle=geometry_analysis['orientation_angle'],
                is_rotated=geometry_analysis['is_rotated'],
                needs_deskewing=geometry_analysis['needs_deskewing'],
                perspective_correction_needed=geometry_analysis['perspective_correction_needed'],
                
                # Medical characteristics
                has_letterhead=medical_analysis['has_letterhead'],
                has_stamps_watermarks=medical_analysis['has_stamps_watermarks'],
                has_signatures=medical_analysis['has_signatures'],
                has_medical_forms=medical_analysis['has_medical_forms'],
                hospital_template_match=medical_analysis['hospital_template_match'],

                # Advanced medical section analysis
                detected_sections=medical_analysis['detected_sections'],
                primary_section=medical_analysis['primary_section'],
                semantic_types=medical_analysis['semantic_types'],
                medical_content_confidence=medical_analysis['medical_content_confidence'],
                
                # Recommendations
                recommended_primary_engine=recommendations['primary_engine'],
                recommended_secondary_engine=recommendations['secondary_engine'],
                preprocessing_requirements=recommendations['preprocessing_requirements'],
                estimated_processing_time=recommendations['estimated_time'],
                
                # Metadata
                analysis_time=analysis_time,
                profiler_version=self.version
            )
            
            return profile
            
        except Exception as e:
            self.logger.error(f"Document profiling failed for {image_path}: {e}")
            raise
    
    def _analyze_image_quality(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze image quality metrics."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Sharpness (Laplacian variance)
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        sharpness_score = min(100, laplacian_var / 100)
        
        # Contrast (standard deviation)
        contrast_ratio = gray.std() / 128.0 * 100
        
        # Noise estimation
        noise_level = self._estimate_noise_level(gray)
        
        # DPI estimation
        dpi_estimate = self._estimate_dpi(gray)
        
        # Overall quality score
        quality_score = (
            (sharpness_score * 0.4) +
            (min(100, contrast_ratio) * 0.3) +
            (max(0, 100 - noise_level) * 0.2) +
            (min(100, dpi_estimate / 3) * 0.1)
        )
        
        # Quality level
        if quality_score >= 90:
            quality_level = QualityLevel.EXCELLENT
        elif quality_score >= 70:
            quality_level = QualityLevel.GOOD
        elif quality_score >= 50:
            quality_level = QualityLevel.FAIR
        else:
            quality_level = QualityLevel.POOR
        
        return {
            'quality_score': quality_score,
            'quality_level': quality_level,
            'dpi_estimate': dpi_estimate,
            'noise_level': noise_level,
            'contrast_ratio': contrast_ratio,
            'sharpness_score': sharpness_score
        }
    
    def _analyze_content_type(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze content type (printed vs handwritten)."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Text detection and analysis
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours (text regions)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {
                'handwritten_ratio': 0.0,
                'printed_ratio': 1.0,
                'text_density': 0.0,
                'document_type': DocumentType.UNKNOWN
            }
        
        # Analyze contour characteristics
        handwritten_score = 0
        printed_score = 0
        total_text_area = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_text_area:
                continue
            
            # Handwriting characteristics
            perimeter = cv2.arcLength(contour, True)
            if area > 0:
                complexity = (perimeter * perimeter) / (4 * np.pi * area)
                
                # High complexity suggests handwriting
                if complexity > 3.0:
                    handwritten_score += area
                else:
                    printed_score += area
                
                total_text_area += area
        
        # Calculate ratios
        if total_text_area > 0:
            handwritten_ratio = handwritten_score / total_text_area
            printed_ratio = printed_score / total_text_area
        else:
            handwritten_ratio = 0.0
            printed_ratio = 1.0
        
        # Text density
        image_area = gray.shape[0] * gray.shape[1]
        text_density = min(1.0, total_text_area / image_area * 10)
        
        # Document type inference
        document_type = self._infer_document_type(image, handwritten_ratio, text_density)
        
        return {
            'handwritten_ratio': handwritten_ratio,
            'printed_ratio': printed_ratio,
            'text_density': text_density,
            'document_type': document_type
        }
    
    def _analyze_layout_structure(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze document layout structure."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Detect horizontal and vertical lines (tables/forms)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        
        horizontal_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(gray, cv2.MORPH_OPEN, vertical_kernel)
        
        # Count significant lines
        h_line_count = len(cv2.findContours(horizontal_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
        v_line_count = len(cv2.findContours(vertical_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0])
        
        # Determine layout type
        if h_line_count > 10 or v_line_count > 5:
            if h_line_count > 15 and v_line_count > 8:
                layout_type = LayoutType.TABLE_DOMINANT
            else:
                layout_type = LayoutType.STRUCTURED_FORM
        elif h_line_count < 3 and v_line_count < 2:
            layout_type = LayoutType.FREE_TEXT
        else:
            layout_type = LayoutType.MIXED_LAYOUT
        
        return {
            'layout_type': layout_type,
            'horizontal_lines': h_line_count,
            'vertical_lines': v_line_count
        }
    
    def _detect_scripts_and_languages(self, image: np.ndarray) -> Dict[str, Any]:
        """Detect scripts and estimate language complexity."""
        # This is a simplified version - in practice, you might use more sophisticated methods
        
        detected_scripts = ['latin']  # Default assumption
        script_confidence = {'latin': 0.8}
        language_complexity = 'single'
        
        # Basic script detection based on character patterns
        # This would be enhanced with actual script detection algorithms
        
        return {
            'detected_scripts': detected_scripts,
            'script_confidence': script_confidence,
            'language_complexity': language_complexity
        }
    
    def _analyze_geometry_and_orientation(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze document geometry and orientation."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Detect text orientation using projection profile
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
        
        angle = 0.0
        if lines is not None:
            angles = []
            for line in lines:
                rho, theta = line[0]
                angle_deg = math.degrees(theta) - 90
                if abs(angle_deg) < 45:  # Focus on near-horizontal lines
                    angles.append(angle_deg)
            
            if angles:
                angle = np.median(angles)
        
        is_rotated = abs(angle) > self.rotation_threshold
        needs_deskewing = abs(angle) > 1.0
        perspective_correction_needed = False  # Would require more complex analysis
        
        return {
            'orientation_angle': float(angle),
            'is_rotated': is_rotated,
            'needs_deskewing': needs_deskewing,
            'perspective_correction_needed': perspective_correction_needed
        }
    
    def _analyze_medical_characteristics(self, image: np.ndarray) -> Dict[str, Any]:
        """Analyze medical document specific characteristics with section detection."""
        import re
        import pytesseract

        # Get basic OCR text for section analysis
        try:
            # Quick OCR for section detection (low quality is fine for keywords)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
            resized = cv2.resize(gray, None, fx=0.5, fy=0.5)  # Faster processing
            text = pytesseract.image_to_string(resized, config='--psm 6 -l eng').lower()

            # Detect medical sections using UMLS-based patterns
            detected_sections = []
            semantic_types = []
            medical_confidence = 0.0

            # Section detection patterns based on SectionType
            section_patterns = {
                SectionType.CHIEF_COMPLAINT: [r'chief complaint', r'cc:', r'presenting complaint'],
                SectionType.MEDICATIONS: [r'medications?', r'medicine', r'drugs?', r'prescription', r'rx:', r'treatment'],
                SectionType.ALLERGIES: [r'allergies', r'adverse reactions', r'drug allergies'],
                SectionType.LAB_RESULTS: [r'lab results?', r'laboratory', r'blood work', r'test results?'],
                SectionType.PHYSICAL_EXAM: [r'physical exam', r'examination', r'pe:', r'vitals'],
                SectionType.ASSESSMENT_PLAN: [r'assessment', r'plan', r'impression', r'diagnosis'],
                SectionType.PAST_MEDICAL_HISTORY: [r'past medical history', r'pmh:', r'medical history'],
                SectionType.DISCHARGE_INSTRUCTIONS: [r'discharge', r'instructions', r'follow.?up'],
                SectionType.IMAGING: [r'x.?ray', r'ct scan', r'mri', r'ultrasound', r'imaging'],
            }

            # Check for section patterns
            for section_type, patterns in section_patterns.items():
                for pattern in patterns:
                    if re.search(pattern, text):
                        detected_sections.append(section_type)
                        medical_confidence += 0.1
                        break

            # Detect semantic types using UMLS patterns
            semantic_patterns = {
                SemanticType.CLINICAL_DRUG: [r'tablet', r'capsule', r'injection', r'syrup', r'mg', r'ml'],
                SemanticType.DISEASE_SYNDROME: [r'hypertension', r'diabetes', r'asthma', r'pneumonia'],
                SemanticType.LABORATORY_PROCEDURE: [r'blood test', r'urine test', r'biopsy', r'culture'],
                SemanticType.SIGN_SYMPTOM: [r'pain', r'fever', r'cough', r'fatigue', r'nausea'],
                SemanticType.ANATOMICAL_STRUCTURE: [r'heart', r'lung', r'liver', r'kidney', r'brain'],
            }

            for semantic_type, patterns in semantic_patterns.items():
                for pattern in patterns:
                    if re.search(pattern, text):
                        semantic_types.append(semantic_type)
                        medical_confidence += 0.05
                        break

            # Determine primary section (most likely document type)
            primary_section = None
            if detected_sections:
                # Priority order for primary section detection
                priority_sections = [
                    SectionType.MEDICATIONS,
                    SectionType.LAB_RESULTS,
                    SectionType.DISCHARGE_INSTRUCTIONS,
                    SectionType.ASSESSMENT_PLAN,
                    SectionType.PHYSICAL_EXAM
                ]

                for priority_section in priority_sections:
                    if priority_section in detected_sections:
                        primary_section = priority_section
                        break

                if not primary_section:
                    primary_section = detected_sections[0]

            # Basic medical document features (simplified detection)
            has_letterhead = bool(re.search(r'hospital|clinic|medical center|healthcare', text))
            has_medical_forms = bool(re.search(r'patient name|date of birth|mrn|medical record', text))
            has_signatures = bool(re.search(r'signature|doctor|physician|dr\.', text))

            # Enhance medical confidence based on detected features
            if has_letterhead:
                medical_confidence += 0.2
            if has_medical_forms:
                medical_confidence += 0.15
            if has_signatures:
                medical_confidence += 0.1

            # Normalize confidence
            medical_confidence = min(medical_confidence, 1.0)

        except Exception as e:
            # Fallback values if OCR fails
            self.logger.warning(f"OCR failed during medical analysis: {e}")
            detected_sections = []
            semantic_types = []
            primary_section = None
            medical_confidence = 0.0
            has_letterhead = False
            has_medical_forms = False
            has_signatures = False

        return {
            'has_letterhead': has_letterhead,
            'has_stamps_watermarks': False,  # Would need specialized detection
            'has_signatures': has_signatures,
            'has_medical_forms': has_medical_forms,
            'hospital_template_match': None,  # Would match known templates

            # Advanced UMLS-based section analysis
            'detected_sections': detected_sections,
            'primary_section': primary_section,
            'semantic_types': semantic_types,
            'medical_content_confidence': medical_confidence,
        }
    
    def _generate_processing_recommendations(self, quality_metrics, content_analysis, 
                                           layout_analysis, script_analysis,
                                           geometry_analysis, medical_analysis) -> Dict[str, Any]:
        """Generate OCR processing recommendations based on analysis."""
        
        # Engine selection logic
        handwritten_ratio = content_analysis['handwritten_ratio']
        quality_score = quality_metrics['quality_score']
        is_rotated = geometry_analysis['is_rotated']
        language_complexity = script_analysis['language_complexity']
        
        # Primary engine selection
        if handwritten_ratio > 0.6:
            primary_engine = "surya"
            estimated_time = 60.0
        elif language_complexity == 'multi' or is_rotated:
            primary_engine = "easyocr"
            estimated_time = 30.0
        else:
            primary_engine = "tesseract"
            estimated_time = 15.0
        
        # Secondary engine
        if primary_engine == "tesseract":
            secondary_engine = "easyocr"
        elif primary_engine == "easyocr":
            secondary_engine = "surya" if handwritten_ratio > 0.3 else "tesseract"
        else:  # surya
            secondary_engine = "easyocr"
        
        # Preprocessing requirements
        preprocessing_requirements = []
        if quality_score < 70:
            preprocessing_requirements.extend(["denoise", "enhance_contrast"])
        if geometry_analysis['needs_deskewing']:
            preprocessing_requirements.append("deskew")
        if geometry_analysis['is_rotated']:
            preprocessing_requirements.append("rotation_correction")
        
        return {
            'primary_engine': primary_engine,
            'secondary_engine': secondary_engine,
            'preprocessing_requirements': preprocessing_requirements,
            'estimated_time': estimated_time
        }
    
    def _estimate_noise_level(self, gray: np.ndarray) -> float:
        """Estimate noise level in the image."""
        # Use local standard deviation as noise indicator
        kernel = np.ones((5, 5), np.uint8)
        mean_filtered = cv2.filter2D(gray.astype(np.float32), -1, kernel/25)
        noise = np.std(gray.astype(np.float32) - mean_filtered)
        return min(100, noise * 2)
    
    def _estimate_dpi(self, gray: np.ndarray) -> int:
        """Estimate document DPI based on text characteristics."""
        # Simplified DPI estimation based on character height
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        heights = []
        for contour in contours:
            _, _, _, h = cv2.boundingRect(contour)
            if 5 < h < 50:  # Typical character height range
                heights.append(h)
        
        if heights:
            avg_char_height = np.median(heights)
            # Estimate DPI based on character height (typical character is ~12pt = ~16px at 96dpi)
            estimated_dpi = max(150, min(600, int(96 * 16 / avg_char_height)))
        else:
            estimated_dpi = 200  # Default assumption
        
        return estimated_dpi
    
    def _infer_document_type(self, image: np.ndarray, handwritten_ratio: float, 
                           text_density: float) -> DocumentType:
        """Infer document type based on characteristics."""
        # Simplified inference - would use more sophisticated methods
        if text_density > 0.3:
            return DocumentType.PRESCRIPTION
        elif handwritten_ratio > 0.7:
            return DocumentType.FORM
        else:
            return DocumentType.UNKNOWN
    
    def _initialize_script_patterns(self) -> Dict[str, Any]:
        """Initialize script detection patterns."""
        return {
            'latin': {'unicode_range': (0x0020, 0x007F)},
            'devanagari': {'unicode_range': (0x0900, 0x097F)},
            'tamil': {'unicode_range': (0x0B80, 0x0BFF)},
            # Add more scripts as needed
        }
    
    def _initialize_template_signatures(self) -> Dict[str, Any]:
        """Initialize hospital template signatures."""
        return {
            # Would contain known hospital template patterns
        }
    
    def _initialize_form_indicators(self) -> List[str]:
        """Initialize medical form indicator patterns."""
        return [
            'patient name', 'date of birth', 'medical record',
            'diagnosis', 'prescription', 'doctor', 'hospital'
        ]