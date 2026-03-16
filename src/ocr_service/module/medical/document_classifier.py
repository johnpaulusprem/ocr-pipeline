"""
Document Type Classification for Healthcare OCR Processing.
Automatically classifies medical documents to optimize OCR processing strategies.
"""

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2

class DocumentType(Enum):
    """Types of medical documents for classification."""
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
    PROGRESS_NOTES = "progress_notes"
    OPERATIVE_REPORT = "operative_report"
    EMERGENCY_REPORT = "emergency_report"
    REFERRAL_LETTER = "referral_letter"
    UNKNOWN = "unknown"

class ConfidenceLevel(Enum):
    """Classification confidence levels."""
    VERY_HIGH = "very_high"  # >0.9
    HIGH = "high"           # 0.7-0.9
    MEDIUM = "medium"       # 0.5-0.7
    LOW = "low"            # 0.3-0.5
    VERY_LOW = "very_low"  # <0.3

@dataclass
class DocumentFeatures:
    """Features extracted from document for classification."""
    text_keywords: List[str] = field(default_factory=list)
    layout_features: Dict[str, float] = field(default_factory=dict)
    structure_features: Dict[str, bool] = field(default_factory=dict)
    statistical_features: Dict[str, float] = field(default_factory=dict)
    visual_features: Dict[str, float] = field(default_factory=dict)
    full_text: str = ""  # Store full text for pattern matching

@dataclass
class ClassificationResult:
    """Result of document classification."""
    document_type: DocumentType
    confidence: float
    confidence_level: ConfidenceLevel
    alternative_types: List[Tuple[DocumentType, float]]
    features_used: DocumentFeatures
    processing_recommendations: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)

class DocumentClassifier:
    """Intelligent document classifier for healthcare documents."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
        # Classification patterns and rules
        self.document_patterns = self._initialize_document_patterns()
        self.layout_analyzers = self._initialize_layout_analyzers()
        
        # Performance tracking
        self.classification_history: Dict[DocumentType, List[float]] = {}
        
    def _initialize_document_patterns(self) -> Dict[DocumentType, Dict[str, Any]]:
        """Initialize patterns for each document type."""
        return {
            DocumentType.CLINICAL_NOTES: {
                'keywords': [
                    'chief complaint', 'history of present illness', 'physical exam',
                    'assessment', 'plan', 'subjective', 'objective', 'soap',
                    'patient presents', 'examination', 'impression'
                ],
                'required_sections': ['assessment', 'plan'],
                'typical_length': (500, 5000),
                'structure_indicators': ['sections', 'paragraphs'],
                'confidence_weights': {
                    'keywords': 0.4,
                    'sections': 0.3,
                    'length': 0.2,
                    'structure': 0.1
                }
            },
            
            DocumentType.LAB_REPORT: {
                'keywords': [
                    'laboratory', 'lab results', 'specimen', 'reference range',
                    'normal range', 'abnormal', 'glucose', 'hemoglobin',
                    'creatinine', 'wbc', 'rbc', 'platelet', 'urinalysis',
                    # Indian lab report formats
                    'test report', 'test name', 'pathology', 'pathlabs',
                    'bio. ref.', 'bio ref', 'collected', 'reported',
                    'lab no', 'hemogram', 'packed cell volume', 'pcv',
                    'leukocyte', 'leucocyte', 'tlc', 'dlc', 'mcv', 'mch', 'mchc',
                    'neutrophils', 'lymphocytes', 'monocytes', 'eosinophils',
                    'lft', 'kft', 'lipid profile', 'thyroid', 'tsh', 'hba1c'
                ],
                'numeric_patterns': [
                    # Original patterns
                    r'\d+\.\d+\s*(mg/dl|mmol/l|g/dl)',
                    r'\d+\s*(k/ul|cells/ul)',
                    r'\d+\-\d+\s*(reference|normal)',
                    # Indian lab formats - many more unit types
                    r'\d+\.\d+\s*(?:g/dl|g/dL|mg/dl|mg/dL|mmol/l|mmol/L)',
                    r'\d+\.\d+\s*(?:thou/mm3|mill/mm3|thou/cumm|mill/cumm)',
                    r'\d+\.\d+\s*(?:fL|fl|pg|pL)',
                    r'\d+\.\d+\s*%',  # Percentage values
                    r'\d+\s*thou/mm3',  # Integer values with thou/mm3
                    # Reference ranges with spaces (Indian format)
                    r'\d+\.\d+\s*-\s*\d+\.\d+',  # "13.00 - 17.00"
                    r'\d+\s*-\s*\d+',  # "40 - 50"
                    # Multiple test values on same line (strong indicator)
                    r'\d+\.\d+\s+[a-z/]+\s+\d+\.\d+\s*-\s*\d+\.\d+'
                ],
                'table_indicators': True,
                'typical_length': (200, 5000),  # Labs can be longer
                'confidence_weights': {
                    'keywords': 0.25,
                    'numeric_patterns': 0.5,  # Increased - most important for labs
                    'tables': 0.15,
                    'length': 0.1
                }
            },
            
            DocumentType.PRESCRIPTION: {
                'keywords': [
                    'prescription', 'rx', 'medication', 'dosage', 'refills',
                    'sig:', 'disp:', 'take', 'twice daily', 'once daily',
                    'as needed', 'prn', 'bid', 'tid', 'qid',
                    # Indian prescription formats
                    'tab.', 'cap.', 'syrup', 'syrp', 'inj.', 'ointment',
                    'tablet', 'capsule', 'medicine prescribed'
                ],
                'medication_patterns': [
                    r'\d+\s*mg\s*(daily|bid|tid)',
                    r'take\s+\d+\s+(tablet|capsule)',
                    r'#\d+\s*(tablets|capsules)',
                    # Indian prescription formats - TAB. DRUG mg pattern
                    r'(?:TAB|CAP|INJ|SYRP)\.\s+[A-Z][A-Za-z\-]+\s+\d+\s*(?:mg|mcg|ml)',
                    # Multiple dosage mentions (strong indicator)
                    r'\d+\s*mg.*\d+\s*mg.*\d+\s*mg',
                    # Drug name with dosage
                    r'[A-Z][a-z]+\s+\d+\s*(?:mg|mcg)'
                ],
                'format_indicators': ['sig_line', 'quantity_line'],
                'typical_length': (50, 1500),  # Increased for Indian prescriptions with multiple drugs
                'confidence_weights': {
                    'keywords': 0.3,
                    'medication_patterns': 0.5,  # Increased weight for medication patterns
                    'format': 0.1,
                    'length': 0.1
                }
            },
            
            DocumentType.DISCHARGE_SUMMARY: {
                'keywords': [
                    'discharge', 'admission', 'hospital course', 'diagnosis',
                    'medications on discharge', 'follow-up', 'discharge instructions',
                    'principal diagnosis', 'secondary diagnosis', 'admitted'
                ],
                'required_sections': ['diagnosis', 'discharge'],
                'typical_length': (800, 4000),
                'structure_indicators': ['discharge_sections'],
                'confidence_weights': {
                    'keywords': 0.4,
                    'sections': 0.3,
                    'length': 0.2,
                    'structure': 0.1
                }
            },
            
            DocumentType.RADIOLOGY_REPORT: {
                'keywords': [
                    'radiology', 'imaging', 'x-ray', 'ct scan', 'mri', 'ultrasound',
                    'findings', 'impression', 'technique', 'contrast', 'study',
                    'radiologic', 'anatomy', 'pathology'
                ],
                'technical_terms': [
                    'axial', 'sagittal', 'coronal', 'enhancement',
                    'attenuation', 'signal intensity', 'hypodense', 'isodense'
                ],
                'typical_length': (300, 2000),
                'confidence_weights': {
                    'keywords': 0.4,
                    'technical_terms': 0.3,
                    'length': 0.2,
                    'structure': 0.1
                }
            },
            
            DocumentType.INSURANCE_FORM: {
                'keywords': [
                    'insurance', 'claim', 'policy', 'member id', 'group number',
                    'prior authorization', 'coverage', 'benefits', 'copay',
                    'deductible', 'subscriber', 'dependent'
                ],
                'form_indicators': [
                    'boxes', 'checkboxes', 'form_fields', 'signature_lines'
                ],
                'typical_length': (100, 1000),
                'confidence_weights': {
                    'keywords': 0.3,
                    'form_indicators': 0.4,
                    'length': 0.2,
                    'structure': 0.1
                }
            },
            
            DocumentType.MEDICATION_LIST: {
                'keywords': [
                    'medication list', 'current medications', 'drug list',
                    'prescriptions', 'pharmacy', 'allergies'
                ],
                'medication_indicators': [
                    'multiple_medications', 'dosage_column', 'frequency_column'
                ],
                'list_structure': True,
                'typical_length': (200, 1500),
                'confidence_weights': {
                    'keywords': 0.3,
                    'medication_indicators': 0.4,
                    'list_structure': 0.2,
                    'length': 0.1
                }
            },
            
            DocumentType.CONSENT_FORM: {
                'keywords': [
                    'consent', 'agreement', 'acknowledge', 'understand',
                    'risks', 'benefits', 'complications', 'signature',
                    'witness', 'patient rights', 'privacy'
                ],
                'legal_indicators': [
                    'signature_blocks', 'witness_lines', 'date_lines',
                    'legal_language'
                ],
                'typical_length': (500, 3000),
                'confidence_weights': {
                    'keywords': 0.4,
                    'legal_indicators': 0.3,
                    'length': 0.2,
                    'structure': 0.1
                }
            }
        }
    
    def _initialize_layout_analyzers(self) -> Dict[str, Any]:
        """Initialize layout analysis functions."""
        return {
            'table_detector': self._detect_table_layout,
            'form_detector': self._detect_form_layout,
            'section_detector': self._detect_section_layout,
            'list_detector': self._detect_list_layout,
            'signature_detector': self._detect_signature_layout
        }
    
    def classify_document(self, image: np.ndarray, 
                         extracted_text: Optional[str] = None) -> ClassificationResult:
        """
        Classify document type based on image and optional extracted text.
        
        Args:
            image: Document image
            extracted_text: Pre-extracted text (optional)
            
        Returns:
            ClassificationResult with classification details
        """
        # Extract features
        features = self._extract_features(image, extracted_text)
        
        # Calculate scores for each document type
        type_scores = {}
        detailed_scores = {}
        
        for doc_type, patterns in self.document_patterns.items():
            score, details = self._calculate_type_score(features, patterns)
            type_scores[doc_type] = score
            detailed_scores[doc_type] = details
        
        # Find best match
        best_type = max(type_scores.keys(), key=lambda k: type_scores[k])
        best_confidence = type_scores[best_type]
        
        # Get alternative types (sorted by score)
        alternatives = sorted(
            [(t, s) for t, s in type_scores.items() if t != best_type],
            key=lambda x: x[1], reverse=True
        )[:3]  # Top 3 alternatives
        
        # Determine confidence level
        confidence_level = self._determine_confidence_level(best_confidence)
        
        # Generate processing recommendations
        recommendations = self._generate_processing_recommendations(
            best_type, best_confidence, features
        )
        
        return ClassificationResult(
            document_type=best_type,
            confidence=best_confidence,
            confidence_level=confidence_level,
            alternative_types=alternatives,
            features_used=features,
            processing_recommendations=recommendations,
            metadata={
                'detailed_scores': detailed_scores,
                'feature_summary': self._summarize_features(features)
            }
        )
    
    def _extract_features(self, image: np.ndarray,
                         extracted_text: Optional[str]) -> DocumentFeatures:
        """Extract features from document for classification."""
        features = DocumentFeatures()

        # Text-based features
        if extracted_text:
            features.full_text = extracted_text  # Store full text
            features.text_keywords = self._extract_keywords(extracted_text)
            features.statistical_features = self._calculate_text_statistics(extracted_text)

        # Layout features
        features.layout_features = self._analyze_layout(image)

        # Structure features
        features.structure_features = self._analyze_structure(image)
        
        # Visual features
        features.visual_features = self._analyze_visual_characteristics(image)
        
        return features
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from text."""
        if not text:
            return []
        
        # Normalize text
        text_lower = text.lower()
        
        # Collect all keywords from patterns
        all_keywords = set()
        for patterns in self.document_patterns.values():
            all_keywords.update(patterns.get('keywords', []))
            all_keywords.update(patterns.get('technical_terms', []))
        
        # Find matching keywords
        found_keywords = []
        for keyword in all_keywords:
            if keyword in text_lower:
                found_keywords.append(keyword)
        
        return found_keywords
    
    def _calculate_text_statistics(self, text: str) -> Dict[str, float]:
        """Calculate statistical features of text."""
        if not text:
            return {}
        
        lines = text.split('\n')
        words = text.split()
        
        return {
            'total_length': len(text),
            'word_count': len(words),
            'line_count': len(lines),
            'avg_word_length': np.mean([len(word) for word in words]) if words else 0,
            'avg_line_length': np.mean([len(line) for line in lines]) if lines else 0,
            'numeric_ratio': len(re.findall(r'\d', text)) / len(text) if text else 0,
            'punctuation_ratio': len(re.findall(r'[.,;:!?]', text)) / len(text) if text else 0,
            'uppercase_ratio': len(re.findall(r'[A-Z]', text)) / len(text) if text else 0
        }
    
    def _analyze_layout(self, image: np.ndarray) -> Dict[str, float]:
        """Analyze layout characteristics of the document."""
        height, width = image.shape[:2]
        
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        # Detect layout elements
        layout_features = {
            'aspect_ratio': width / height,
            'has_tables': self._detect_table_layout(gray),
            'has_forms': self._detect_form_layout(gray),
            'has_sections': self._detect_section_layout(gray),
            'has_lists': self._detect_list_layout(gray),
            'has_signatures': self._detect_signature_layout(gray),
            'text_density': self._calculate_text_density(gray),
            'white_space_ratio': self._calculate_whitespace_ratio(gray)
        }
        
        return layout_features
    
    def _analyze_structure(self, image: np.ndarray) -> Dict[str, bool]:
        """Analyze structural features of the document."""
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        return {
            'has_header': self._detect_header_structure(gray),
            'has_footer': self._detect_footer_structure(gray),
            'has_columns': self._detect_column_structure(gray),
            'has_paragraphs': self._detect_paragraph_structure(gray),
            'has_bullet_points': self._detect_bullet_points(gray),
            'has_numbering': self._detect_numbering(gray),
            'has_checkboxes': self._detect_checkboxes(gray),
            'has_form_fields': self._detect_form_fields(gray)
        }
    
    def _analyze_visual_characteristics(self, image: np.ndarray) -> Dict[str, float]:
        """Analyze visual characteristics of the document."""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        return {
            'brightness': np.mean(gray) / 255.0,
            'contrast': np.std(gray) / 255.0,
            'edge_density': self._calculate_edge_density(gray),
            'line_density': self._calculate_line_density(gray),
            'noise_level': self._estimate_noise_level(gray)
        }
    
    def _calculate_type_score(self, features: DocumentFeatures, 
                            patterns: Dict[str, Any]) -> Tuple[float, Dict[str, float]]:
        """Calculate score for a specific document type."""
        scores = {}
        weights = patterns.get('confidence_weights', {})
        
        # Keyword matching score
        if 'keywords' in patterns and features.text_keywords:
            matching_keywords = set(features.text_keywords) & set(patterns['keywords'])
            keyword_score = len(matching_keywords) / len(patterns['keywords'])
            scores['keywords'] = keyword_score
        else:
            scores['keywords'] = 0.0
        
        # Technical terms score (if applicable)
        if 'technical_terms' in patterns and features.text_keywords:
            matching_terms = set(features.text_keywords) & set(patterns['technical_terms'])
            tech_score = len(matching_terms) / len(patterns['technical_terms']) if patterns['technical_terms'] else 0
            scores['technical_terms'] = tech_score
        else:
            scores['technical_terms'] = 0.0
        
        # Length score
        if 'typical_length' in patterns and 'total_length' in features.statistical_features:
            min_len, max_len = patterns['typical_length']
            actual_len = features.statistical_features['total_length']
            if min_len <= actual_len <= max_len:
                length_score = 1.0
            else:
                # Penalize deviations from typical length
                if actual_len < min_len:
                    length_score = actual_len / min_len
                else:
                    length_score = max_len / actual_len
                length_score = max(0.0, min(1.0, length_score))
            scores['length'] = length_score
        else:
            scores['length'] = 0.5  # Neutral score
        
        # Layout structure scores
        layout_indicators = [
            'table_indicators', 'form_indicators', 'structure_indicators',
            'list_structure', 'legal_indicators'
        ]
        
        for indicator in layout_indicators:
            if indicator in patterns:
                if indicator == 'table_indicators' and patterns[indicator]:
                    scores['tables'] = features.layout_features.get('has_tables', 0.0)
                elif indicator == 'form_indicators':
                    scores['form'] = features.layout_features.get('has_forms', 0.0)
                elif indicator == 'list_structure' and patterns[indicator]:
                    scores['lists'] = features.layout_features.get('has_lists', 0.0)
                elif indicator == 'legal_indicators':
                    scores['legal'] = features.layout_features.get('has_signatures', 0.0)
        
        # Numeric patterns score (for lab reports)
        if 'numeric_patterns' in patterns and features.full_text:
            # Count how many numeric patterns match
            pattern_matches = 0
            for num_pattern in patterns['numeric_patterns']:
                matches = re.findall(num_pattern, features.full_text, re.IGNORECASE)
                if matches:
                    pattern_matches += min(5, len(matches))  # Cap at 5 per pattern

            # BOOST: Direct count of lab-specific units and reference ranges
            # These are very strong lab report indicators
            unit_patterns = [
                r'\d+\.\d+\s*g/dL',
                r'\d+\.\d+\s*thou/mm3',
                r'\d+\.\d+\s*mill/mm3',
                r'\d+\.\d+\s*%',
                r'\d+\.\d+\s*fL',
                r'\d+\.\d+\s*pg',
                r'\d+\.\d+\s*-\s*\d+\.\d+',  # Reference range pattern
            ]

            unit_count = 0
            for unit_pattern in unit_patterns:
                matches = re.findall(unit_pattern, features.full_text, re.IGNORECASE)
                unit_count += len(matches)

            # If we have 10+ lab units/ranges, give full score
            if unit_count >= 10:
                numeric_score = 1.0
            else:
                # Score based on pattern matches
                max_possible = len(patterns['numeric_patterns']) * 5
                numeric_score = min(1.0, (pattern_matches + unit_count) / max(1, max_possible))

            scores['numeric_patterns'] = numeric_score

        # Medication patterns score (for prescriptions)
        if 'medication_patterns' in patterns and features.full_text:
            # Count how many medication patterns match in the text
            pattern_matches = 0
            for med_pattern in patterns['medication_patterns']:
                matches = re.findall(med_pattern, features.full_text, re.IGNORECASE)
                if matches:
                    # Each match adds to score, bonus for multiple matches
                    pattern_matches += min(3, len(matches))  # Cap at 3 per pattern

            # BOOST: Direct count of TAB., CAP., INJ., SYRP indicators
            # These are very strong prescription indicators
            tab_count = len(re.findall(r'\bTAB\.\s', features.full_text, re.IGNORECASE))
            cap_count = len(re.findall(r'\bCAP\.\s', features.full_text, re.IGNORECASE))
            inj_count = len(re.findall(r'\bINJ\.\s', features.full_text, re.IGNORECASE))
            syrp_count = len(re.findall(r'\bSYRP\b', features.full_text, re.IGNORECASE))

            indicator_count = tab_count + cap_count + inj_count + syrp_count

            # If we have 3+ medication indicators, give full score
            if indicator_count >= 3:
                med_score = 1.0
            else:
                # Score based on pattern matches (multiple matches boost score)
                max_possible = len(patterns['medication_patterns']) * 3
                med_score = min(1.0, (pattern_matches + indicator_count) / max(1, max_possible))

            scores['medication_patterns'] = med_score

        # Calculate weighted final score
        final_score = 0.0
        total_weight = 0.0
        
        for score_type, score_value in scores.items():
            weight = weights.get(score_type, 0.1)  # Default weight
            final_score += score_value * weight
            total_weight += weight
        
        if total_weight > 0:
            final_score /= total_weight
        
        return final_score, scores
    
    def _determine_confidence_level(self, confidence: float) -> ConfidenceLevel:
        """Determine confidence level based on score."""
        if confidence > 0.9:
            return ConfidenceLevel.VERY_HIGH
        elif confidence > 0.7:
            return ConfidenceLevel.HIGH
        elif confidence > 0.5:
            return ConfidenceLevel.MEDIUM
        elif confidence > 0.3:
            return ConfidenceLevel.LOW
        else:
            return ConfidenceLevel.VERY_LOW
    
    def _generate_processing_recommendations(self, doc_type: DocumentType,
                                           confidence: float,
                                           features: DocumentFeatures) -> Dict[str, Any]:
        """Generate processing recommendations based on classification."""
        recommendations = {
            'ocr_strategy': 'standard',
            'preprocessing_focus': [],
            'postprocessing_focus': [],
            'quality_thresholds': {},
            'special_handling': []
        }
        
        # Document-specific recommendations
        if doc_type == DocumentType.LAB_REPORT:
            recommendations.update({
                'ocr_strategy': 'table_optimized',
                'preprocessing_focus': ['table_enhancement', 'line_detection'],
                'postprocessing_focus': ['numeric_validation', 'unit_correction'],
                'quality_thresholds': {'min_confidence': 0.85},
                'special_handling': ['preserve_table_structure', 'validate_ranges']
            })
        
        elif doc_type == DocumentType.PRESCRIPTION:
            recommendations.update({
                'ocr_strategy': 'handwriting_optimized',
                'preprocessing_focus': ['handwriting_enhancement', 'noise_reduction'],
                'postprocessing_focus': ['medication_validation', 'dosage_correction'],
                'quality_thresholds': {'min_confidence': 0.9},
                'special_handling': ['medical_spell_check', 'dosage_validation']
            })
        
        elif doc_type == DocumentType.CLINICAL_NOTES:
            recommendations.update({
                'ocr_strategy': 'paragraph_optimized',
                'preprocessing_focus': ['text_enhancement', 'layout_preservation'],
                'postprocessing_focus': ['medical_terminology', 'section_parsing'],
                'quality_thresholds': {'min_confidence': 0.8},
                'special_handling': ['preserve_sections', 'medical_context']
            })
        
        elif doc_type == DocumentType.INSURANCE_FORM:
            recommendations.update({
                'ocr_strategy': 'form_optimized',
                'preprocessing_focus': ['form_alignment', 'checkbox_enhancement'],
                'postprocessing_focus': ['field_validation', 'format_standardization'],
                'quality_thresholds': {'min_confidence': 0.85},
                'special_handling': ['checkbox_analysis', 'field_extraction']
            })
        
        # Confidence-based adjustments
        if confidence < 0.7:
            recommendations['special_handling'].append('manual_review_recommended')
            recommendations['quality_thresholds']['verification_required'] = True
        
        # Feature-based adjustments
        if features.layout_features.get('has_tables', 0) > 0.5:
            recommendations['preprocessing_focus'].append('table_structure_preservation')
        
        if features.layout_features.get('has_signatures', 0) > 0.5:
            recommendations['special_handling'].append('signature_preservation')
        
        return recommendations
    
    def _summarize_features(self, features: DocumentFeatures) -> Dict[str, Any]:
        """Create a summary of extracted features."""
        return {
            'keyword_count': len(features.text_keywords),
            'top_keywords': features.text_keywords[:5],
            'layout_elements': {
                k: v for k, v in features.layout_features.items() 
                if isinstance(v, bool) and v
            },
            'text_characteristics': {
                'length': features.statistical_features.get('total_length', 0),
                'word_count': features.statistical_features.get('word_count', 0),
                'numeric_content': features.statistical_features.get('numeric_ratio', 0) > 0.1
            }
        }
    
    # Layout detection helper methods
    def _detect_table_layout(self, image: np.ndarray) -> float:
        """Detect presence of tables in the image."""
        # Detect horizontal and vertical lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        
        horizontal_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, vertical_kernel)
        
        h_line_pixels = np.sum(horizontal_lines < 128)
        v_line_pixels = np.sum(vertical_lines < 128)
        total_pixels = image.size
        
        line_ratio = (h_line_pixels + v_line_pixels) / total_pixels
        return min(1.0, line_ratio * 100)  # Scale up
    
    def _detect_form_layout(self, image: np.ndarray) -> float:
        """Detect form-like structures."""
        # Look for rectangular regions (form fields)
        contours, _ = cv2.findContours(
            cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        rectangular_count = 0
        for contour in contours:
            # Approximate contour to polygon
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Check if it's roughly rectangular
            if len(approx) == 4 and cv2.contourArea(contour) > 1000:
                rectangular_count += 1
        
        return min(1.0, rectangular_count / 10.0)  # Normalize
    
    def _detect_section_layout(self, image: np.ndarray) -> float:
        """Detect section-based layout."""
        # Look for horizontal text blocks separated by whitespace
        horizontal_projection = np.sum(image < 128, axis=1)
        
        # Find transitions between text and whitespace
        transitions = 0
        in_text = False
        threshold = np.max(horizontal_projection) * 0.1
        
        for projection in horizontal_projection:
            if projection > threshold and not in_text:
                transitions += 1
                in_text = True
            elif projection <= threshold:
                in_text = False
        
        return min(1.0, transitions / 20.0)  # Normalize
    
    def _detect_list_layout(self, image: np.ndarray) -> float:
        """Detect list-like structures."""
        # Simple heuristic: look for regular vertical spacing
        horizontal_projection = np.sum(image < 128, axis=1)
        
        # Find peaks (text lines)
        peaks = []
        threshold = np.max(horizontal_projection) * 0.3
        
        for i, projection in enumerate(horizontal_projection):
            if projection > threshold:
                peaks.append(i)
        
        if len(peaks) < 3:
            return 0.0
        
        # Check for regular spacing
        spacings = [peaks[i+1] - peaks[i] for i in range(len(peaks)-1)]
        if spacings:
            spacing_std = np.std(spacings)
            spacing_mean = np.mean(spacings)
            regularity = 1.0 - min(1.0, spacing_std / spacing_mean) if spacing_mean > 0 else 0
            return regularity * min(1.0, len(peaks) / 10.0)
        
        return 0.0
    
    def _detect_signature_layout(self, image: np.ndarray) -> float:
        """Detect signature blocks or lines."""
        # Look for horizontal lines (signature lines)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 1))
        horizontal_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal_kernel)
        
        line_pixels = np.sum(horizontal_lines < 128)
        total_pixels = image.size
        
        return min(1.0, line_pixels / total_pixels * 200)
    
    def _calculate_text_density(self, image: np.ndarray) -> float:
        """Calculate text density in the image."""
        text_pixels = np.sum(image < 128)
        total_pixels = image.size
        return text_pixels / total_pixels
    
    def _calculate_whitespace_ratio(self, image: np.ndarray) -> float:
        """Calculate ratio of whitespace to content."""
        white_pixels = np.sum(image > 200)
        total_pixels = image.size
        return white_pixels / total_pixels
    
    def _detect_header_structure(self, image: np.ndarray) -> bool:
        """Detect header structure."""
        height = image.shape[0]
        top_region = image[:height//10, :]  # Top 10%
        
        text_density = self._calculate_text_density(top_region)
        return text_density > 0.05  # Has some text in header area
    
    def _detect_footer_structure(self, image: np.ndarray) -> bool:
        """Detect footer structure."""
        height = image.shape[0]
        bottom_region = image[-height//10:, :]  # Bottom 10%
        
        text_density = self._calculate_text_density(bottom_region)
        return text_density > 0.02  # Has some text in footer area
    
    def _detect_column_structure(self, image: np.ndarray) -> bool:
        """Detect multi-column layout."""
        # Analyze vertical projection
        vertical_projection = np.sum(image < 128, axis=0)
        
        # Find valleys (column separators)
        threshold = np.max(vertical_projection) * 0.1
        valleys = 0
        
        for projection in vertical_projection:
            if projection < threshold:
                valleys += 1
        
        # If significant valleys exist, likely multi-column
        return valleys > image.shape[1] * 0.05
    
    def _detect_paragraph_structure(self, image: np.ndarray) -> bool:
        """Detect paragraph structures."""
        # Look for indentation patterns
        lines_with_text = []
        horizontal_projection = np.sum(image < 128, axis=1)
        threshold = np.max(horizontal_projection) * 0.2
        
        for i, projection in enumerate(horizontal_projection):
            if projection > threshold:
                # Find first text pixel in this line
                line = image[i, :]
                first_text = np.argmax(line < 128) if np.any(line < 128) else 0
                lines_with_text.append(first_text)
        
        if len(lines_with_text) < 3:
            return False
        
        # Check for variation in starting positions (indentation)
        return np.std(lines_with_text) > 10  # Some variation in indentation
    
    def _detect_bullet_points(self, image: np.ndarray) -> bool:
        """Detect bullet point structures."""
        # Simple heuristic: look for small circular or square regions
        # at regular intervals
        contours, _ = cv2.findContours(
            cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        small_regions = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if 10 < area < 100:  # Small regions that might be bullets
                small_regions += 1
        
        return small_regions > 3  # Multiple small regions suggest bullets
    
    def _detect_numbering(self, image: np.ndarray) -> bool:
        """Detect numbered list structures."""
        # This would require OCR to detect actual numbers
        # For now, use a simple heuristic based on layout
        return self._detect_list_layout(image) > 0.5
    
    def _detect_checkboxes(self, image: np.ndarray) -> bool:
        """Detect checkbox structures."""
        # Look for small square regions
        contours, _ = cv2.findContours(
            cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1],
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        square_count = 0
        for contour in contours:
            # Check if contour is roughly square
            x, y, w, h = cv2.boundingRect(contour)
            if 10 < w < 30 and 10 < h < 30 and 0.8 < w/h < 1.2:
                square_count += 1
        
        return square_count > 2
    
    def _detect_form_fields(self, image: np.ndarray) -> bool:
        """Detect form field structures."""
        # Look for horizontal lines (underlines for form fields)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (30, 1))
        horizontal_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal_kernel)
        
        line_pixels = np.sum(horizontal_lines < 128)
        total_pixels = image.size
        
        return (line_pixels / total_pixels) > 0.005  # Some horizontal lines present
    
    def _calculate_edge_density(self, image: np.ndarray) -> float:
        """Calculate edge density in the image."""
        edges = cv2.Canny(image, 50, 150)
        edge_pixels = np.sum(edges > 0)
        total_pixels = image.size
        return edge_pixels / total_pixels
    
    def _calculate_line_density(self, image: np.ndarray) -> float:
        """Calculate density of straight lines."""
        edges = cv2.Canny(image, 50, 150)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
        
        if lines is not None:
            return min(1.0, len(lines) / 100.0)  # Normalize
        return 0.0
    
    def _estimate_noise_level(self, image: np.ndarray) -> float:
        """Estimate noise level in the image."""
        # Use Laplacian variance as noise estimate
        laplacian_var = cv2.Laplacian(image, cv2.CV_64F).var()
        return min(1.0, laplacian_var / 1000.0)  # Normalize

def test_document_classifier():
    """Test function for document classifier."""
    classifier = DocumentClassifier()
    
    # Create test images for different document types
    test_cases = [
        {
            'name': 'Lab Report',
            'image': _create_lab_report_image(),
            'text': 'Laboratory Results\nGlucose: 95 mg/dl (70-100)\nHemoglobin: 14.2 g/dl (12.0-16.0)\nCreatinine: 0.9 mg/dl (0.6-1.2)'
        },
        {
            'name': 'Prescription',
            'image': _create_prescription_image(),
            'text': 'Prescription\nRx: Lisinopril 10mg\nSig: Take 1 tablet daily\nDisp: #30\nRefills: 2'
        },
        {
            'name': 'Clinical Notes',
            'image': _create_clinical_notes_image(),
            'text': 'Chief Complaint: Chest pain\nHistory of Present Illness: Patient presents with...\nPhysical Exam: Normal\nAssessment: Likely anxiety\nPlan: Follow up in 1 week'
        }
    ]
    
    print("Testing Document Classifier:")
    print("-" * 50)
    
    for test_case in test_cases:
        print(f"\nTest Case: {test_case['name']}")
        
        result = classifier.classify_document(
            test_case['image'], 
            test_case['text']
        )
        
        print(f"  Classification: {result.document_type.value}")
        print(f"  Confidence: {result.confidence:.3f} ({result.confidence_level.value})")
        print(f"  Top Keywords: {result.features_used.text_keywords[:3]}")
        
        print(f"  Processing Recommendations:")
        for key, value in result.processing_recommendations.items():
            if isinstance(value, list) and value:
                print(f"    {key}: {', '.join(value[:2])}")
            elif not isinstance(value, (list, dict)):
                print(f"    {key}: {value}")
        
        if result.alternative_types:
            print(f"  Alternatives: {[(t.value, f'{s:.2f}') for t, s in result.alternative_types[:2]]}")
    
    return classifier

def _create_lab_report_image():
    """Create a simulated lab report image."""
    image = np.ones((400, 300, 3), dtype=np.uint8) * 255
    
    # Add title
    cv2.putText(image, "LABORATORY RESULTS", (20, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
    # Add table-like structure
    cv2.line(image, (20, 60), (280, 60), (0, 0, 0), 1)  # Header line
    cv2.putText(image, "Test", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(image, "Result", (120, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(image, "Reference", (200, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    # Add test results
    cv2.putText(image, "Glucose", (30, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(image, "95 mg/dl", (120, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    cv2.putText(image, "70-100", (200, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
    
    return image

def _create_prescription_image():
    """Create a simulated prescription image."""
    image = np.ones((300, 400, 3), dtype=np.uint8) * 255
    
    cv2.putText(image, "PRESCRIPTION", (100, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(image, "Rx: Lisinopril 10mg", (30, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(image, "Sig: Take 1 tablet daily", (30, 110), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(image, "Disp: #30", (30, 140), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return image

def _create_clinical_notes_image():
    """Create a simulated clinical notes image."""
    image = np.ones((500, 400, 3), dtype=np.uint8) * 255
    
    cv2.putText(image, "CLINICAL NOTES", (100, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Add sections
    cv2.putText(image, "Chief Complaint:", (30, 70), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    cv2.putText(image, "Chest pain", (30, 100), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    cv2.putText(image, "Assessment:", (30, 140), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    cv2.putText(image, "Likely anxiety", (30, 170), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    cv2.putText(image, "Plan:", (30, 210), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    cv2.putText(image, "Follow up in 1 week", (30, 240), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return image

if __name__ == "__main__":
    test_document_classifier()