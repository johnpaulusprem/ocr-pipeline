"""
Tesseract OCR Engine with Medical Optimizations.
Provides advanced Tesseract configuration and medical-specific enhancements.
"""

import logging
import os
import tempfile
from dataclasses import dataclass
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np
import cv2

try:
    import pytesseract
    from PIL import Image
    HAS_TESSERACT = True
except ImportError:
    HAS_TESSERACT = False

# Import memory optimization utilities
from ..optimized_base import MemoryOptimizedImageManager

# Import PSM router for intelligent PSM selection
from .psm_router import PSMRouter, RegionType, DocumentType

class TesseractOEM(Enum):
    """Tesseract OCR Engine Mode."""
    LEGACY_ONLY = 0
    NEURAL_NETS_LSTM_ONLY = 1
    LEGACY_PLUS_LSTM = 2
    DEFAULT = 3

class TesseractPSM(Enum):
    """Tesseract Page Segmentation Mode."""
    OSD_ONLY = 0
    AUTO_OSD = 1
    AUTO_ONLY = 2
    AUTO = 3
    SINGLE_COLUMN = 4
    SINGLE_VERTICAL_BLOCK = 5
    SINGLE_UNIFORM_BLOCK = 6
    SINGLE_TEXT_LINE = 7
    SINGLE_WORD = 8
    SINGLE_WORD_CIRCLE = 9
    SINGLE_CHARACTER = 10
    SPARSE_TEXT = 11
    SPARSE_TEXT_OSD = 12
    RAW_LINE_NO_SPACES = 13

class FieldType(Enum):
    """Medical field types for OCR optimization."""
    PATIENT_NAME = "patient_name"
    DATE = "date"
    MRN = "mrn"
    NUMERIC = "numeric"
    PHONE = "phone"
    ADDRESS = "address"
    MEDICATION = "medication"
    DIAGNOSIS = "diagnosis"
    FREE_TEXT = "free_text"
    SIGNATURE = "signature"

@dataclass
class OCRConfig:
    """Tesseract OCR configuration."""
    oem: TesseractOEM = TesseractOEM.NEURAL_NETS_LSTM_ONLY
    psm: TesseractPSM = TesseractPSM.AUTO
    language: str = 'eng'
    whitelist: Optional[str] = None
    blacklist: Optional[str] = None
    dpi: Optional[int] = None
    tessdata_dir: Optional[str] = None
    custom_config: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.custom_config is None:
            self.custom_config = {}

@dataclass
class OCRResult:
    """Tesseract OCR result."""
    text: str
    confidence: float
    word_confidences: List[float]
    bbox: Tuple[int, int, int, int]
    word_bboxes: List[Tuple[int, int, int, int]]
    processing_time: float
    config_used: OCRConfig
    metadata: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}

class TesseractEngine:
    """Advanced Tesseract OCR engine with medical optimizations."""
    
    def __init__(self, tessdata_dir: Optional[str] = None):
        self.logger = logging.getLogger(__name__)
        self.tessdata_dir = tessdata_dir

        # Initialize PSM router for intelligent document-level PSM selection
        self.psm_router = PSMRouter()

        # Medical lexicon patterns
        self.medical_lexicon = self._load_medical_lexicon()

        # Field-specific configurations
        self.field_configs = self._initialize_field_configs()

        # Region-specific PSM routing (legacy fallback)
        self.region_psm_routing = {
            'header': TesseractPSM.SINGLE_TEXT_LINE,
            'footer': TesseractPSM.SINGLE_TEXT_LINE,
            'paragraph': TesseractPSM.SINGLE_UNIFORM_BLOCK,
            'table': TesseractPSM.SINGLE_UNIFORM_BLOCK,
            'form_field': TesseractPSM.SINGLE_WORD,
            'signature': TesseractPSM.SPARSE_TEXT,
            'handwriting': TesseractPSM.SINGLE_TEXT_LINE,
            'title': TesseractPSM.SINGLE_TEXT_LINE,
            'list': TesseractPSM.SINGLE_VERTICAL_BLOCK,
            'default': TesseractPSM.AUTO
        }

        # Verify Tesseract installation
        self._verify_tesseract()
    
    def _verify_tesseract(self):
        """Verify Tesseract installation and configuration."""
        if not HAS_TESSERACT:
            self.logger.error("pytesseract not available")
            return False
            
        try:
            version = pytesseract.get_tesseract_version()
            self.logger.info(f"Tesseract version: {version}")
            
            # Check available languages
            languages = pytesseract.get_languages()
            self.logger.info(f"Available languages: {languages}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Tesseract verification failed: {e}")
            return False
    
    def _load_medical_lexicon(self) -> Dict[str, List[str]]:
        """Load medical vocabulary for spell correction."""
        return {
            'medications': [
                'acetaminophen', 'ibuprofen', 'aspirin', 'amoxicillin', 'lisinopril',
                'metformin', 'amlodipine', 'metoprolol', 'omeprazole', 'simvastatin',
                'losartan', 'albuterol', 'furosemide', 'prednisone', 'tramadol',
                'gabapentin', 'sertraline', 'trazodone', 'pantoprazole', 'warfarin'
            ],
            'procedures': [
                'colonoscopy', 'endoscopy', 'biopsy', 'angiography', 'ultrasound',
                'mammography', 'echocardiogram', 'electrocardiogram', 'mri', 'ct scan',
                'x-ray', 'blood test', 'urinalysis', 'spirometry', 'bone scan'
            ],
            'diagnoses': [
                'hypertension', 'diabetes', 'pneumonia', 'bronchitis', 'asthma',
                'arthritis', 'depression', 'anxiety', 'migraine', 'osteoporosis',
                'hyperlipidemia', 'gastroesophageal reflux', 'chronic kidney disease',
                'coronary artery disease', 'congestive heart failure'
            ],
            'anatomy': [
                'heart', 'lung', 'liver', 'kidney', 'brain', 'stomach', 'intestine',
                'pancreas', 'spleen', 'bladder', 'prostate', 'uterus', 'ovary',
                'thyroid', 'adrenal', 'pituitary', 'spine', 'femur', 'tibia'
            ],
            'lab_terms': [
                'hemoglobin', 'hematocrit', 'glucose', 'creatinine', 'bun', 'sodium',
                'potassium', 'chloride', 'co2', 'anion gap', 'protein', 'albumin',
                'bilirubin', 'alkaline phosphatase', 'alt', 'ast', 'ldh', 'troponin'
            ],
            'units': [
                'mg/dl', 'mmol/l', 'g/dl', 'mg/l', 'mcg/ml', 'ng/ml', 'pg/ml',
                'iu/l', 'u/l', 'meq/l', 'mmhg', 'bpm', 'kg', 'lbs', 'cm', 'inches'
            ]
        }
    
    def _initialize_field_configs(self) -> Dict[FieldType, OCRConfig]:
        """Initialize field-specific OCR configurations."""
        configs = {}
        
        # Patient name - alpha characters + spaces + hyphens
        configs[FieldType.PATIENT_NAME] = OCRConfig(
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            whitelist='ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz -\''
        )
        
        # Dates - numbers, slashes, hyphens
        configs[FieldType.DATE] = OCRConfig(
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            whitelist='0123456789/-.'
        )
        
        # Medical Record Number - alphanumeric
        configs[FieldType.MRN] = OCRConfig(
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            psm=TesseractPSM.SINGLE_WORD,
            whitelist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
        )
        
        # Numeric fields - numbers only
        configs[FieldType.NUMERIC] = OCRConfig(
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            psm=TesseractPSM.SINGLE_WORD,
            whitelist='0123456789.-'
        )
        
        # Phone numbers - numbers, parentheses, hyphens
        configs[FieldType.PHONE] = OCRConfig(
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            whitelist='0123456789()- .'
        )
        
        # Medications - medical lexicon focused
        configs[FieldType.MEDICATION] = OCRConfig(
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            psm=TesseractPSM.SINGLE_TEXT_LINE,
            blacklist='!@#$%^&*()=+[]{}|;:"<>?'
        )
        
        # Free text - no restrictions
        configs[FieldType.FREE_TEXT] = OCRConfig(
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            psm=TesseractPSM.AUTO
        )
        
        # Signatures - sparse text mode
        configs[FieldType.SIGNATURE] = OCRConfig(
            oem=TesseractOEM.NEURAL_NETS_LSTM_ONLY,
            psm=TesseractPSM.SPARSE_TEXT
        )
        
        return configs
    
    def recognize_text(self, image: np.ndarray,
                      region_type: Optional[str] = None,
                      field_type: Optional[FieldType] = None,
                      custom_config: Optional[OCRConfig] = None,
                      document_profile: Optional[Any] = None) -> OCRResult:
        """
        Recognize text in image with medical optimizations and intelligent PSM selection.

        Args:
            image: Input image as numpy array
            region_type: Type of region for PSM routing (legacy fallback)
            field_type: Medical field type for specialized config
            custom_config: Custom OCR configuration
            document_profile: DocumentProfile for intelligent document-level PSM selection

        Returns:
            OCRResult with recognized text and metadata
        """
        import time
        start_time = time.time()
        
        try:
            # Determine configuration with intelligent PSM routing
            config = self._determine_config(region_type, field_type, custom_config, document_profile, image)
            
            # Prepare image
            processed_image = self._preprocess_for_ocr(image, field_type)
            
            # Convert to PIL Image
            if len(processed_image.shape) == 3:
                pil_image = Image.fromarray(cv2.cvtColor(processed_image, cv2.COLOR_BGR2RGB))
            else:
                pil_image = Image.fromarray(processed_image)
            
            # Build Tesseract configuration string
            tesseract_config = self._build_tesseract_config(config)
            
            # Perform OCR
            ocr_data = pytesseract.image_to_data(
                pil_image,
                output_type=pytesseract.Output.DICT,
                config=tesseract_config,
                lang=config.language
            )
            
            # Extract text and confidence
            text = pytesseract.image_to_string(
                pil_image,
                config=tesseract_config,
                lang=config.language
            ).strip()
            
            # Calculate confidence and bounding boxes
            word_confidences = [conf for conf in ocr_data['conf'] if conf > 0]
            confidence = np.mean(word_confidences) if word_confidences else 0.0
            
            # Extract word bounding boxes
            word_bboxes = []
            for i in range(len(ocr_data['text'])):
                if ocr_data['conf'][i] > 0:
                    x = ocr_data['left'][i]
                    y = ocr_data['top'][i]
                    w = ocr_data['width'][i]
                    h = ocr_data['height'][i]
                    word_bboxes.append((x, y, x + w, y + h))
            
            # Overall bounding box
            if word_bboxes:
                min_x = min(bbox[0] for bbox in word_bboxes)
                min_y = min(bbox[1] for bbox in word_bboxes)
                max_x = max(bbox[2] for bbox in word_bboxes)
                max_y = max(bbox[3] for bbox in word_bboxes)
                overall_bbox = (min_x, min_y, max_x, max_y)
            else:
                overall_bbox = (0, 0, image.shape[1], image.shape[0])
            
            # Post-process text
            processed_text = self._post_process_text(text, field_type)
            
            processing_time = time.time() - start_time
            
            return OCRResult(
                text=processed_text,
                confidence=confidence / 100.0,  # Convert to 0-1 scale
                word_confidences=[c/100.0 for c in word_confidences],
                bbox=overall_bbox,
                word_bboxes=word_bboxes,
                processing_time=processing_time,
                config_used=config,
                metadata={
                    'region_type': region_type,
                    'field_type': field_type.value if field_type else None,
                    'num_words': len(word_confidences),
                    'tesseract_version': str(pytesseract.get_tesseract_version())
                }
            )
            
        except Exception as e:
            self.logger.error(f"OCR recognition failed: {e}")
            processing_time = time.time() - start_time
            
            return OCRResult(
                text="",
                confidence=0.0,
                word_confidences=[],
                bbox=(0, 0, image.shape[1], image.shape[0]),
                word_bboxes=[],
                processing_time=processing_time,
                config_used=custom_config or OCRConfig(),
                metadata={'error': str(e)}
            )
    
    def _determine_config(self, region_type: Optional[str],
                         field_type: Optional[FieldType],
                         custom_config: Optional[OCRConfig],
                         document_profile: Optional[Any],
                         image: np.ndarray) -> OCRConfig:
        """
        Determine the best OCR configuration using intelligent PSM routing.

        Priority:
        1. Custom config (explicit override)
        2. Document profile + PSM router (intelligent document-level)
        3. Field type + region type (legacy fallback)
        """
        if custom_config:
            return custom_config

        # Use PSM router with document_profile for intelligent selection (NEW!)
        if document_profile is not None:
            try:
                config = self._determine_config_from_profile(
                    document_profile, image, region_type, field_type
                )
                if config:
                    self.logger.info(f"Using PSMRouter for intelligent PSM selection: PSM={config.psm.value}")
                    return config
            except Exception as e:
                self.logger.warning(f"PSMRouter failed, falling back to legacy routing: {e}")

        # Legacy path: Field type takes precedence
        if field_type and field_type in self.field_configs:
            config = self.field_configs[field_type]
        else:
            # Default configuration
            config = OCRConfig()

        # Apply region-specific PSM routing (legacy)
        if region_type and region_type in self.region_psm_routing:
            config.psm = self.region_psm_routing[region_type]
        elif region_type:
            config.psm = self.region_psm_routing['default']

        return config

    def _determine_config_from_profile(self, document_profile: Any,
                                      image: np.ndarray,
                                      region_type: Optional[str],
                                      field_type: Optional[FieldType]) -> Optional[OCRConfig]:
        """
        Use PSMRouter to determine optimal OCR configuration from document profile.

        This is the KEY integration point for CR-1 (PSM optimization gap).

        Args:
            document_profile: DocumentProfile with document characteristics
            image: Full document image for region analysis
            region_type: Optional region type hint
            field_type: Optional field type hint

        Returns:
            OCRConfig with optimal PSM mode, or None if routing fails
        """
        try:
            # Analyze the full image as a region (document-level routing)
            height, width = image.shape[:2] if len(image.shape) == 3 else image.shape[:2]
            bbox = (0, 0, width, height)

            # Build context from document_profile and hints
            context = {
                'document_type': self._map_document_type(document_profile),
                'region_hint': region_type
            }

            # Analyze region using PSMRouter
            region_analysis = self.psm_router.analyze_region(image, bbox, context)

            # Map document type from profile
            document_type = self._map_document_type_enum(document_profile)

            # Route to optimal PSM configuration
            optimal_config = self.psm_router.route_psm(
                region_analysis,
                document_type=document_type,
                field_type=field_type
            )

            self.logger.debug(
                f"PSMRouter selected: PSM={optimal_config.psm.value} ({optimal_config.psm.name}), "
                f"region_type={region_analysis.region_type.value}, "
                f"confidence={region_analysis.confidence:.3f}"
            )

            return optimal_config

        except Exception as e:
            self.logger.error(f"Failed to determine config from profile: {e}")
            return None

    def _map_document_type(self, document_profile: Any) -> str:
        """Extract document type string from profile for context."""
        if hasattr(document_profile, 'document_type'):
            return str(document_profile.document_type).lower()
        elif hasattr(document_profile, 'category'):
            return str(document_profile.category).lower()
        elif hasattr(document_profile, 'basic_info') and hasattr(document_profile.basic_info, 'document_type'):
            return str(document_profile.basic_info.document_type).lower()
        return 'unknown'

    def _map_document_type_enum(self, document_profile: Any) -> Optional[DocumentType]:
        """Map document profile type to PSMRouter DocumentType enum."""
        doc_type_str = self._map_document_type(document_profile)

        # Map common document types
        type_mapping = {
            'clinical': DocumentType.CLINICAL_NOTES,
            'lab': DocumentType.LAB_REPORT,
            'laboratory': DocumentType.LAB_REPORT,
            'prescription': DocumentType.PRESCRIPTION,
            'rx': DocumentType.PRESCRIPTION,
            'insurance': DocumentType.INSURANCE_FORM,
            'discharge': DocumentType.DISCHARGE_SUMMARY,
            'radiology': DocumentType.RADIOLOGY_REPORT,
            'pathology': DocumentType.PATHOLOGY_REPORT,
            'consent': DocumentType.CONSENT_FORM,
            'medication': DocumentType.MEDICATION_LIST,
            'registration': DocumentType.PATIENT_REGISTRATION
        }

        for key, doc_type in type_mapping.items():
            if key in doc_type_str:
                return doc_type

        return DocumentType.UNKNOWN

    def _preprocess_for_ocr(self, image: np.ndarray,
                           field_type: Optional[FieldType]) -> np.ndarray:
        """Apply field-specific preprocessing with memory optimization."""
        # Use memory-optimized image processing
        with MemoryOptimizedImageManager.create_image_copy(image) as processed:
            if field_type == FieldType.SIGNATURE:
                # Enhance signatures - increase contrast
                processed = cv2.convertScaleAbs(processed, alpha=1.5, beta=0)

            elif field_type == FieldType.DATE:
                # Enhance date fields - sharpen
                kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
                processed = cv2.filter2D(processed, -1, kernel)

            elif field_type == FieldType.NUMERIC:
                # Enhance numeric fields - reduce noise
                if len(processed.shape) == 3:
                    processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
                processed = cv2.medianBlur(processed, 3)

            elif field_type in [FieldType.MEDICATION, FieldType.DIAGNOSIS]:
                # Enhanced medical text preprocessing with adaptive binarization and morphological repair

                # Convert to grayscale if needed
                if len(processed.shape) == 3:
                    processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

                # Apply adaptive Gaussian thresholding for better text/background separation
                # This method works well for documents with uneven lighting
                binary = cv2.adaptiveThreshold(
                    processed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                    cv2.THRESH_BINARY, 11, 2
                )

                # Apply morphological operations for character repair
                # 1. Remove small noise particles
                noise_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, noise_kernel)

                # 2. Repair broken characters (common in prescriptions)
                repair_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                repaired = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, repair_kernel)

                # 3. Fill small gaps in characters (faded text)
                gap_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 3))
                filled = cv2.morphologyEx(repaired, cv2.MORPH_CLOSE, gap_kernel)

                # 4. Enhance thin strokes for better OCR (especially handwritten text)
                enhance_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
                processed = cv2.dilate(filled, enhance_kernel, iterations=1)

                # Final sharpening to enhance text edges
                sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
                processed = cv2.filter2D(processed, -1, sharpen_kernel)

            # Return a copy to ensure the processed image survives context manager exit
            return processed.copy()
    
    def _build_tesseract_config(self, config: OCRConfig) -> str:
        """Build Tesseract configuration string."""
        config_parts = []
        
        # OEM and PSM
        config_parts.append(f"--oem {config.oem.value}")
        config_parts.append(f"--psm {config.psm.value}")
        
        # DPI
        if config.dpi:
            config_parts.append(f"--dpi {config.dpi}")
        
        # Character whitelist/blacklist
        if config.whitelist:
            config_parts.append(f"-c tessedit_char_whitelist={config.whitelist}")
        
        if config.blacklist:
            config_parts.append(f"-c tessedit_char_blacklist={config.blacklist}")
        
        # Medical-specific configurations
        config_parts.extend([
            "-c preserve_interword_spaces=1",
            "-c user_defined_dpi=300",
            "-c textord_really_old_xheight=1"
        ])
        
        # Custom configurations
        for key, value in config.custom_config.items():
            config_parts.append(f"-c {key}={value}")
        
        return " ".join(config_parts)
    
    def _post_process_text(self, text: str, field_type: Optional[FieldType]) -> str:
        """Apply field-specific post-processing."""
        if not text:
            return text
        
        processed = text.strip()
        
        if field_type == FieldType.PATIENT_NAME:
            # Clean patient names
            processed = ' '.join(processed.split())  # Normalize whitespace
            processed = processed.title()  # Title case
            
        elif field_type == FieldType.DATE:
            # Standardize date format
            processed = self._standardize_date(processed)
            
        elif field_type == FieldType.MRN:
            # Clean MRN - remove spaces and special chars
            processed = ''.join(c for c in processed if c.isalnum())
            
        elif field_type == FieldType.PHONE:
            # Clean phone numbers
            processed = self._standardize_phone(processed)
            
        elif field_type == FieldType.NUMERIC:
            # Clean numeric values
            processed = self._clean_numeric(processed)
            
        elif field_type in [FieldType.MEDICATION, FieldType.DIAGNOSIS]:
            # Apply medical spell correction
            processed = self._apply_medical_correction(processed)
        
        return processed
    
    def _standardize_date(self, date_text: str) -> str:
        """Standardize date format."""
        import re
        
        # Common OCR errors in dates
        corrections = {
            'O': '0', 'I': '1', 'l': '1', 'S': '5', 'B': '8'
        }
        
        corrected = date_text
        for wrong, right in corrections.items():
            corrected = corrected.replace(wrong, right)
        
        # Try to match common date patterns
        patterns = [
            r'(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})',
            r'(\d{2,4})[/\-.](\d{1,2})[/\-.](\d{1,2})'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, corrected)
            if match:
                return match.group(0)
        
        return corrected
    
    def _standardize_phone(self, phone_text: str) -> str:
        """Standardize phone number format."""
        import re
        
        # Extract digits only
        digits = ''.join(c for c in phone_text if c.isdigit())
        
        if len(digits) == 10:
            return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
        elif len(digits) == 11 and digits[0] == '1':
            return f"1-({digits[1:4]}) {digits[4:7]}-{digits[7:]}"
        
        return phone_text
    
    def _clean_numeric(self, numeric_text: str) -> str:
        """Clean numeric values."""
        import re
        
        # Common OCR errors in numbers
        corrections = {
            'O': '0', 'I': '1', 'l': '1', 'S': '5', 'B': '8', 'G': '6'
        }
        
        corrected = numeric_text
        for wrong, right in corrections.items():
            corrected = corrected.replace(wrong, right)
        
        # Extract numeric pattern
        match = re.search(r'[\d.-]+', corrected)
        return match.group(0) if match else corrected
    
    def _apply_medical_correction(self, text: str) -> str:
        """Apply medical vocabulary spell correction."""
        words = text.lower().split()
        corrected_words = []
        
        for word in words:
            # Check against medical lexicon
            best_match = word
            best_score = 0
            
            for category, vocab in self.medical_lexicon.items():
                for medical_term in vocab:
                    similarity = self._calculate_similarity(word, medical_term)
                    if similarity > best_score and similarity > 0.7:
                        best_match = medical_term
                        best_score = similarity
            
            corrected_words.append(best_match)
        
        return ' '.join(corrected_words)
    
    def _calculate_similarity(self, word1: str, word2: str) -> float:
        """Calculate string similarity using Levenshtein distance."""
        def levenshtein_distance(s1, s2):
            if len(s1) < len(s2):
                return levenshtein_distance(s2, s1)
            
            if len(s2) == 0:
                return len(s1)
            
            previous_row = list(range(len(s2) + 1))
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row
            
            return previous_row[-1]
        
        max_len = max(len(word1), len(word2))
        if max_len == 0:
            return 1.0
        
        distance = levenshtein_distance(word1.lower(), word2.lower())
        return 1.0 - (distance / max_len)
    
    def recognize_batch(self, images: List[np.ndarray],
                       region_types: Optional[List[str]] = None,
                       field_types: Optional[List[FieldType]] = None) -> List[OCRResult]:
        """
        Recognize text in multiple images with memory optimization.

        Args:
            images: List of input images
            region_types: List of region types (optional)
            field_types: List of field types (optional)

        Returns:
            List of OCRResult objects
        """
        results = []

        for i, image in enumerate(images):
            region_type = region_types[i] if region_types and i < len(region_types) else None
            field_type = field_types[i] if field_types and i < len(field_types) else None

            # Process each image with automatic memory cleanup
            result = self.recognize_text(image, region_type, field_type)
            results.append(result)

            # Force garbage collection after each image to prevent memory buildup
            import gc
            gc.collect()

        return results

def test_tesseract_engine():
    """Test function for Tesseract engine."""
    # Create a test image with text
    test_image = np.zeros((100, 400, 3), dtype=np.uint8)
    test_image.fill(255)  # White background
    
    # Add test text
    cv2.putText(test_image, "Patient: John Doe", (10, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(test_image, "DOB: 01/15/1980", (10, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    cv2.putText(test_image, "MRN: ABC123456", (10, 90), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
    
    # Initialize engine
    engine = TesseractEngine()
    
    # Test different field types
    print("Testing Tesseract Engine:")
    
    # Test patient name
    result = engine.recognize_text(test_image, field_type=FieldType.PATIENT_NAME)
    print(f"Patient Name: '{result.text}' (confidence: {result.confidence:.3f})")
    
    # Test date
    result = engine.recognize_text(test_image, field_type=FieldType.DATE)
    print(f"Date: '{result.text}' (confidence: {result.confidence:.3f})")
    
    # Test MRN
    result = engine.recognize_text(test_image, field_type=FieldType.MRN)
    print(f"MRN: '{result.text}' (confidence: {result.confidence:.3f})")
    
    # Test free text
    result = engine.recognize_text(test_image, field_type=FieldType.FREE_TEXT)
    print(f"Free Text: '{result.text}' (confidence: {result.confidence:.3f})")
    print(f"Processing time: {result.processing_time:.3f}s")
    
    return result

if __name__ == "__main__":
    test_tesseract_engine()