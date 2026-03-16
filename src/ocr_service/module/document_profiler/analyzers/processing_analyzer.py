"""
Processing Recommendations Analysis Component
Generates OCR processing recommendations based on document characteristics
"""

import cv2
import numpy as np
from typing import Optional, List, Dict, Any
from .base_analyzer import BaseAnalyzer
from ...profile_models import ProcessingRecommendations, QualityLevel, DocumentType, LayoutType


class ProcessingAnalyzer(BaseAnalyzer):
    """Generates OCR processing recommendations based on document analysis"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self.engine_rules = self._initialize_engine_rules()
        self.preprocessing_rules = self._initialize_preprocessing_rules()
    
    def analyze(self, image_path: str, image: Optional[np.ndarray] = None, 
               document_profile: Optional[Dict[str, Any]] = None) -> ProcessingRecommendations:
        """Generate OCR processing recommendations"""
        self.start_timing()
        
        if image is None:
            image = self.load_image(image_path)
            
        gray = self.convert_to_grayscale(image)
        
        # Use provided profile data or analyze directly
        quality_level = self._get_quality_level(document_profile, gray)
        document_type = self._get_document_type(document_profile, gray)
        layout_type = self._get_layout_type(document_profile, gray)
        
        # Generate engine recommendations
        primary_engine, secondary_engine, tertiary_engine = self._recommend_engines(
            quality_level, document_type, layout_type
        )
        
        # Generate preprocessing recommendations
        preprocessing_requirements = self._recommend_preprocessing(
            gray, quality_level, document_type, layout_type
        )
        
        # Estimate processing time
        estimated_processing_time = self._estimate_processing_time(
            gray, preprocessing_requirements, primary_engine
        )
        
        # Determine confidence threshold
        confidence_threshold = self._recommend_confidence_threshold(
            quality_level, document_type
        )
        
        # Suggest PSM mode
        suggested_psm_mode = self._suggest_psm_mode(layout_type, document_type)
        
        # Generate language codes
        language_codes = self._generate_language_codes(document_profile)
        
        return ProcessingRecommendations(
            recommended_primary_engine=primary_engine,
            recommended_secondary_engine=secondary_engine,
            recommended_tertiary_engine=tertiary_engine,
            preprocessing_requirements=preprocessing_requirements,
            estimated_processing_time=estimated_processing_time,
            confidence_threshold=confidence_threshold,
            suggested_psm_mode=suggested_psm_mode,
            language_codes=language_codes,
            analysis_time=self.get_analysis_time()
        )
    
    def _initialize_engine_rules(self) -> Dict[str, Dict[str, Any]]:
        """Initialize OCR engine selection rules"""
        return {
            "tesseract": {
                "strengths": ["printed_text", "structured_documents", "high_quality"],
                "weaknesses": ["handwriting", "poor_quality", "complex_layouts"],
                "quality_preference": ["good", "excellent"],
                "document_preference": ["prescription", "lab_report", "form"]
            },
            "easyocr": {
                "strengths": ["handwriting", "curved_text", "multiple_languages"],
                "weaknesses": ["very_poor_quality", "small_text"],
                "quality_preference": ["fair", "good", "excellent"],
                "document_preference": ["prescription", "discharge_summary"]
            },
            # PaddleOCR inactive — kept for future use
            # "paddleocr": {
            #     "strengths": ["complex_layouts", "tables", "mixed_content"],
            #     "weaknesses": ["very_small_text", "poor_quality"],
            #     "quality_preference": ["good", "excellent"],
            #     "document_preference": ["lab_report", "form", "discharge_summary"]
            # },
            "surya": {
                "strengths": ["handwriting", "poor_quality", "cursive_text"],
                "weaknesses": ["printed_text", "processing_speed"],
                "quality_preference": ["poor", "fair"],
                "document_preference": ["prescription", "discharge_summary"]
            }
        }
    
    def _initialize_preprocessing_rules(self) -> Dict[str, List[str]]:
        """Initialize preprocessing recommendation rules"""
        return {
            "poor_quality": [
                "noise_reduction", "contrast_enhancement", "sharpening",
                "dpi_normalization", "adaptive_binarization"
            ],
            "fair_quality": [
                "deskewing", "contrast_enhancement", "adaptive_binarization"
            ],
            "good_quality": [
                "deskewing", "basic_enhancement"
            ],
            "excellent_quality": [
                "deskewing"
            ],
            "handwritten_content": [
                "noise_reduction", "morphological_operations", "adaptive_threshold"
            ],
            "table_dominant": [
                "line_removal", "cell_segmentation", "table_structure_analysis"
            ],
            "structured_form": [
                "line_removal", "checkbox_detection", "field_segmentation"
            ]
        }
    
    def _get_quality_level(self, document_profile: Optional[Dict], gray: np.ndarray) -> str:
        """Get quality level from profile or estimate"""
        if document_profile and "quality" in document_profile:
            return document_profile["quality"].get("quality_level", "fair")
        
        # Simple quality estimation
        sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
        if sharpness > 500:
            return "excellent"
        elif sharpness > 200:
            return "good"
        elif sharpness > 50:
            return "fair"
        else:
            return "poor"
    
    def _get_document_type(self, document_profile: Optional[Dict], gray: np.ndarray) -> str:
        """Get document type from profile or estimate"""
        if document_profile and "content" in document_profile:
            return document_profile["content"].get("document_type", "unknown")
        
        # Simple document type estimation
        height, width = gray.shape
        aspect_ratio = height / width
        
        if aspect_ratio > 1.3:
            return "prescription"
        else:
            return "lab_report"
    
    def _get_layout_type(self, document_profile: Optional[Dict], gray: np.ndarray) -> str:
        """Get layout type from profile or estimate"""
        if document_profile and "content" in document_profile:
            return document_profile["content"].get("layout_type", "mixed_layout")
        
        # Simple layout estimation based on line detection
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        
        line_pixels = np.sum(horizontal_lines == 255)
        total_pixels = binary.size
        line_ratio = line_pixels / total_pixels
        
        if line_ratio > 0.02:
            return "table_dominant"
        else:
            return "free_text"
    
    def _recommend_engines(self, quality_level: str, document_type: str, layout_type: str) -> tuple:
        """Recommend OCR engines based on document characteristics"""
        engine_scores = {}
        
        # Score engines based on quality preference
        for engine, rules in self.engine_rules.items():
            score = 0
            
            # Quality preference
            if quality_level in rules.get("quality_preference", []):
                score += 3
            
            # Document type preference
            if document_type in rules.get("document_preference", []):
                score += 2
            
            # Layout type considerations
            # PaddleOCR inactive — kept for future use
            # if layout_type == "table_dominant" and engine == "paddleocr":
            #     score += 2
            if layout_type == "handwritten_notes" and engine in ["easyocr", "surya"]:
                score += 2
            elif layout_type == "structured_form" and engine == "tesseract":
                score += 1
            
            engine_scores[engine] = score
        
        # Sort engines by score
        sorted_engines = sorted(engine_scores.items(), key=lambda x: x[1], reverse=True)
        
        # Return top 3 engines
        primary = sorted_engines[0][0] if len(sorted_engines) > 0 else "tesseract"
        secondary = sorted_engines[1][0] if len(sorted_engines) > 1 else "easyocr"
        # PaddleOCR inactive — kept for future use
        # tertiary = sorted_engines[2][0] if len(sorted_engines) > 2 else "paddleocr"
        tertiary = sorted_engines[2][0] if len(sorted_engines) > 2 else "surya"
        
        return primary, secondary, tertiary
    
    def _recommend_preprocessing(self, gray: np.ndarray, quality_level: str, 
                               document_type: str, layout_type: str) -> List[str]:
        """Recommend preprocessing steps"""
        preprocessing_steps = []
        
        # Base recommendations by quality
        preprocessing_steps.extend(self.preprocessing_rules.get(quality_level, []))
        
        # Layout-specific recommendations
        if layout_type in self.preprocessing_rules:
            preprocessing_steps.extend(self.preprocessing_rules[layout_type])
        
        # Document-specific recommendations
        if document_type == "prescription":
            preprocessing_steps.extend(["background_removal", "text_enhancement"])
        elif document_type == "lab_report":
            preprocessing_steps.extend(["table_detection", "cell_extraction"])
        elif document_type == "discharge_summary":
            preprocessing_steps.extend(["section_detection", "paragraph_segmentation"])
        
        # Check for specific image characteristics
        if self._has_skew(gray):
            if "deskewing" not in preprocessing_steps:
                preprocessing_steps.append("deskewing")
        
        if self._has_noise(gray):
            if "noise_reduction" not in preprocessing_steps:
                preprocessing_steps.append("noise_reduction")
        
        if self._is_low_contrast(gray):
            if "contrast_enhancement" not in preprocessing_steps:
                preprocessing_steps.append("contrast_enhancement")
        
        # Remove duplicates and return
        return list(set(preprocessing_steps))
    
    def _has_skew(self, gray: np.ndarray) -> bool:
        """Check if image has significant skew"""
        # Simple skew detection using horizontal projection
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Calculate horizontal projection variance for different angles
        max_variance = 0
        for angle in range(-5, 6):
            if angle == 0:
                h_projection = np.sum(binary, axis=1)
            else:
                center = (gray.shape[1] // 2, gray.shape[0] // 2)
                rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
                rotated = cv2.warpAffine(binary, rotation_matrix, gray.shape[::-1])
                h_projection = np.sum(rotated, axis=1)
            
            variance = np.var(h_projection)
            max_variance = max(max_variance, variance)
        
        # Compare with original variance
        original_variance = np.var(np.sum(binary, axis=1))
        
        return max_variance > original_variance * 1.1
    
    def _has_noise(self, gray: np.ndarray) -> bool:
        """Check if image has significant noise"""
        # Calculate noise using Laplacian variance
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        noise_variance = laplacian.var()
        
        # Threshold for significant noise
        return noise_variance > 100
    
    def _is_low_contrast(self, gray: np.ndarray) -> bool:
        """Check if image has low contrast"""
        # Calculate RMS contrast
        mean_intensity = np.mean(gray)
        rms_contrast = np.sqrt(np.mean((gray - mean_intensity) ** 2))
        
        # Threshold for low contrast
        return rms_contrast < 30
    
    def _estimate_processing_time(self, gray: np.ndarray, preprocessing_steps: List[str], 
                                primary_engine: str) -> float:
        """Estimate total processing time"""
        height, width = gray.shape
        pixel_count = height * width
        
        # Base processing time (seconds per megapixel)
        base_times = {
            "tesseract": 2.0,
            "easyocr": 5.0,
            # PaddleOCR inactive — kept for future use
            # "paddleocr": 4.0,
            "surya": 15.0
        }
        
        # Preprocessing time estimates (seconds per megapixel)
        preprocessing_times = {
            "noise_reduction": 0.5,
            "contrast_enhancement": 0.3,
            "deskewing": 0.8,
            "sharpening": 0.4,
            "adaptive_binarization": 0.6,
            "line_removal": 1.0,
            "table_detection": 2.0,
            "background_removal": 0.7
        }
        
        # Calculate base OCR time
        megapixels = pixel_count / 1000000
        base_time = base_times.get(primary_engine, 3.0) * megapixels
        
        # Add preprocessing time
        preprocessing_time = sum(
            preprocessing_times.get(step, 0.5) for step in preprocessing_steps
        ) * megapixels
        
        # Add buffer for overhead
        total_time = (base_time + preprocessing_time) * 1.2
        
        return round(total_time, 2)
    
    def _recommend_confidence_threshold(self, quality_level: str, document_type: str) -> float:
        """Recommend confidence threshold based on quality and type"""
        base_thresholds = {
            "poor": 0.5,
            "fair": 0.6,
            "good": 0.7,
            "excellent": 0.8
        }
        
        base_threshold = base_thresholds.get(quality_level, 0.7)
        
        # Adjust for document type
        if document_type == "prescription":
            # Prescriptions need higher confidence due to medical importance
            base_threshold += 0.1
        elif document_type == "lab_report":
            # Lab reports also need high accuracy
            base_threshold += 0.05
        
        return min(base_threshold, 0.9)  # Cap at 0.9
    
    def _suggest_psm_mode(self, layout_type: str, document_type: str) -> int:
        """Suggest Tesseract PSM mode based on layout"""
        # PSM mode mapping
        psm_modes = {
            "free_text": 6,           # Uniform block of text
            "structured_form": 4,     # Single column of text
            "table_dominant": 6,      # Uniform block
            "mixed_layout": 3,        # Fully automatic page segmentation
            "handwritten_notes": 8    # Single word
        }
        
        # Document type adjustments
        if document_type == "prescription":
            return 4  # Single column is typical for prescriptions
        elif document_type == "lab_report":
            return 6  # Uniform blocks for lab values
        
        return psm_modes.get(layout_type, 6)  # Default to 6
    
    def _generate_language_codes(self, document_profile: Optional[Dict]) -> List[str]:
        """Generate language codes for OCR"""
        if document_profile and "language" in document_profile:
            language_profile = document_profile["language"]
            primary_lang = language_profile.get("primary_language", "english")
            secondary_langs = language_profile.get("secondary_languages", [])
        else:
            primary_lang = "english"
            secondary_langs = []
        
        # Map language names to Tesseract codes
        language_mapping = {
            "english": "eng",
            "hindi": "hin",
            "arabic": "ara",
            "spanish": "spa",
            "french": "fra",
            "german": "deu",
            "chinese": "chi_sim",
            "japanese": "jpn",
            "korean": "kor"
        }
        
        codes = []
        
        # Add primary language
        if primary_lang in language_mapping:
            codes.append(language_mapping[primary_lang])
        else:
            codes.append("eng")  # Default to English
        
        # Add secondary languages
        for lang in secondary_langs:
            if lang in language_mapping and language_mapping[lang] not in codes:
                codes.append(language_mapping[lang])
        
        return codes