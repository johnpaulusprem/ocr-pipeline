"""
Language and Script Analysis Component
Detects languages, scripts, and text direction
"""

import cv2
import numpy as np
from typing import Optional, List, Dict
from .base_analyzer import BaseAnalyzer
from ...profile_models import LanguageProfile


class LanguageAnalyzer(BaseAnalyzer):
    """Analyzes document language and script characteristics"""
    
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.script_patterns = self._initialize_script_patterns()
    
    def analyze(self, image_path: str, image: Optional[np.ndarray] = None) -> LanguageProfile:
        """Analyze language and script characteristics"""
        self.start_timing()
        
        if image is None:
            image = self.load_image(image_path)
            
        gray = self.convert_to_grayscale(image)
        
        # Detect scripts
        detected_scripts = self._detect_scripts(gray)
        script_confidence = self._calculate_script_confidence(gray, detected_scripts)
        
        # Determine primary language
        primary_language = self._determine_primary_language(detected_scripts, script_confidence)
        
        # Detect secondary languages
        secondary_languages = self._detect_secondary_languages(detected_scripts, primary_language)
        
        # Determine language complexity
        language_complexity = "multi" if len(detected_scripts) > 1 else "single"
        
        # Detect text direction
        text_direction = self._detect_text_direction(gray, detected_scripts)
        
        return LanguageProfile(
            detected_scripts=detected_scripts,
            language_complexity=language_complexity,
            script_confidence=script_confidence,
            primary_language=primary_language,
            secondary_languages=secondary_languages,
            text_direction=text_direction,
            analysis_time=self.get_analysis_time()
        )
    
    def _initialize_script_patterns(self) -> Dict[str, Dict]:
        """Initialize script detection patterns"""
        return {
            "latin": {
                "char_height_ratio": (0.4, 0.8),  # Typical height ratios
                "aspect_ratio": (0.3, 1.5),       # Character aspect ratios
                "spacing_factor": 0.2              # Inter-character spacing
            },
            "devanagari": {
                "char_height_ratio": (0.6, 0.9),
                "aspect_ratio": (0.4, 1.2),
                "spacing_factor": 0.15,
                "has_horizontal_line": True        # Characteristic horizontal line
            },
            "arabic": {
                "char_height_ratio": (0.3, 0.7),
                "aspect_ratio": (0.5, 2.0),       # Often wider characters
                "spacing_factor": 0.1,
                "has_diacritics": True
            }
        }
    
    def _detect_scripts(self, gray: np.ndarray) -> List[str]:
        """Detect scripts present in the document"""
        detected_scripts = []
        
        # Get text regions for analysis
        text_regions = self._get_text_regions(gray)
        
        if not text_regions:
            return ["latin"]  # Default assumption
        
        # Analyze each text region  
        script_votes = {"latin": 0}  # Only detect Latin script for now
        
        for x, y, w, h in text_regions:
            text_roi = gray[y:y+h, x:x+w]
            region_script = self._classify_text_region_script(text_roi)
            if region_script:
                script_votes[region_script] += 1
        
        # Determine detected scripts (those with significant presence)
        total_regions = len(text_regions)
        threshold = max(1, total_regions * 0.1)  # At least 10% presence
        
        for script, count in script_votes.items():
            if count >= threshold:
                detected_scripts.append(script)
        
        return detected_scripts if detected_scripts else ["latin"]
    
    def _classify_text_region_script(self, text_roi: np.ndarray) -> str:
        """Classify script of a text region - simplified to only return latin"""
        return "latin"  # Simplified for now - only support Latin script
    
    def _analyze_character_statistics(self, text_roi: np.ndarray) -> Dict:
        """Analyze statistical characteristics of characters in region"""
        # Binarize the text region
        _, binary = cv2.threshold(text_roi, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find character contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {"avg_height_ratio": 0.5, "avg_aspect_ratio": 0.7, "has_horizontal_lines": False}
        
        # Calculate character statistics
        heights = []
        aspect_ratios = []
        widths = []
        
        roi_height = text_roi.shape[0]
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w > 3 and h > 3:  # Filter noise
                heights.append(h)
                aspect_ratios.append(w / h if h > 0 else 1)
                widths.append(w)
        
        if not heights:
            return {"avg_height_ratio": 0.5, "avg_aspect_ratio": 0.7, "has_horizontal_lines": False}
        
        # Calculate statistics
        avg_height_ratio = np.mean(heights) / roi_height if roi_height > 0 else 0.5
        avg_aspect_ratio = np.mean(aspect_ratios)
        
        # Check for horizontal lines (Devanagari characteristic)
        has_horizontal_lines = self._has_horizontal_lines(binary)
        
        return {
            "avg_height_ratio": avg_height_ratio,
            "avg_aspect_ratio": avg_aspect_ratio,
            "has_horizontal_lines": has_horizontal_lines
        }
    
    def _has_horizontal_lines(self, binary: np.ndarray) -> bool:
        """Check for prominent horizontal lines in text"""
        # Look for horizontal lines using morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (binary.shape[1] // 4, 1))
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # Count horizontal line pixels
        line_pixels = np.sum(horizontal_lines == 255)
        total_text_pixels = np.sum(binary == 255)
        
        if total_text_pixels == 0:
            return False
        
        line_ratio = line_pixels / total_text_pixels
        return line_ratio > 0.05  # Significant horizontal line presence
    
    def _calculate_script_match_score(self, char_stats: Dict, patterns: Dict) -> float:
        """Calculate how well character statistics match script patterns"""
        score = 0.0
        
        # Height ratio score
        height_ratio = char_stats["avg_height_ratio"]
        min_h, max_h = patterns["char_height_ratio"]
        if min_h <= height_ratio <= max_h:
            score += 0.4
        else:
            # Penalize based on distance from range
            distance = min(abs(height_ratio - min_h), abs(height_ratio - max_h))
            score += max(0, 0.4 - distance)
        
        # Aspect ratio score
        aspect_ratio = char_stats["avg_aspect_ratio"]
        min_a, max_a = patterns["aspect_ratio"]
        if min_a <= aspect_ratio <= max_a:
            score += 0.4
        else:
            distance = min(abs(aspect_ratio - min_a), abs(aspect_ratio - max_a))
            score += max(0, 0.4 - distance)
        
        # Special characteristics
        if patterns.get("has_horizontal_line", False):
            if char_stats["has_horizontal_lines"]:
                score += 0.2
        else:
            score += 0.2  # Base score for non-Devanagari scripts
        
        return score
    
    def _calculate_script_confidence(self, gray: np.ndarray, detected_scripts: List[str]) -> Dict[str, float]:
        """Calculate confidence scores for detected scripts"""
        text_regions = self._get_text_regions(gray)
        script_confidence = {}
        
        for script in detected_scripts:
            matching_regions = 0
            total_score = 0.0
            
            for x, y, w, h in text_regions:
                text_roi = gray[y:y+h, x:x+w]
                char_stats = self._analyze_character_statistics(text_roi)
                score = self._calculate_script_match_score(char_stats, self.script_patterns.get(script, {}))
                
                if score > 0.5:  # Reasonable match
                    matching_regions += 1
                    total_score += score
            
            if matching_regions > 0:
                confidence = (total_score / matching_regions) * (matching_regions / len(text_regions))
                script_confidence[script] = min(confidence, 1.0)
            else:
                script_confidence[script] = 0.1  # Minimum confidence
        
        return script_confidence
    
    def _determine_primary_language(self, detected_scripts: List[str], script_confidence: Dict[str, float]) -> str:
        """Determine primary language based on detected scripts"""
        if not detected_scripts:
            return "english"
        
        # Script to language mapping
        script_to_language = {
            "latin": "english",
            "devanagari": "hindi",
            "arabic": "arabic"
        }
        
        # Find script with highest confidence
        primary_script = max(detected_scripts, key=lambda s: script_confidence.get(s, 0))
        
        return script_to_language.get(primary_script, "english")
    
    def _detect_secondary_languages(self, detected_scripts: List[str], primary_language: str) -> List[str]:
        """Detect secondary languages present in the document"""
        script_to_language = {
            "latin": "english",
            "devanagari": "hindi",
            "arabic": "arabic"
        }
        
        secondary_languages = []
        for script in detected_scripts:
            language = script_to_language.get(script, "unknown")
            if language != primary_language and language != "unknown":
                secondary_languages.append(language)
        
        return secondary_languages
    
    def _detect_text_direction(self, gray: np.ndarray, detected_scripts: List[str]) -> str:
        """Detect text reading direction"""
        # Arabic script is RTL, others are typically LTR
        if "arabic" in detected_scripts:
            return "rtl"
        return "ltr"
    
    def _get_text_regions(self, gray: np.ndarray) -> List[tuple]:
        """Get text region bounding boxes"""
        # Binarize image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find connected components
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        text_regions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter by size to get reasonable text regions
            if w > 10 and h > 5 and w < gray.shape[1] * 0.8:
                text_regions.append((x, y, w, h))
        
        return text_regions