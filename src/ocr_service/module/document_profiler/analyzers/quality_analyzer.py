"""
Image Quality Analysis Component
Analyzes DPI, noise, contrast, sharpness, and processability
"""

import cv2
import numpy as np
from typing import Optional
from .base_analyzer import BaseAnalyzer
from ...profile_models import QualityMetrics, QualityLevel


class QualityAnalyzer(BaseAnalyzer):
    """Analyzes image quality metrics for OCR optimization"""
    
    def analyze(self, image_path: str, image: Optional[np.ndarray] = None) -> QualityMetrics:
        """Analyze image quality and return metrics"""
        self.start_timing()
        
        if image is None:
            image = self.load_image(image_path)
            
        gray = self.convert_to_grayscale(image)
        
        # Calculate quality metrics
        dpi_estimate = self._estimate_dpi(gray)
        noise_level = self._calculate_noise_level(gray)
        contrast_ratio = self._calculate_contrast(gray)
        sharpness_score = self._calculate_sharpness(gray)
        brightness_level = self._calculate_brightness(gray)
        
        # Calculate overall quality score
        quality_score = self._calculate_quality_score(
            dpi_estimate, noise_level, contrast_ratio, sharpness_score, brightness_level
        )
        
        # Determine quality level
        quality_level = self._classify_quality_level(quality_score)
        
        # Determine if processable
        is_processable = quality_score >= 30.0  # Minimum threshold
        
        return QualityMetrics(
            quality_score=quality_score,
            quality_level=quality_level,
            dpi_estimate=dpi_estimate,
            noise_level=noise_level,
            contrast_ratio=contrast_ratio,
            sharpness_score=sharpness_score,
            brightness_level=brightness_level,
            is_processable=is_processable,
            analysis_time=self.get_analysis_time()
        )
    
    def _estimate_dpi(self, gray: np.ndarray) -> int:
        """Estimate DPI based on text characteristics"""
        # Find connected components for text analysis
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return 150  # Default assumption
            
        # Calculate average text height (x-height estimation)
        heights = []
        for contour in contours:
            _, _, _, h = cv2.boundingRect(contour)
            if 5 < h < gray.shape[0] // 10:  # Filter reasonable text heights
                heights.append(h)
        
        if not heights:
            return 150
            
        avg_height = np.mean(heights)
        
        # Estimate DPI based on average character height
        # Typical x-height is ~2-4mm, which is ~6-12 pixels at 150 DPI
        if avg_height < 8:
            return 75   # Low resolution
        elif avg_height < 15:
            return 150  # Standard resolution
        elif avg_height < 25:
            return 300  # High resolution
        else:
            return 600  # Very high resolution
    
    def _calculate_noise_level(self, gray: np.ndarray) -> float:
        """Calculate noise level using Laplacian variance"""
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        noise_variance = laplacian.var()
        
        # Normalize to 0-1 range (higher = more noise)
        normalized_noise = min(noise_variance / 1000.0, 1.0)
        return normalized_noise
    
    def _calculate_contrast(self, gray: np.ndarray) -> float:
        """Calculate contrast ratio using RMS method"""
        mean_intensity = np.mean(gray)
        rms_contrast = np.sqrt(np.mean((gray - mean_intensity) ** 2))
        
        # Normalize to 0-1 range
        normalized_contrast = min(rms_contrast / 127.5, 1.0)
        return normalized_contrast
    
    def _calculate_sharpness(self, gray: np.ndarray) -> float:
        """Calculate sharpness using Sobel gradient magnitude"""
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        gradient_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
        sharpness = np.mean(gradient_magnitude)
        
        # Normalize to 0-1 range
        normalized_sharpness = min(sharpness / 50.0, 1.0)
        return normalized_sharpness
    
    def _calculate_brightness(self, gray: np.ndarray) -> float:
        """Calculate average brightness level"""
        brightness = np.mean(gray) / 255.0
        return brightness
    
    def _calculate_quality_score(self, dpi: int, noise: float, contrast: float, 
                                sharpness: float, brightness: float) -> float:
        """Calculate overall quality score (0-100)"""
        # DPI score (0-30 points)
        if dpi >= 200:
            dpi_score = 30
        elif dpi >= 150:
            dpi_score = 25
        elif dpi >= 100:
            dpi_score = 20
        else:
            dpi_score = 10
        
        # Noise score (0-20 points, lower noise = higher score)
        noise_score = max(0, 20 - (noise * 20))
        
        # Contrast score (0-20 points)
        contrast_score = contrast * 20
        
        # Sharpness score (0-20 points)
        sharpness_score = sharpness * 20
        
        # Brightness score (0-10 points, optimal range 0.3-0.7)
        if 0.3 <= brightness <= 0.7:
            brightness_score = 10
        else:
            brightness_distance = min(abs(brightness - 0.3), abs(brightness - 0.7))
            brightness_score = max(0, 10 - (brightness_distance * 20))
        
        total_score = dpi_score + noise_score + contrast_score + sharpness_score + brightness_score
        return min(total_score, 100.0)
    
    def _classify_quality_level(self, quality_score: float) -> QualityLevel:
        """Classify quality level based on score"""
        if quality_score >= 90:
            return QualityLevel.EXCELLENT
        elif quality_score >= 70:
            return QualityLevel.GOOD
        elif quality_score >= 50:
            return QualityLevel.FAIR
        else:
            return QualityLevel.POOR