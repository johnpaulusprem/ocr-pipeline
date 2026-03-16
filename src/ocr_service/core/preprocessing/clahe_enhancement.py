"""
CLAHE Enhancement Module for Healthcare OCR
Provides Contrast Limited Adaptive Histogram Equalization with shadow/gradient removal
for medical documents with varying contrast conditions.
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

from ..exceptions import ImageProcessingError, ValidationError
from ..types import ProcessingResult

# Configure logging
logger = logging.getLogger(__name__)

class ContrastIssue(Enum):
    LOW_CONTRAST = "low_contrast"
    HIGH_CONTRAST = "high_contrast"
    UNEVEN_CONTRAST = "uneven_contrast"
    SHADOWS = "shadows"
    HIGHLIGHTS = "highlights"
    GRADIENTS = "gradients"
    MIXED = "mixed"
    NONE = "none"

class CLAHEMethod(Enum):
    STANDARD = "standard"
    ADAPTIVE_GRID = "adaptive_grid"
    MULTI_SCALE = "multi_scale"
    COLOR_PRESERVING = "color_preserving"
    SHADOW_ENHANCED = "shadow_enhanced"
    COMBINED = "combined"

@dataclass
class ContrastAnalysis:
    """Results of contrast analysis"""
    issue_detected: bool
    contrast_level: float  # Overall contrast measure
    local_contrast_variation: float  # Variation in local contrast
    shadow_ratio: float  # Proportion of shadow pixels
    highlight_ratio: float  # Proportion of highlight pixels
    dominant_issue: ContrastIssue
    confidence: float
    recommended_method: CLAHEMethod
    analysis_details: Dict[str, Any]

@dataclass
class CLAHEResult:
    """Results of CLAHE enhancement processing"""
    method_used: CLAHEMethod
    enhancement_applied: bool
    contrast_improvement: float  # Improvement in overall contrast
    local_contrast_improvement: float  # Improvement in local contrast
    shadow_detail_enhancement: float  # Enhancement in shadow regions
    processing_time: float
    parameters_used: Dict[str, Any]
    confidence: float

class CLAHEEnhancer:
    """
    Advanced CLAHE enhancement processor for healthcare documents.
    Implements multiple adaptive contrast enhancement techniques with shadow/gradient removal.
    """

    def __init__(self):
        """Initialize the CLAHE enhancer"""
        self.logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        
        # CLAHE parameters for different strengths
        self.clahe_params = {
            'light': {'clip_limit': 2.0, 'tile_grid_size': (8, 8)},
            'medium': {'clip_limit': 3.0, 'tile_grid_size': (8, 8)},
            'strong': {'clip_limit': 4.0, 'tile_grid_size': (8, 8)}
        }
        
        # Adaptive grid parameters
        self.adaptive_grid_params = {
            'light': {'min_grid': (4, 4), 'max_grid': (8, 8)},
            'medium': {'min_grid': (6, 6), 'max_grid': (12, 12)},
            'strong': {'min_grid': (8, 8), 'max_grid': (16, 16)}
        }
        
        # Multi-scale parameters
        self.multi_scale_params = {
            'scales': [8, 16, 32],
            'weights': [0.5, 0.3, 0.2]
        }

    def analyze_contrast(self, image: Union[np.ndarray, Image.Image]) -> ContrastAnalysis:
        """
        Analyze image for contrast characteristics
        
        Args:
            image: Input image to analyze
            
        Returns:
            ContrastAnalysis: Comprehensive contrast analysis results
            
        Raises:
            ImageProcessingError: If contrast analysis fails
        """
        try:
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
                
            # Calculate contrast metrics
            contrast_metrics = self._calculate_contrast_metrics(gray)
            
            # Detect contrast issues
            detected_issues = self._detect_contrast_issues(gray, contrast_metrics)
            
            # Determine dominant issue
            dominant_issue = self._get_dominant_contrast_issue(detected_issues, contrast_metrics)
            
            # Calculate confidence
            confidence = self._calculate_contrast_confidence(contrast_metrics)
            
            # Recommend CLAHE method
            recommended_method = self._recommend_clahe_method(
                dominant_issue, contrast_metrics
            )
            
            analysis_result = ContrastAnalysis(
                issue_detected=len(detected_issues) > 0 and ContrastIssue.NONE not in detected_issues,
                contrast_level=contrast_metrics['global_contrast'],
                local_contrast_variation=contrast_metrics['local_contrast_variation'],
                shadow_ratio=contrast_metrics['shadow_ratio'],
                highlight_ratio=contrast_metrics['highlight_ratio'],
                dominant_issue=dominant_issue,
                confidence=confidence,
                recommended_method=recommended_method,
                analysis_details=contrast_metrics
            )
            
            self.logger.debug(f"Contrast analysis completed: detected={analysis_result.issue_detected}, "
                            f"contrast={analysis_result.contrast_level:.3f}, "
                            f"dominant={dominant_issue.value}")
            
            return analysis_result
            
        except Exception as e:
            raise ImageProcessingError(f"Contrast analysis failed: {str(e)}")

    def enhance_clahe(self,
                     image: Union[np.ndarray, Image.Image],
                     method: CLAHEMethod = CLAHEMethod.COMBINED,
                     contrast_analysis: Optional[ContrastAnalysis] = None,
                     strength: str = 'medium') -> Tuple[np.ndarray, CLAHEResult]:
        """
        Enhance image using CLAHE with specified method
        
        Args:
            image: Input image to process
            method: CLAHE method to use
            contrast_analysis: Pre-computed contrast analysis (optional)
            strength: Processing strength ('light', 'medium', 'strong')
            
        Returns:
            Tuple of enhanced image and CLAHE result
            
        Raises:
            ImageProcessingError: If CLAHE enhancement fails
            ValidationError: If parameters are invalid
        """
        try:
            start_time = time.time()
            
            # Convert to numpy array if needed
            if isinstance(image, Image.Image):
                image_array = np.array(image)
                original_mode = image.mode
            else:
                image_array = image.copy()
                original_mode = 'RGB' if len(image_array.shape) == 3 else 'L'
            
            # Analyze contrast if not provided
            if contrast_analysis is None:
                contrast_analysis = self.analyze_contrast(image_array)
            
            # Calculate original metrics
            original_contrast = self._calculate_global_contrast(image_array)
            original_local_contrast = self._calculate_local_contrast_variation(image_array)
            original_shadow_detail = self._calculate_shadow_detail(image_array)
            
            # Apply CLAHE based on method
            if method == CLAHEMethod.STANDARD:
                enhanced_array = self._apply_standard_clahe(image_array, strength)
                parameters = self.clahe_params[strength]
            elif method == CLAHEMethod.ADAPTIVE_GRID:
                enhanced_array = self._apply_adaptive_grid_clahe(image_array, strength)
                parameters = self.adaptive_grid_params[strength]
            elif method == CLAHEMethod.MULTI_SCALE:
                enhanced_array = self._apply_multi_scale_clahe(image_array, strength)
                parameters = self.multi_scale_params.copy()
            elif method == CLAHEMethod.COLOR_PRESERVING:
                enhanced_array = self._apply_color_preserving_clahe(image_array, strength)
                parameters = {'color_preserving': True, 'strength': strength}
            elif method == CLAHEMethod.SHADOW_ENHANCED:
                enhanced_array = self._apply_shadow_enhanced_clahe(image_array, strength)
                parameters = {'shadow_enhanced': True, 'strength': strength}
            elif method == CLAHEMethod.COMBINED:
                enhanced_array = self._apply_combined_clahe(
                    image_array, contrast_analysis, strength
                )
                parameters = {'combined_method': True, 'strength': strength}
            else:
                raise ValidationError(f"Unsupported CLAHE method: {method}")
            
            # Calculate enhanced metrics
            enhanced_contrast = self._calculate_global_contrast(enhanced_array)
            enhanced_local_contrast = self._calculate_local_contrast_variation(enhanced_array)
            enhanced_shadow_detail = self._calculate_shadow_detail(enhanced_array)
            
            # Calculate improvements
            contrast_improvement = enhanced_contrast - original_contrast
            local_contrast_improvement = enhanced_local_contrast - original_local_contrast
            shadow_detail_enhancement = enhanced_shadow_detail - original_shadow_detail
            
            # Calculate confidence
            confidence = min(1.0, max(0.0, contrast_improvement + local_contrast_improvement + shadow_detail_enhancement))
            
            processing_time = time.time() - start_time
            
            result = CLAHEResult(
                method_used=method,
                enhancement_applied=contrast_improvement > 0.02,
                contrast_improvement=contrast_improvement,
                local_contrast_improvement=local_contrast_improvement,
                shadow_detail_enhancement=shadow_detail_enhancement,
                processing_time=processing_time,
                parameters_used=parameters,
                confidence=confidence
            )
            
            self.logger.info(f"CLAHE enhancement completed: method={method.value}, "
                           f"contrast_improvement={contrast_improvement:.3f}")
            
            return enhanced_array, result
            
        except Exception as e:
            raise ImageProcessingError(f"CLAHE enhancement failed: {str(e)}")

    def _calculate_contrast_metrics(self, gray: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive contrast metrics"""
        metrics = {}
        
        # Global contrast measures
        metrics['global_contrast'] = self._calculate_global_contrast(gray)
        metrics['rms_contrast'] = self._calculate_rms_contrast(gray)
        metrics['michelson_contrast'] = self._calculate_michelson_contrast(gray)
        
        # Local contrast analysis
        metrics['local_contrast_variation'] = self._calculate_local_contrast_variation(gray)
        
        # Histogram analysis
        hist, bins = np.histogram(gray, bins=256, range=(0, 256))
        hist = hist.astype(float) / hist.sum()  # Normalize
        
        # Entropy
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        metrics['histogram_entropy'] = entropy
        
        # Dynamic range
        metrics['dynamic_range'] = float(np.max(gray) - np.min(gray)) / 255.0
        
        # Shadow and highlight analysis
        shadow_threshold = np.percentile(gray, 15)
        highlight_threshold = np.percentile(gray, 85)
        
        shadow_pixels = np.sum(gray <= shadow_threshold)
        highlight_pixels = np.sum(gray >= highlight_threshold)
        total_pixels = gray.shape[0] * gray.shape[1]
        
        metrics['shadow_ratio'] = shadow_pixels / total_pixels
        metrics['highlight_ratio'] = highlight_pixels / total_pixels
        
        # Gradient analysis for edge content
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        metrics['edge_density'] = float(np.mean(grad_magnitude))
        metrics['edge_variation'] = float(np.std(grad_magnitude))
        
        # Local standard deviation (texture measure)
        kernel = np.ones((9, 9), np.float32) / 81
        mean_img = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        sqr_img = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        local_var = sqr_img - mean_img**2
        
        metrics['local_texture'] = float(np.mean(np.sqrt(local_var)))
        
        return metrics

    def _detect_contrast_issues(self, gray: np.ndarray, 
                              metrics: Dict[str, float]) -> List[ContrastIssue]:
        """Detect types of contrast issues present"""
        detected_issues = []
        
        # Low contrast
        if metrics['global_contrast'] < 0.3:
            detected_issues.append(ContrastIssue.LOW_CONTRAST)
        
        # High contrast (potential overexposure/underexposure)
        if metrics['global_contrast'] > 0.8 and metrics['dynamic_range'] > 0.9:
            detected_issues.append(ContrastIssue.HIGH_CONTRAST)
        
        # Uneven contrast
        if metrics['local_contrast_variation'] > 0.4:
            detected_issues.append(ContrastIssue.UNEVEN_CONTRAST)
        
        # Shadow issues
        if metrics['shadow_ratio'] > 0.3:
            detected_issues.append(ContrastIssue.SHADOWS)
        
        # Highlight issues
        if metrics['highlight_ratio'] > 0.2:
            detected_issues.append(ContrastIssue.HIGHLIGHTS)
        
        # Gradient issues (directional lighting)
        if metrics['edge_variation'] > 50:
            detected_issues.append(ContrastIssue.GRADIENTS)
        
        # Mixed issues
        if len(detected_issues) > 2:
            detected_issues.append(ContrastIssue.MIXED)
        
        return detected_issues if detected_issues else [ContrastIssue.NONE]

    def _get_dominant_contrast_issue(self, issues: List[ContrastIssue], 
                                   metrics: Dict[str, float]) -> ContrastIssue:
        """Determine the dominant contrast issue"""
        if ContrastIssue.MIXED in issues:
            return ContrastIssue.MIXED
        
        if ContrastIssue.NONE in issues:
            return ContrastIssue.NONE
        
        # Score each issue type
        scores = {}
        for issue in issues:
            if issue == ContrastIssue.LOW_CONTRAST:
                scores[issue] = 1.0 - metrics['global_contrast']
            elif issue == ContrastIssue.HIGH_CONTRAST:
                scores[issue] = metrics['global_contrast'] - 0.5
            elif issue == ContrastIssue.UNEVEN_CONTRAST:
                scores[issue] = metrics['local_contrast_variation']
            elif issue == ContrastIssue.SHADOWS:
                scores[issue] = metrics['shadow_ratio']
            elif issue == ContrastIssue.HIGHLIGHTS:
                scores[issue] = metrics['highlight_ratio']
            elif issue == ContrastIssue.GRADIENTS:
                scores[issue] = metrics['edge_variation'] / 100.0
        
        return max(scores, key=scores.get) if scores else ContrastIssue.NONE

    def _calculate_contrast_confidence(self, metrics: Dict[str, float]) -> float:
        """Calculate confidence in contrast analysis"""
        # Base confidence on multiple indicators
        indicators = [
            min(1.0, metrics['histogram_entropy'] / 8.0),  # Higher entropy = more confident
            min(1.0, metrics['dynamic_range']),  # Full dynamic range = more confident
            min(1.0, metrics['edge_density'] / 50.0)  # More edges = more confident
        ]
        
        return sum(indicators) / len(indicators)

    def _recommend_clahe_method(self, dominant_issue: ContrastIssue, 
                              metrics: Dict[str, float]) -> CLAHEMethod:
        """Recommend optimal CLAHE method"""
        if dominant_issue == ContrastIssue.LOW_CONTRAST:
            return CLAHEMethod.STANDARD
        elif dominant_issue == ContrastIssue.SHADOWS:
            return CLAHEMethod.SHADOW_ENHANCED
        elif dominant_issue == ContrastIssue.UNEVEN_CONTRAST:
            return CLAHEMethod.ADAPTIVE_GRID
        elif dominant_issue == ContrastIssue.HIGH_CONTRAST:
            return CLAHEMethod.COLOR_PRESERVING
        elif dominant_issue == ContrastIssue.MIXED:
            return CLAHEMethod.COMBINED
        else:
            return CLAHEMethod.MULTI_SCALE

    def _apply_standard_clahe(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply standard CLAHE"""
        params = self.clahe_params[strength]
        clahe = cv2.createCLAHE(clipLimit=params['clip_limit'], 
                               tileGridSize=params['tile_grid_size'])
        
        if len(image.shape) == 3:
            # Convert to LAB color space for better color preservation
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            # Apply CLAHE to L channel only
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            # Convert back to RGB
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            enhanced = clahe.apply(image)
        
        return enhanced

    def _apply_adaptive_grid_clahe(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply CLAHE with adaptive grid size based on local content"""
        params = self.adaptive_grid_params[strength]
        min_grid = params['min_grid']
        max_grid = params['max_grid']
        
        # Analyze local content to determine optimal grid size
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Calculate local variation
        local_var = self._calculate_local_variation_map(gray)
        
        # Use smaller grids for areas with high variation (more detail)
        # Use larger grids for areas with low variation (smoother areas)
        avg_variation = np.mean(local_var)
        
        if avg_variation > 30:
            grid_size = max_grid
        elif avg_variation < 15:
            grid_size = min_grid
        else:
            # Interpolate between min and max
            ratio = (avg_variation - 15) / 15
            grid_x = int(min_grid[0] + ratio * (max_grid[0] - min_grid[0]))
            grid_y = int(min_grid[1] + ratio * (max_grid[1] - min_grid[1]))
            grid_size = (grid_x, grid_y)
        
        # Apply CLAHE with adaptive grid
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=grid_size)
        
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            enhanced = clahe.apply(image)
        
        return enhanced

    def _apply_multi_scale_clahe(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply CLAHE at multiple scales and combine results"""
        scales = self.multi_scale_params['scales']
        weights = self.multi_scale_params['weights']
        
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l_channel = lab[:, :, 0].copy()
            enhanced_channels = []
            
            for scale, weight in zip(scales, weights):
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(scale, scale))
                enhanced_l = clahe.apply(l_channel)
                enhanced_channels.append((enhanced_l, weight))
            
            # Weighted combination
            final_l = np.zeros_like(l_channel, dtype=np.float32)
            for enhanced_l, weight in enhanced_channels:
                final_l += weight * enhanced_l.astype(np.float32)
            
            lab[:, :, 0] = np.clip(final_l, 0, 255).astype(np.uint8)
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            enhanced_channels = []
            
            for scale, weight in zip(scales, weights):
                clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(scale, scale))
                enhanced_gray = clahe.apply(image)
                enhanced_channels.append((enhanced_gray, weight))
            
            # Weighted combination
            final_image = np.zeros_like(image, dtype=np.float32)
            for enhanced_gray, weight in enhanced_channels:
                final_image += weight * enhanced_gray.astype(np.float32)
            
            enhanced = np.clip(final_image, 0, 255).astype(np.uint8)
        
        return enhanced

    def _apply_color_preserving_clahe(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply CLAHE while preserving color information"""
        if len(image.shape) == 3:
            # Convert to HSV for better color preservation
            hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
            
            # Apply CLAHE to V (brightness) channel only
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            hsv[:, :, 2] = clahe.apply(hsv[:, :, 2])
            
            # Convert back to RGB
            enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        else:
            # For grayscale, use gentler CLAHE
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(image)
        
        return enhanced

    def _apply_shadow_enhanced_clahe(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply CLAHE with specific shadow enhancement"""
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l_channel = lab[:, :, 0]
        else:
            l_channel = image.copy()
        
        # Create shadow mask
        shadow_threshold = np.percentile(l_channel, 25)
        shadow_mask = l_channel <= shadow_threshold
        
        # Apply stronger CLAHE to shadow regions
        clahe_strong = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(6, 6))
        clahe_normal = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        
        enhanced_strong = clahe_strong.apply(l_channel)
        enhanced_normal = clahe_normal.apply(l_channel)
        
        # Combine results based on shadow mask
        enhanced_l = np.where(shadow_mask, enhanced_strong, enhanced_normal)
        
        if len(image.shape) == 3:
            lab[:, :, 0] = enhanced_l
            enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            enhanced = enhanced_l
        
        return enhanced

    def _apply_combined_clahe(self, image: np.ndarray, 
                            analysis: ContrastAnalysis, strength: str) -> np.ndarray:
        """Apply combined CLAHE methods based on analysis"""
        # Start with base CLAHE
        result = self._apply_standard_clahe(image, strength)
        
        # Apply specific enhancements based on detected issues
        if ContrastIssue.SHADOWS in analysis.analysis_details or analysis.shadow_ratio > 0.25:
            # Enhance shadows
            shadow_enhanced = self._apply_shadow_enhanced_clahe(result, 'light')
            # Blend with current result
            result = cv2.addWeighted(result, 0.7, shadow_enhanced, 0.3, 0)
        
        if ContrastIssue.UNEVEN_CONTRAST in analysis.analysis_details or analysis.local_contrast_variation > 0.3:
            # Apply adaptive grid
            adaptive_result = self._apply_adaptive_grid_clahe(result, 'light')
            # Blend with current result
            result = cv2.addWeighted(result, 0.8, adaptive_result, 0.2, 0)
        
        return result

    def _calculate_global_contrast(self, image: np.ndarray) -> float:
        """Calculate global contrast measure"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        return float(np.std(gray)) / 255.0

    def _calculate_rms_contrast(self, gray: np.ndarray) -> float:
        """Calculate RMS contrast"""
        mean_intensity = np.mean(gray)
        rms_contrast = np.sqrt(np.mean((gray - mean_intensity) ** 2))
        return rms_contrast / 255.0

    def _calculate_michelson_contrast(self, gray: np.ndarray) -> float:
        """Calculate Michelson contrast"""
        max_intensity = np.max(gray)
        min_intensity = np.min(gray)
        
        if max_intensity + min_intensity > 0:
            return (max_intensity - min_intensity) / (max_intensity + min_intensity)
        else:
            return 0.0

    def _calculate_local_contrast_variation(self, image: np.ndarray) -> float:
        """Calculate variation in local contrast"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Calculate local standard deviation using sliding window
        kernel = np.ones((9, 9), np.float32) / 81
        mean_img = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        sqr_img = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        local_std = np.sqrt(sqr_img - mean_img**2)
        
        # Return coefficient of variation of local standard deviations
        return float(np.std(local_std)) / max(np.mean(local_std), 1.0)

    def _calculate_shadow_detail(self, image: np.ndarray) -> float:
        """Calculate detail level in shadow regions"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Define shadow region
        shadow_threshold = np.percentile(gray, 25)
        shadow_mask = gray <= shadow_threshold
        
        if np.sum(shadow_mask) == 0:
            return 0.0
        
        # Calculate gradient in shadow regions
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Return mean gradient in shadow regions
        shadow_gradient = grad_magnitude[shadow_mask]
        return float(np.mean(shadow_gradient)) / 255.0

    def _calculate_local_variation_map(self, gray: np.ndarray) -> np.ndarray:
        """Calculate local variation map for adaptive processing"""
        # Use local standard deviation as variation measure
        kernel = np.ones((9, 9), np.float32) / 81
        mean_img = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        sqr_img = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        local_var = sqr_img - mean_img**2
        
        return np.sqrt(local_var)

def enhance_document_clahe(image_path: Union[str, Path],
                          method: CLAHEMethod = CLAHEMethod.COMBINED,
                          strength: str = 'medium') -> Tuple[Image.Image, CLAHEResult]:
    """
    Convenience function to enhance contrast in a medical document image using CLAHE
    
    Args:
        image_path: Path to the image file
        method: CLAHE method to use
        strength: Processing strength
        
    Returns:
        Tuple of enhanced PIL Image and CLAHE result
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Initialize enhancer
        enhancer = CLAHEEnhancer()
        
        # Enhance with CLAHE
        enhanced_array, result = enhancer.enhance_clahe(image, method, strength=strength)
        
        # Convert back to PIL Image
        if len(enhanced_array.shape) == 3:
            enhanced_image = Image.fromarray(enhanced_array, 'RGB')
        else:
            enhanced_image = Image.fromarray(enhanced_array, 'L')
        
        return enhanced_image, result
        
    except Exception as e:
        raise ImageProcessingError(f"Failed to enhance medical document with CLAHE: {str(e)}")