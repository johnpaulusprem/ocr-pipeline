"""
Illumination Correction Module for Healthcare OCR
Provides advanced illumination correction techniques including rolling-ball 
and Gaussian background subtraction for medical documents.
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
from scipy import ndimage
from skimage import morphology
from skimage.filters import gaussian

from ..exceptions import ImageProcessingError, ValidationError
from ..types import ProcessingResult

# Configure logging
logger = logging.getLogger(__name__)

class IlluminationIssue(Enum):
    UNEVEN_LIGHTING = "uneven_lighting"
    VIGNETTING = "vignetting"
    SHADOWS = "shadows"
    GRADIENTS = "gradients"
    SPOT_LIGHTING = "spot_lighting"
    MIXED = "mixed"
    NONE = "none"

class CorrectionMethod(Enum):
    ROLLING_BALL = "rolling_ball"
    GAUSSIAN_BACKGROUND = "gaussian_background"
    HOMOMORPHIC = "homomorphic"
    RETINEX = "retinex"
    ADAPTIVE_HISTOGRAM = "adaptive_histogram"
    COMBINED = "combined"

@dataclass
class IlluminationAnalysis:
    """Results of illumination analysis"""
    issue_detected: bool
    issue_severity: float  # 0.0 = no issues, 1.0 = severe issues
    issue_types: List[IlluminationIssue]
    dominant_issue: IlluminationIssue
    confidence: float
    recommended_method: CorrectionMethod
    analysis_details: Dict[str, Any]

@dataclass
class IlluminationCorrectionResult:
    """Results of illumination correction processing"""
    method_used: CorrectionMethod
    correction_applied: bool
    uniformity_improvement: float  # Improvement in lighting uniformity
    contrast_improvement: float
    processing_time: float
    parameters_used: Dict[str, Any]
    confidence: float

class IlluminationCorrector:
    """
    Advanced illumination correction processor for healthcare documents.
    Implements multiple techniques to correct uneven lighting and shadows.
    """

    def __init__(self):
        """Initialize the illumination corrector"""
        self.logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        
        # Correction parameters
        self.rolling_ball_params = {
            'light': {'radius': 50, 'light_background': True},
            'medium': {'radius': 75, 'light_background': True},
            'strong': {'radius': 100, 'light_background': True}
        }
        
        self.gaussian_bg_params = {
            'light': {'sigma': 30, 'truncate': 3.0},
            'medium': {'sigma': 50, 'truncate': 3.0},
            'strong': {'sigma': 80, 'truncate': 3.0}
        }
        
        self.homomorphic_params = {
            'gamma_h': 2.0,
            'gamma_l': 0.5,
            'c': 1.0,
            'd0': 10.0
        }

    def analyze_illumination(self, image: Union[np.ndarray, Image.Image]) -> IlluminationAnalysis:
        """
        Analyze image for illumination issues
        
        Args:
            image: Input image to analyze
            
        Returns:
            IlluminationAnalysis: Comprehensive illumination analysis results
            
        Raises:
            ImageProcessingError: If illumination analysis fails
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
                
            # Calculate illumination metrics
            illumination_metrics = self._calculate_illumination_metrics(gray)
            
            # Detect illumination issues
            detected_issues = self._detect_illumination_issues(gray, illumination_metrics)
            
            # Determine dominant issue
            dominant_issue = self._get_dominant_issue(detected_issues, illumination_metrics)
            
            # Calculate overall issue severity
            issue_severity = self._calculate_issue_severity(illumination_metrics)
            
            # Issue detection threshold
            issue_detected = issue_severity > 0.15
            
            # Calculate confidence
            confidence = self._calculate_illumination_confidence(illumination_metrics)
            
            # Recommend correction method
            recommended_method = self._recommend_correction_method(
                dominant_issue, issue_severity, illumination_metrics
            )
            
            analysis_result = IlluminationAnalysis(
                issue_detected=issue_detected,
                issue_severity=issue_severity,
                issue_types=detected_issues,
                dominant_issue=dominant_issue,
                confidence=confidence,
                recommended_method=recommended_method,
                analysis_details=illumination_metrics
            )
            
            self.logger.debug(f"Illumination analysis completed: detected={issue_detected}, "
                            f"severity={issue_severity:.3f}, dominant={dominant_issue.value}")
            
            return analysis_result
            
        except Exception as e:
            raise ImageProcessingError(f"Illumination analysis failed: {str(e)}")

    def correct_illumination(self,
                           image: Union[np.ndarray, Image.Image],
                           method: CorrectionMethod = CorrectionMethod.COMBINED,
                           illumination_analysis: Optional[IlluminationAnalysis] = None,
                           strength: str = 'medium') -> Tuple[np.ndarray, IlluminationCorrectionResult]:
        """
        Correct illumination issues using specified method
        
        Args:
            image: Input image to process
            method: Correction method to use
            illumination_analysis: Pre-computed illumination analysis (optional)
            strength: Processing strength ('light', 'medium', 'strong')
            
        Returns:
            Tuple of corrected image and correction result
            
        Raises:
            ImageProcessingError: If illumination correction fails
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
            
            # Analyze illumination if not provided
            if illumination_analysis is None:
                illumination_analysis = self.analyze_illumination(image_array)
            
            # Calculate original uniformity
            original_uniformity = self._calculate_uniformity(image_array)
            original_contrast = self._calculate_contrast(image_array)
            
            # Apply correction based on method
            if method == CorrectionMethod.ROLLING_BALL:
                corrected_array = self._apply_rolling_ball_correction(image_array, strength)
                parameters = self.rolling_ball_params[strength]
            elif method == CorrectionMethod.GAUSSIAN_BACKGROUND:
                corrected_array = self._apply_gaussian_background_correction(image_array, strength)
                parameters = self.gaussian_bg_params[strength]
            elif method == CorrectionMethod.HOMOMORPHIC:
                corrected_array = self._apply_homomorphic_correction(image_array)
                parameters = self.homomorphic_params.copy()
            elif method == CorrectionMethod.RETINEX:
                corrected_array = self._apply_retinex_correction(image_array, strength)
                parameters = {'retinex_type': 'multi_scale', 'strength': strength}
            elif method == CorrectionMethod.ADAPTIVE_HISTOGRAM:
                corrected_array = self._apply_adaptive_histogram_correction(image_array, strength)
                parameters = {'adaptive_method': True, 'strength': strength}
            elif method == CorrectionMethod.COMBINED:
                corrected_array = self._apply_combined_correction(
                    image_array, illumination_analysis, strength
                )
                parameters = {'combined_method': True, 'strength': strength}
            else:
                raise ValidationError(f"Unsupported correction method: {method}")
            
            # Calculate corrected metrics
            corrected_uniformity = self._calculate_uniformity(corrected_array)
            corrected_contrast = self._calculate_contrast(corrected_array)
            
            # Calculate improvements
            uniformity_improvement = corrected_uniformity - original_uniformity
            contrast_improvement = corrected_contrast - original_contrast
            
            # Calculate confidence
            confidence = min(1.0, max(0.0, uniformity_improvement * 2 + contrast_improvement))
            
            processing_time = time.time() - start_time
            
            result = IlluminationCorrectionResult(
                method_used=method,
                correction_applied=uniformity_improvement > 0.05,
                uniformity_improvement=uniformity_improvement,
                contrast_improvement=contrast_improvement,
                processing_time=processing_time,
                parameters_used=parameters,
                confidence=confidence
            )
            
            self.logger.info(f"Illumination correction completed: method={method.value}, "
                           f"uniformity_improvement={uniformity_improvement:.3f}")
            
            return corrected_array, result
            
        except Exception as e:
            raise ImageProcessingError(f"Illumination correction failed: {str(e)}")

    def _calculate_illumination_metrics(self, gray: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive illumination metrics"""
        metrics = {}
        
        # Basic statistics
        metrics['mean_intensity'] = float(np.mean(gray))
        metrics['std_intensity'] = float(np.std(gray))
        metrics['intensity_range'] = float(np.max(gray) - np.min(gray))
        
        # Uniformity metrics
        h, w = gray.shape
        center_region = gray[h//4:3*h//4, w//4:3*w//4]
        edge_regions = []
        
        # Top, bottom, left, right edges
        edge_regions.extend([
            gray[:h//8, :],  # Top
            gray[-h//8:, :],  # Bottom
            gray[:, :w//8],  # Left
            gray[:, -w//8:]  # Right
        ])
        
        center_mean = np.mean(center_region)
        edge_means = [np.mean(region) for region in edge_regions]
        
        metrics['center_edge_ratio'] = center_mean / max(np.mean(edge_means), 1.0)
        metrics['edge_variation'] = float(np.std(edge_means))
        
        # Gradient analysis for lighting direction
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        
        metrics['horizontal_gradient'] = float(np.mean(np.abs(grad_x)))
        metrics['vertical_gradient'] = float(np.mean(np.abs(grad_y)))
        
        # Vignetting detection (radial intensity variation)
        center_x, center_y = w // 2, h // 2
        y, x = np.ogrid[:h, :w]
        distances = np.sqrt((x - center_x)**2 + (y - center_y)**2)
        
        max_distance = np.sqrt(center_x**2 + center_y**2)
        normalized_distances = distances / max_distance
        
        # Correlate intensity with distance from center
        correlation = np.corrcoef(gray.flatten(), normalized_distances.flatten())[0, 1]
        metrics['vignetting_correlation'] = abs(correlation) if not np.isnan(correlation) else 0.0
        
        # Histogram analysis
        hist, bins = np.histogram(gray, bins=256, range=(0, 256))
        hist = hist.astype(float) / hist.sum()  # Normalize
        
        # Entropy (measure of histogram uniformity)
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        metrics['intensity_entropy'] = entropy
        
        # Peak detection in histogram
        peaks = self._find_histogram_peaks(hist)
        metrics['histogram_peaks'] = len(peaks)
        
        # Shadow detection
        shadow_threshold = np.percentile(gray, 20)
        shadow_pixels = np.sum(gray <= shadow_threshold)
        metrics['shadow_ratio'] = shadow_pixels / (h * w)
        
        # Highlight detection
        highlight_threshold = np.percentile(gray, 80)
        highlight_pixels = np.sum(gray >= highlight_threshold)
        metrics['highlight_ratio'] = highlight_pixels / (h * w)
        
        return metrics

    def _detect_illumination_issues(self, gray: np.ndarray, 
                                  metrics: Dict[str, float]) -> List[IlluminationIssue]:
        """Detect types of illumination issues present"""
        detected_issues = []
        
        # Uneven lighting
        if metrics['edge_variation'] > 15 or abs(metrics['center_edge_ratio'] - 1.0) > 0.3:
            detected_issues.append(IlluminationIssue.UNEVEN_LIGHTING)
        
        # Vignetting
        if metrics['vignetting_correlation'] > 0.3:
            detected_issues.append(IlluminationIssue.VIGNETTING)
        
        # Shadows
        if metrics['shadow_ratio'] > 0.25:
            detected_issues.append(IlluminationIssue.SHADOWS)
        
        # Gradients
        gradient_strength = max(metrics['horizontal_gradient'], metrics['vertical_gradient'])
        if gradient_strength > 30:
            detected_issues.append(IlluminationIssue.GRADIENTS)
        
        # Spot lighting (high center-edge ratio with low variation)
        if metrics['center_edge_ratio'] > 1.5 and metrics['edge_variation'] < 10:
            detected_issues.append(IlluminationIssue.SPOT_LIGHTING)
        
        # Mixed issues
        if len(detected_issues) > 2:
            detected_issues.append(IlluminationIssue.MIXED)
        
        return detected_issues if detected_issues else [IlluminationIssue.NONE]

    def _get_dominant_issue(self, issues: List[IlluminationIssue], 
                          metrics: Dict[str, float]) -> IlluminationIssue:
        """Determine the dominant illumination issue"""
        if IlluminationIssue.MIXED in issues:
            return IlluminationIssue.MIXED
        
        if IlluminationIssue.NONE in issues:
            return IlluminationIssue.NONE
        
        # Score each issue type
        scores = {}
        for issue in issues:
            if issue == IlluminationIssue.VIGNETTING:
                scores[issue] = metrics['vignetting_correlation']
            elif issue == IlluminationIssue.SHADOWS:
                scores[issue] = metrics['shadow_ratio'] * 2
            elif issue == IlluminationIssue.UNEVEN_LIGHTING:
                scores[issue] = metrics['edge_variation'] / 20.0
            elif issue == IlluminationIssue.GRADIENTS:
                gradient_strength = max(metrics['horizontal_gradient'], metrics['vertical_gradient'])
                scores[issue] = gradient_strength / 50.0
            elif issue == IlluminationIssue.SPOT_LIGHTING:
                scores[issue] = abs(metrics['center_edge_ratio'] - 1.0)
        
        return max(scores, key=scores.get) if scores else IlluminationIssue.NONE

    def _calculate_issue_severity(self, metrics: Dict[str, float]) -> float:
        """Calculate overall illumination issue severity"""
        severity_factors = [
            metrics['edge_variation'] / 30.0,  # Normalize edge variation
            abs(metrics['center_edge_ratio'] - 1.0),  # Center-edge difference
            metrics['vignetting_correlation'],  # Vignetting strength
            metrics['shadow_ratio'] * 2,  # Shadow coverage
            max(metrics['horizontal_gradient'], metrics['vertical_gradient']) / 50.0  # Gradient strength
        ]
        
        return min(1.0, max(severity_factors))

    def _calculate_illumination_confidence(self, metrics: Dict[str, float]) -> float:
        """Calculate confidence in illumination analysis"""
        # Base confidence on multiple consistent indicators
        indicators = [
            min(1.0, metrics['std_intensity'] / 50.0),  # Higher std = more confident
            min(1.0, metrics['edge_variation'] / 20.0),  # Edge variation indicates issues
            metrics['intensity_entropy'] / 8.0  # Higher entropy = more confident
        ]
        
        return sum(indicators) / len(indicators)

    def _recommend_correction_method(self,
                                   dominant_issue: IlluminationIssue,
                                   severity: float,
                                   metrics: Dict[str, float]) -> CorrectionMethod:
        """Recommend optimal correction method"""
        if dominant_issue == IlluminationIssue.VIGNETTING:
            return CorrectionMethod.ROLLING_BALL
        elif dominant_issue == IlluminationIssue.GRADIENTS:
            return CorrectionMethod.GAUSSIAN_BACKGROUND
        elif dominant_issue == IlluminationIssue.SHADOWS:
            return CorrectionMethod.RETINEX
        elif dominant_issue == IlluminationIssue.UNEVEN_LIGHTING:
            if severity > 0.5:
                return CorrectionMethod.COMBINED
            else:
                return CorrectionMethod.GAUSSIAN_BACKGROUND
        elif dominant_issue == IlluminationIssue.MIXED:
            return CorrectionMethod.COMBINED
        else:
            return CorrectionMethod.ADAPTIVE_HISTOGRAM

    def _apply_rolling_ball_correction(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply rolling ball background correction"""
        params = self.rolling_ball_params[strength]
        radius = params['radius']
        light_background = params['light_background']
        
        if len(image.shape) == 3:
            # Process each channel separately
            corrected = np.zeros_like(image)
            for i in range(image.shape[2]):
                corrected[:, :, i] = self._rolling_ball_channel(
                    image[:, :, i], radius, light_background
                )
        else:
            corrected = self._rolling_ball_channel(image, radius, light_background)
        
        return corrected

    def _rolling_ball_channel(self, channel: np.ndarray, radius: int, 
                            light_background: bool) -> np.ndarray:
        """Apply rolling ball to single channel"""
        # Create structure element (ball)
        struct_elem = morphology.disk(radius)
        
        if light_background:
            # For light background, use morphological opening
            background = ndimage.grey_opening(channel, structure=struct_elem)
            # Subtract background
            corrected = channel.astype(np.float32) - background.astype(np.float32)
            # Add offset to maintain positive values
            corrected = corrected + np.mean(background)
        else:
            # For dark background, use morphological closing
            background = ndimage.grey_closing(channel, structure=struct_elem)
            # Subtract from background
            corrected = background.astype(np.float32) - channel.astype(np.float32)
            corrected = corrected + np.mean(channel)
        
        return np.clip(corrected, 0, 255).astype(np.uint8)

    def _apply_gaussian_background_correction(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply Gaussian background subtraction"""
        params = self.gaussian_bg_params[strength]
        sigma = params['sigma']
        truncate = params['truncate']
        
        if len(image.shape) == 3:
            corrected = np.zeros_like(image)
            for i in range(image.shape[2]):
                # Estimate background using Gaussian blur
                background = gaussian(image[:, :, i], sigma=sigma, truncate=truncate)
                background = (background * 255).astype(np.uint8)
                
                # Subtract background
                corrected_channel = image[:, :, i].astype(np.float32) - background.astype(np.float32)
                corrected_channel = corrected_channel + np.mean(background)
                corrected[:, :, i] = np.clip(corrected_channel, 0, 255).astype(np.uint8)
        else:
            background = gaussian(image, sigma=sigma, truncate=truncate)
            background = (background * 255).astype(np.uint8)
            
            corrected_image = image.astype(np.float32) - background.astype(np.float32)
            corrected_image = corrected_image + np.mean(background)
            corrected = np.clip(corrected_image, 0, 255).astype(np.uint8)
        
        return corrected

    def _apply_homomorphic_correction(self, image: np.ndarray) -> np.ndarray:
        """Apply homomorphic filtering for illumination correction"""
        if len(image.shape) == 3:
            # Convert to grayscale for processing, then apply to all channels
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            correction_factor = self._homomorphic_filter_channel(gray)
            
            corrected = np.zeros_like(image)
            for i in range(image.shape[2]):
                channel_float = image[:, :, i].astype(np.float32)
                corrected_channel = channel_float * correction_factor
                corrected[:, :, i] = np.clip(corrected_channel, 0, 255).astype(np.uint8)
        else:
            correction_factor = self._homomorphic_filter_channel(image)
            corrected_image = image.astype(np.float32) * correction_factor
            corrected = np.clip(corrected_image, 0, 255).astype(np.uint8)
        
        return corrected

    def _homomorphic_filter_channel(self, channel: np.ndarray) -> np.ndarray:
        """Apply homomorphic filter to single channel"""
        # Add small value to avoid log(0)
        channel_float = channel.astype(np.float32) + 1.0
        
        # Take log
        log_img = np.log(channel_float)
        
        # FFT
        fft_img = np.fft.fft2(log_img)
        fft_shifted = np.fft.fftshift(fft_img)
        
        # Create high-pass filter
        rows, cols = channel.shape
        crow, ccol = rows // 2, cols // 2
        
        # Create frequency domain coordinates
        u = np.arange(rows).reshape(-1, 1) - crow
        v = np.arange(cols).reshape(1, -1) - ccol
        d_squared = u**2 + v**2
        d = np.sqrt(d_squared)
        
        # Homomorphic filter parameters
        gamma_h = self.homomorphic_params['gamma_h']
        gamma_l = self.homomorphic_params['gamma_l']
        c = self.homomorphic_params['c']
        d0 = self.homomorphic_params['d0']
        
        # Create filter
        h_filter = (gamma_h - gamma_l) * (1 - np.exp(-c * d_squared / (d0**2))) + gamma_l
        
        # Apply filter
        filtered_fft = fft_shifted * h_filter
        
        # IFFT
        ifft_shifted = np.fft.ifftshift(filtered_fft)
        filtered_log = np.real(np.fft.ifft2(ifft_shifted))
        
        # Exponential to get back to spatial domain
        filtered_img = np.exp(filtered_log) - 1.0
        
        # Normalize to create correction factor
        original_mean = np.mean(channel_float)
        filtered_mean = np.mean(filtered_img)
        correction_factor = filtered_img / max(filtered_mean, 1e-6)
        
        return correction_factor

    def _apply_retinex_correction(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply Retinex correction (simplified single-scale)"""
        sigma_map = {'light': 15, 'medium': 25, 'strong': 40}
        sigma = sigma_map[strength]
        
        if len(image.shape) == 3:
            corrected = np.zeros_like(image)
            for i in range(image.shape[2]):
                corrected[:, :, i] = self._retinex_channel(image[:, :, i], sigma)
        else:
            corrected = self._retinex_channel(image, sigma)
        
        return corrected

    def _retinex_channel(self, channel: np.ndarray, sigma: float) -> np.ndarray:
        """Apply Retinex to single channel"""
        # Add small value to avoid log(0)
        channel_float = channel.astype(np.float32) + 1.0
        
        # Gaussian blur for surround function
        blurred = cv2.GaussianBlur(channel_float, (0, 0), sigma)
        
        # Retinex: log(I) - log(surround)
        retinex = np.log(channel_float) - np.log(blurred + 1.0)
        
        # Normalize and scale
        retinex = (retinex - np.min(retinex)) / (np.max(retinex) - np.min(retinex) + 1e-6)
        retinex = retinex * 255
        
        return np.clip(retinex, 0, 255).astype(np.uint8)

    def _apply_adaptive_histogram_correction(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply adaptive histogram equalization"""
        clip_limit_map = {'light': 2.0, 'medium': 3.0, 'strong': 4.0}
        clip_limit = clip_limit_map[strength]
        
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        
        if len(image.shape) == 3:
            # Convert to LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            # Apply CLAHE to L channel
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            # Convert back to RGB
            corrected = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            corrected = clahe.apply(image)
        
        return corrected

    def _apply_combined_correction(self,
                                 image: np.ndarray,
                                 analysis: IlluminationAnalysis,
                                 strength: str) -> np.ndarray:
        """Apply combined correction methods based on analysis"""
        result = image.copy()
        
        # Apply different methods based on detected issues
        if IlluminationIssue.VIGNETTING in analysis.issue_types:
            result = self._apply_rolling_ball_correction(result, 'light')
        
        if IlluminationIssue.GRADIENTS in analysis.issue_types or \
           IlluminationIssue.UNEVEN_LIGHTING in analysis.issue_types:
            result = self._apply_gaussian_background_correction(result, strength)
        
        if IlluminationIssue.SHADOWS in analysis.issue_types:
            # Apply mild Retinex
            temp_result = self._apply_retinex_correction(result, 'light')
            # Blend with previous result
            result = cv2.addWeighted(result, 0.7, temp_result, 0.3, 0)
        
        # Final adaptive histogram enhancement
        result = self._apply_adaptive_histogram_correction(result, 'light')
        
        return result

    def _calculate_uniformity(self, image: np.ndarray) -> float:
        """Calculate illumination uniformity score"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Calculate coefficient of variation (lower = more uniform)
        mean_intensity = np.mean(gray)
        std_intensity = np.std(gray)
        
        if mean_intensity > 0:
            cv = std_intensity / mean_intensity
            return max(0.0, 1.0 - cv / 0.5)  # Normalize to 0-1 scale
        else:
            return 0.0

    def _calculate_contrast(self, image: np.ndarray) -> float:
        """Calculate image contrast score"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # RMS contrast
        mean_intensity = np.mean(gray)
        rms_contrast = np.sqrt(np.mean((gray - mean_intensity) ** 2))
        
        return min(1.0, rms_contrast / 100.0)  # Normalize

    def _find_histogram_peaks(self, hist: np.ndarray, min_height: float = 0.01) -> List[int]:
        """Find peaks in histogram"""
        peaks = []
        for i in range(1, len(hist) - 1):
            if hist[i] > hist[i-1] and hist[i] > hist[i+1] and hist[i] > min_height:
                peaks.append(i)
        return peaks

def correct_document_illumination(image_path: Union[str, Path],
                                method: CorrectionMethod = CorrectionMethod.COMBINED,
                                strength: str = 'medium') -> Tuple[Image.Image, IlluminationCorrectionResult]:
    """
    Convenience function to correct illumination in a medical document image
    
    Args:
        image_path: Path to the image file
        method: Correction method to use
        strength: Processing strength
        
    Returns:
        Tuple of corrected PIL Image and correction result
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Initialize corrector
        corrector = IlluminationCorrector()
        
        # Correct illumination
        corrected_array, result = corrector.correct_illumination(image, method, strength=strength)
        
        # Convert back to PIL Image
        if len(corrected_array.shape) == 3:
            corrected_image = Image.fromarray(corrected_array, 'RGB')
        else:
            corrected_image = Image.fromarray(corrected_array, 'L')
        
        return corrected_image, result
        
    except Exception as e:
        raise ImageProcessingError(f"Failed to correct illumination in medical document: {str(e)}")