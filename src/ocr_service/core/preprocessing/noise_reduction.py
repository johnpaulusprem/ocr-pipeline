"""
Noise Reduction Module for Healthcare OCR
Provides advanced noise reduction techniques including median, bilateral, 
and Non-Local Means filtering optimized for medical documents.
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

class NoiseType(Enum):
    GAUSSIAN = "gaussian"
    SALT_PEPPER = "salt_pepper"
    JPEG_ARTIFACTS = "jpeg_artifacts"
    SPECKLE = "speckle"
    SCANNER_LINES = "scanner_lines"
    MIXED = "mixed"
    UNKNOWN = "unknown"

class NoiseReductionMethod(Enum):
    MEDIAN = "median"
    BILATERAL = "bilateral"
    NON_LOCAL_MEANS = "non_local_means"
    ADAPTIVE_MEDIAN = "adaptive_median"
    MORPHOLOGICAL = "morphological"
    COMBINED = "combined"

@dataclass
class NoiseAnalysis:
    """Results of noise analysis"""
    noise_detected: bool
    noise_level: float  # 0.0 = no noise, 1.0 = severe noise
    noise_types: List[NoiseType]
    dominant_noise: NoiseType
    confidence: float
    recommended_method: NoiseReductionMethod
    analysis_details: Dict[str, Any]

@dataclass
class NoiseReductionResult:
    """Results of noise reduction processing"""
    method_used: NoiseReductionMethod
    noise_reduced: bool
    noise_reduction_score: float  # Amount of noise reduced (0-1)
    quality_improvement: float
    processing_time: float
    parameters_used: Dict[str, Any]
    confidence: float

class NoiseReducer:
    """
    Advanced noise reduction processor for healthcare documents.
    Implements multiple denoising techniques optimized for medical imaging artifacts.
    """

    def __init__(self):
        """Initialize the noise reducer"""
        self.logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        
        # Noise reduction parameters
        self.median_params = {
            'light': {'kernel_size': 3},
            'medium': {'kernel_size': 5},
            'strong': {'kernel_size': 7}
        }
        
        self.bilateral_params = {
            'light': {'d': 9, 'sigma_color': 75, 'sigma_space': 75},
            'medium': {'d': 9, 'sigma_color': 100, 'sigma_space': 100},
            'strong': {'d': 15, 'sigma_color': 150, 'sigma_space': 150}
        }
        
        self.nlm_params = {
            'light': {'h': 10, 'template_window_size': 7, 'search_window_size': 21},
            'medium': {'h': 15, 'template_window_size': 7, 'search_window_size': 21},
            'strong': {'h': 20, 'template_window_size': 9, 'search_window_size': 25}
        }

    def analyze_noise(self, image: Union[np.ndarray, Image.Image]) -> NoiseAnalysis:
        """
        Analyze image for noise characteristics
        
        Args:
            image: Input image to analyze
            
        Returns:
            NoiseAnalysis: Comprehensive noise analysis results
            
        Raises:
            ImageProcessingError: If noise analysis fails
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
                
            # Calculate noise metrics
            noise_metrics = self._calculate_noise_metrics(gray, image_array)
            
            # Detect noise types
            detected_noise_types = self._detect_noise_types(gray, noise_metrics)
            
            # Determine dominant noise type
            dominant_noise = self._get_dominant_noise_type(detected_noise_types, noise_metrics)
            
            # Calculate overall noise level
            noise_level = self._calculate_overall_noise_level(noise_metrics)
            
            # Noise detection threshold
            noise_detected = noise_level > 0.2
            
            # Calculate confidence
            confidence = self._calculate_noise_confidence(noise_metrics)
            
            # Recommend reduction method
            recommended_method = self._recommend_reduction_method(
                dominant_noise, noise_level, noise_metrics
            )
            
            analysis_result = NoiseAnalysis(
                noise_detected=noise_detected,
                noise_level=noise_level,
                noise_types=detected_noise_types,
                dominant_noise=dominant_noise,
                confidence=confidence,
                recommended_method=recommended_method,
                analysis_details=noise_metrics
            )
            
            self.logger.debug(f"Noise analysis completed: detected={noise_detected}, "
                            f"level={noise_level:.3f}, dominant={dominant_noise.value}")
            
            return analysis_result
            
        except Exception as e:
            raise ImageProcessingError(f"Noise analysis failed: {str(e)}")

    def reduce_noise(self,
                    image: Union[np.ndarray, Image.Image],
                    method: NoiseReductionMethod = NoiseReductionMethod.COMBINED,
                    noise_analysis: Optional[NoiseAnalysis] = None,
                    strength: str = 'medium') -> Tuple[np.ndarray, NoiseReductionResult]:
        """
        Reduce noise using specified method
        
        Args:
            image: Input image to process
            method: Noise reduction method to use
            noise_analysis: Pre-computed noise analysis (optional)
            strength: Processing strength ('light', 'medium', 'strong')
            
        Returns:
            Tuple of processed image and noise reduction result
            
        Raises:
            ImageProcessingError: If noise reduction fails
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
            
            # Analyze noise if not provided
            if noise_analysis is None:
                noise_analysis = self.analyze_noise(image_array)
            
            # Calculate original noise level
            original_noise = self._estimate_noise_level(image_array)
            
            # Apply noise reduction based on method
            if method == NoiseReductionMethod.MEDIAN:
                processed_array = self._apply_median_filter(image_array, strength)
                parameters = self.median_params[strength]
            elif method == NoiseReductionMethod.BILATERAL:
                processed_array = self._apply_bilateral_filter(image_array, strength)
                parameters = self.bilateral_params[strength]
            elif method == NoiseReductionMethod.NON_LOCAL_MEANS:
                processed_array = self._apply_nlm_filter(image_array, strength)
                parameters = self.nlm_params[strength]
            elif method == NoiseReductionMethod.ADAPTIVE_MEDIAN:
                processed_array = self._apply_adaptive_median(image_array, strength)
                parameters = {'adaptive': True, 'max_kernel_size': 7 + (2 if strength == 'strong' else 0)}
            elif method == NoiseReductionMethod.MORPHOLOGICAL:
                processed_array = self._apply_morphological_noise_reduction(image_array, strength)
                parameters = {'morphological': True, 'strength': strength}
            elif method == NoiseReductionMethod.COMBINED:
                processed_array = self._apply_combined_noise_reduction(
                    image_array, noise_analysis, strength
                )
                parameters = {'combined_method': True, 'strength': strength}
            else:
                raise ValidationError(f"Unsupported noise reduction method: {method}")
            
            # Calculate processed noise level
            processed_noise = self._estimate_noise_level(processed_array)
            
            # Calculate noise reduction score
            noise_reduction_score = max(0.0, (original_noise - processed_noise) / max(original_noise, 1e-6))
            
            # Calculate quality improvement
            quality_improvement = self._calculate_quality_improvement(image_array, processed_array)
            
            # Calculate confidence
            confidence = min(1.0, max(0.0, noise_reduction_score + quality_improvement * 0.5))
            
            processing_time = time.time() - start_time
            
            result = NoiseReductionResult(
                method_used=method,
                noise_reduced=noise_reduction_score > 0.05,
                noise_reduction_score=noise_reduction_score,
                quality_improvement=quality_improvement,
                processing_time=processing_time,
                parameters_used=parameters,
                confidence=confidence
            )
            
            self.logger.info(f"Noise reduction completed: method={method.value}, "
                           f"reduction={noise_reduction_score:.3f}")
            
            return processed_array, result
            
        except Exception as e:
            raise ImageProcessingError(f"Noise reduction failed: {str(e)}")

    def _calculate_noise_metrics(self, gray: np.ndarray, color_image: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive noise metrics"""
        metrics = {}
        
        # Standard deviation (general noise indicator)
        metrics['std_deviation'] = float(np.std(gray))
        
        # Noise estimation using Laplacian
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        metrics['laplacian_variance'] = float(laplacian.var())
        
        # Edge-based noise estimation
        edges = cv2.Canny(gray, 50, 150)
        edge_pixels = np.sum(edges > 0)
        total_pixels = gray.shape[0] * gray.shape[1]
        metrics['edge_density'] = edge_pixels / total_pixels
        
        # Gradient-based noise
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        metrics['gradient_mean'] = float(grad_magnitude.mean())
        metrics['gradient_std'] = float(grad_magnitude.std())
        
        # Texture analysis using Local Binary Patterns approximation
        metrics['texture_uniformity'] = self._calculate_texture_uniformity(gray)
        
        # JPEG artifacts detection
        if len(color_image.shape) == 3:
            metrics['jpeg_artifacts'] = self._detect_jpeg_artifacts(color_image)
        else:
            metrics['jpeg_artifacts'] = 0.0
        
        # Salt-and-pepper noise detection
        metrics['salt_pepper_ratio'] = self._detect_salt_pepper_noise(gray)
        
        # Scanner line detection
        metrics['scanner_lines'] = self._detect_scanner_lines(gray)
        
        # Speckle noise estimation
        metrics['speckle_noise'] = self._estimate_speckle_noise(gray)
        
        return metrics

    def _detect_noise_types(self, gray: np.ndarray, metrics: Dict[str, float]) -> List[NoiseType]:
        """Detect types of noise present in the image"""
        detected_types = []
        
        # JPEG artifacts
        if metrics['jpeg_artifacts'] > 0.3:
            detected_types.append(NoiseType.JPEG_ARTIFACTS)
        
        # Salt and pepper noise
        if metrics['salt_pepper_ratio'] > 0.02:
            detected_types.append(NoiseType.SALT_PEPPER)
        
        # Scanner lines
        if metrics['scanner_lines'] > 0.4:
            detected_types.append(NoiseType.SCANNER_LINES)
        
        # Speckle noise
        if metrics['speckle_noise'] > 0.3:
            detected_types.append(NoiseType.SPECKLE)
        
        # Gaussian noise (default for high std deviation)
        if metrics['std_deviation'] > 20 and len(detected_types) == 0:
            detected_types.append(NoiseType.GAUSSIAN)
        
        # Mixed noise
        if len(detected_types) > 2:
            detected_types.append(NoiseType.MIXED)
        
        return detected_types if detected_types else [NoiseType.UNKNOWN]

    def _get_dominant_noise_type(self, noise_types: List[NoiseType], 
                                metrics: Dict[str, float]) -> NoiseType:
        """Determine the dominant noise type"""
        if NoiseType.MIXED in noise_types:
            return NoiseType.MIXED
        
        # Score each noise type
        scores = {}
        for noise_type in noise_types:
            if noise_type == NoiseType.JPEG_ARTIFACTS:
                scores[noise_type] = metrics['jpeg_artifacts']
            elif noise_type == NoiseType.SALT_PEPPER:
                scores[noise_type] = metrics['salt_pepper_ratio'] * 10
            elif noise_type == NoiseType.SCANNER_LINES:
                scores[noise_type] = metrics['scanner_lines']
            elif noise_type == NoiseType.SPECKLE:
                scores[noise_type] = metrics['speckle_noise']
            elif noise_type == NoiseType.GAUSSIAN:
                scores[noise_type] = min(1.0, metrics['std_deviation'] / 50.0)
        
        if scores:
            return max(scores, key=scores.get)
        else:
            return NoiseType.UNKNOWN

    def _calculate_overall_noise_level(self, metrics: Dict[str, float]) -> float:
        """Calculate overall noise level combining multiple metrics"""
        # Weighted combination of noise indicators
        noise_indicators = [
            metrics['std_deviation'] / 50.0,  # Normalize std dev
            metrics['laplacian_variance'] / 1000.0,  # Normalize Laplacian variance
            metrics['gradient_std'] / 100.0,  # Normalize gradient std
            metrics['jpeg_artifacts'],
            metrics['salt_pepper_ratio'] * 10,
            metrics['speckle_noise']
        ]
        
        # Calculate weighted average
        weights = [0.3, 0.2, 0.2, 0.1, 0.1, 0.1]
        weighted_noise = sum(w * min(1.0, indicator) for w, indicator in zip(weights, noise_indicators))
        
        return min(1.0, weighted_noise)

    def _calculate_noise_confidence(self, metrics: Dict[str, float]) -> float:
        """Calculate confidence in noise detection"""
        # Base confidence on multiple consistent indicators
        indicators = [
            1.0 - abs(metrics['std_deviation'] / 50.0 - 0.5),  # Mid-range std dev = high confidence
            min(1.0, metrics['edge_density'] * 5),  # More edges = higher confidence
            metrics['texture_uniformity']  # More uniform = higher confidence
        ]
        
        return sum(indicators) / len(indicators)

    def _recommend_reduction_method(self,
                                  dominant_noise: NoiseType,
                                  noise_level: float,
                                  metrics: Dict[str, float]) -> NoiseReductionMethod:
        """Recommend optimal noise reduction method"""
        if dominant_noise == NoiseType.SALT_PEPPER:
            return NoiseReductionMethod.MEDIAN
        elif dominant_noise == NoiseType.JPEG_ARTIFACTS:
            return NoiseReductionMethod.NON_LOCAL_MEANS
        elif dominant_noise == NoiseType.GAUSSIAN:
            if noise_level > 0.6:
                return NoiseReductionMethod.NON_LOCAL_MEANS
            else:
                return NoiseReductionMethod.BILATERAL
        elif dominant_noise == NoiseType.SCANNER_LINES:
            return NoiseReductionMethod.MORPHOLOGICAL
        elif dominant_noise == NoiseType.MIXED:
            return NoiseReductionMethod.COMBINED
        else:
            return NoiseReductionMethod.BILATERAL

    def _apply_median_filter(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply median filtering"""
        kernel_size = self.median_params[strength]['kernel_size']
        
        if len(image.shape) == 3:
            # Process each channel separately
            filtered = np.zeros_like(image)
            for i in range(image.shape[2]):
                filtered[:, :, i] = cv2.medianBlur(image[:, :, i], kernel_size)
        else:
            filtered = cv2.medianBlur(image, kernel_size)
        
        return filtered

    def _apply_bilateral_filter(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply bilateral filtering"""
        params = self.bilateral_params[strength]
        
        if len(image.shape) == 3:
            filtered = cv2.bilateralFilter(image, params['d'], 
                                         params['sigma_color'], params['sigma_space'])
        else:
            filtered = cv2.bilateralFilter(image, params['d'],
                                         params['sigma_color'], params['sigma_space'])
        
        return filtered

    def _apply_nlm_filter(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply Non-Local Means filtering"""
        params = self.nlm_params[strength]
        
        if len(image.shape) == 3:
            filtered = cv2.fastNlMeansDenoisingColored(
                image, None, params['h'], params['h'],
                params['template_window_size'], params['search_window_size']
            )
        else:
            filtered = cv2.fastNlMeansDenoising(
                image, None, params['h'],
                params['template_window_size'], params['search_window_size']
            )
        
        return filtered

    def _apply_adaptive_median(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply adaptive median filtering"""
        max_kernel = 7 + (2 if strength == 'strong' else 0)
        
        if len(image.shape) == 3:
            filtered = np.zeros_like(image)
            for i in range(image.shape[2]):
                filtered[:, :, i] = self._adaptive_median_channel(image[:, :, i], max_kernel)
        else:
            filtered = self._adaptive_median_channel(image, max_kernel)
        
        return filtered

    def _adaptive_median_channel(self, channel: np.ndarray, max_kernel: int) -> np.ndarray:
        """Apply adaptive median to single channel"""
        filtered = channel.copy()
        h, w = channel.shape
        
        for i in range(1, h-1):
            for j in range(1, w-1):
                for k in range(3, max_kernel+1, 2):
                    if i < k//2 or j < k//2 or i >= h-k//2 or j >= w-k//2:
                        continue
                    
                    window = channel[i-k//2:i+k//2+1, j-k//2:j+k//2+1]
                    median = np.median(window)
                    min_val = np.min(window)
                    max_val = np.max(window)
                    
                    # Stage A
                    A1 = median - min_val
                    A2 = median - max_val
                    
                    if A1 > 0 and A2 < 0:
                        # Stage B
                        B1 = channel[i, j] - min_val
                        B2 = channel[i, j] - max_val
                        
                        if B1 > 0 and B2 < 0:
                            filtered[i, j] = channel[i, j]
                        else:
                            filtered[i, j] = median
                        break
                    else:
                        if k == max_kernel:
                            filtered[i, j] = median
        
        return filtered

    def _apply_morphological_noise_reduction(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply morphological noise reduction"""
        kernel_size = 3 if strength == 'light' else 5 if strength == 'medium' else 7
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        if len(image.shape) == 3:
            filtered = np.zeros_like(image)
            for i in range(image.shape[2]):
                # Opening followed by closing
                opened = cv2.morphologyEx(image[:, :, i], cv2.MORPH_OPEN, kernel)
                filtered[:, :, i] = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        else:
            opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)
            filtered = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)
        
        return filtered

    def _apply_combined_noise_reduction(self,
                                      image: np.ndarray,
                                      noise_analysis: NoiseAnalysis,
                                      strength: str) -> np.ndarray:
        """Apply combined noise reduction based on analysis"""
        result = image.copy()
        
        # Apply different methods based on detected noise types
        if NoiseType.SALT_PEPPER in noise_analysis.noise_types:
            result = self._apply_median_filter(result, 'light')
        
        if NoiseType.JPEG_ARTIFACTS in noise_analysis.noise_types:
            result = self._apply_nlm_filter(result, strength)
        elif NoiseType.GAUSSIAN in noise_analysis.noise_types:
            result = self._apply_bilateral_filter(result, strength)
        
        if NoiseType.SCANNER_LINES in noise_analysis.noise_types:
            result = self._apply_morphological_noise_reduction(result, 'light')
        
        return result

    def _estimate_noise_level(self, image: np.ndarray) -> float:
        """Estimate overall noise level in image"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        # Use Laplacian variance as noise estimate
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var() / 1000.0)  # Normalize

    def _calculate_quality_improvement(self, original: np.ndarray, processed: np.ndarray) -> float:
        """Calculate quality improvement score"""
        # Calculate PSNR
        mse = np.mean((original.astype(np.float32) - processed.astype(np.float32)) ** 2)
        if mse == 0:
            return 0.0
        
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
        return min(1.0, max(0.0, (psnr - 20) / 30.0))  # Normalize PSNR to 0-1

    def _calculate_texture_uniformity(self, gray: np.ndarray) -> float:
        """Calculate texture uniformity metric"""
        # Simple uniformity measure using local variance
        kernel = np.ones((9, 9), np.float32) / 81
        mean_img = cv2.filter2D(gray.astype(np.float32), -1, kernel)
        sqr_img = cv2.filter2D((gray.astype(np.float32))**2, -1, kernel)
        variance_img = sqr_img - mean_img**2
        
        return float(1.0 / (1.0 + variance_img.mean()))

    def _detect_jpeg_artifacts(self, color_image: np.ndarray) -> float:
        """Detect JPEG compression artifacts"""
        # Convert to YUV for JPEG artifact detection
        yuv = cv2.cvtColor(color_image, cv2.COLOR_RGB2YUV)
        y_channel = yuv[:, :, 0]
        
        # Detect 8x8 block artifacts
        h, w = y_channel.shape
        block_variance = 0
        block_count = 0
        
        for i in range(0, h-8, 8):
            for j in range(0, w-8, 8):
                block = y_channel[i:i+8, j:j+8]
                if block.shape == (8, 8):
                    block_variance += np.var(block)
                    block_count += 1
        
        if block_count > 0:
            avg_block_variance = block_variance / block_count
            return min(1.0, avg_block_variance / 500.0)  # Normalize
        
        return 0.0

    def _detect_salt_pepper_noise(self, gray: np.ndarray) -> float:
        """Detect salt and pepper noise"""
        # Count extreme values (0 and 255)
        total_pixels = gray.shape[0] * gray.shape[1]
        salt_pixels = np.sum(gray == 255)
        pepper_pixels = np.sum(gray == 0)
        
        return (salt_pixels + pepper_pixels) / total_pixels

    def _detect_scanner_lines(self, gray: np.ndarray) -> float:
        """Detect scanner line artifacts"""
        # Use Hough line transform to detect repetitive lines
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
        
        if lines is not None:
            # Count horizontal lines (scanner artifacts typically horizontal)
            horizontal_lines = 0
            for line in lines:
                rho, theta = line[0]
                if abs(theta) < np.pi/6 or abs(theta - np.pi) < np.pi/6:  # Near horizontal
                    horizontal_lines += 1
            
            return min(1.0, horizontal_lines / 10.0)  # Normalize
        
        return 0.0

    def _estimate_speckle_noise(self, gray: np.ndarray) -> float:
        """Estimate speckle noise level"""
        # Use coefficient of variation as speckle indicator
        mean_val = np.mean(gray)
        std_val = np.std(gray)
        
        if mean_val > 0:
            cv_value = std_val / mean_val
            return min(1.0, cv_value / 0.3)  # Normalize
        
        return 0.0

def reduce_document_noise(image_path: Union[str, Path],
                         method: NoiseReductionMethod = NoiseReductionMethod.COMBINED,
                         strength: str = 'medium') -> Tuple[Image.Image, NoiseReductionResult]:
    """
    Convenience function to reduce noise in a medical document image
    
    Args:
        image_path: Path to the image file
        method: Noise reduction method to use
        strength: Processing strength
        
    Returns:
        Tuple of processed PIL Image and noise reduction result
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Initialize reducer
        reducer = NoiseReducer()
        
        # Reduce noise
        processed_array, result = reducer.reduce_noise(image, method, strength=strength)
        
        # Convert back to PIL Image
        if len(processed_array.shape) == 3:
            processed_image = Image.fromarray(processed_array, 'RGB')
        else:
            processed_image = Image.fromarray(processed_array, 'L')
        
        return processed_image, result
        
    except Exception as e:
        raise ImageProcessingError(f"Failed to reduce noise in medical document: {str(e)}")