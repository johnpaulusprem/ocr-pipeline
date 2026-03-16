"""
Image Enhancement Module for Healthcare OCR
Provides advanced deblur/sharpen capabilities using unsharp mask and Wiener filters.
Optimized for medical document quality improvement.
"""

import logging
from typing import Union, Optional, Tuple, Dict, Any
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from enum import Enum

from ..exceptions import ImageProcessingError, ValidationError
from ..types import ProcessingResult

# Configure logging
logger = logging.getLogger(__name__)

class EnhancementMethod(Enum):
    UNSHARP_MASK = "unsharp_mask"
    WIENER_FILTER = "wiener_filter"
    GAUSSIAN_SHARPEN = "gaussian_sharpen"
    LAPLACIAN_SHARPEN = "laplacian_sharpen"
    COMBINED = "combined"

class BlurType(Enum):
    MOTION_BLUR = "motion"
    GAUSSIAN_BLUR = "gaussian"
    DEFOCUS_BLUR = "defocus"
    UNKNOWN = "unknown"

@dataclass
class BlurAnalysis:
    """Results of blur detection analysis"""
    blur_detected: bool
    blur_severity: float  # 0.0 = no blur, 1.0 = severe blur
    blur_type: BlurType
    confidence: float
    recommended_method: EnhancementMethod
    analysis_details: Dict[str, Any]

@dataclass
class EnhancementResult:
    """Results of image enhancement processing"""
    method_used: EnhancementMethod
    enhancement_applied: bool
    quality_improvement: float  # Quality improvement score
    sharpness_score: float
    processing_time: float
    parameters_used: Dict[str, Any]
    confidence: float

class ImageEnhancer:
    """
    Advanced image enhancement processor for healthcare documents.
    Implements multiple sharpening and deblurring techniques.
    """

    def __init__(self):
        """Initialize the image enhancer"""
        self.logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        
        # Enhancement parameters
        self.unsharp_params = {
            'light': {'sigma': 1.0, 'amount': 0.5, 'threshold': 0},
            'medium': {'sigma': 1.5, 'amount': 1.0, 'threshold': 0},
            'strong': {'sigma': 2.0, 'amount': 1.5, 'threshold': 0}
        }
        
        self.wiener_params = {
            'noise_variance': 0.01,
            'psf_size': 15
        }

    def analyze_blur(self, image: Union[np.ndarray, Image.Image]) -> BlurAnalysis:
        """
        Analyze image for blur characteristics
        
        Args:
            image: Input image to analyze
            
        Returns:
            BlurAnalysis: Comprehensive blur analysis results
            
        Raises:
            ImageProcessingError: If blur analysis fails
        """
        try:
            # Convert to numpy array if needed
            if isinstance(image, Image.Image):
                image_array = np.array(image.convert('L'))
            else:
                image_array = image.copy()
                
            if len(image_array.shape) == 3:
                image_array = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY)
                
            # Calculate various blur metrics
            blur_metrics = self._calculate_blur_metrics(image_array)
            
            # Determine blur type and severity
            blur_type = self._classify_blur_type(image_array, blur_metrics)
            blur_severity = blur_metrics['variance_of_laplacian_normalized']
            
            # Blur detection threshold
            blur_detected = blur_severity < 0.3
            
            # Calculate confidence based on multiple metrics
            confidence = self._calculate_blur_confidence(blur_metrics)
            
            # Recommend enhancement method
            recommended_method = self._recommend_enhancement_method(
                blur_severity, blur_type, blur_metrics
            )
            
            analysis_result = BlurAnalysis(
                blur_detected=blur_detected,
                blur_severity=blur_severity,
                blur_type=blur_type,
                confidence=confidence,
                recommended_method=recommended_method,
                analysis_details=blur_metrics
            )
            
            self.logger.debug(f"Blur analysis completed: blur_detected={blur_detected}, "
                            f"severity={blur_severity:.3f}, type={blur_type.value}")
            
            return analysis_result
            
        except Exception as e:
            raise ImageProcessingError(f"Blur analysis failed: {str(e)}")

    def enhance_image(self, 
                     image: Union[np.ndarray, Image.Image],
                     method: EnhancementMethod = EnhancementMethod.COMBINED,
                     blur_analysis: Optional[BlurAnalysis] = None,
                     strength: str = 'medium') -> Tuple[np.ndarray, EnhancementResult]:
        """
        Enhance image using specified method
        
        Args:
            image: Input image to enhance
            method: Enhancement method to use
            blur_analysis: Pre-computed blur analysis (optional)
            strength: Enhancement strength ('light', 'medium', 'strong')
            
        Returns:
            Tuple of enhanced image and enhancement result
            
        Raises:
            ImageProcessingError: If enhancement fails
            ValidationError: If parameters are invalid
        """
        try:
            import time
            start_time = time.time()
            
            # Convert to numpy array if needed
            if isinstance(image, Image.Image):
                image_array = np.array(image)
                original_mode = image.mode
            else:
                image_array = image.copy()
                original_mode = 'RGB' if len(image_array.shape) == 3 else 'L'
            
            # Analyze blur if not provided
            if blur_analysis is None:
                blur_analysis = self.analyze_blur(image_array)
            
            # Calculate original sharpness
            original_sharpness = self._calculate_sharpness(image_array)
            
            # Apply enhancement based on method
            if method == EnhancementMethod.UNSHARP_MASK:
                enhanced_array = self._apply_unsharp_mask(image_array, strength)
                parameters = self.unsharp_params[strength]
            elif method == EnhancementMethod.WIENER_FILTER:
                enhanced_array = self._apply_wiener_filter(image_array, blur_analysis)
                parameters = self.wiener_params.copy()
            elif method == EnhancementMethod.GAUSSIAN_SHARPEN:
                enhanced_array = self._apply_gaussian_sharpen(image_array, strength)
                parameters = {'sigma': 1.0 + (0.5 if strength == 'strong' else 0)}
            elif method == EnhancementMethod.LAPLACIAN_SHARPEN:
                enhanced_array = self._apply_laplacian_sharpen(image_array, strength)
                parameters = {'kernel_type': '8-connected'}
            elif method == EnhancementMethod.COMBINED:
                enhanced_array = self._apply_combined_enhancement(
                    image_array, blur_analysis, strength
                )
                parameters = {'combined_method': True, 'strength': strength}
            else:
                raise ValidationError(f"Unsupported enhancement method: {method}")
            
            # Calculate enhanced sharpness
            enhanced_sharpness = self._calculate_sharpness(enhanced_array)
            
            # Calculate quality improvement
            quality_improvement = (enhanced_sharpness - original_sharpness) / max(original_sharpness, 1e-6)
            
            # Calculate confidence
            confidence = min(1.0, max(0.0, quality_improvement + 0.5))
            
            processing_time = time.time() - start_time
            
            result = EnhancementResult(
                method_used=method,
                enhancement_applied=quality_improvement > 0.05,
                quality_improvement=quality_improvement,
                sharpness_score=enhanced_sharpness,
                processing_time=processing_time,
                parameters_used=parameters,
                confidence=confidence
            )
            
            self.logger.info(f"Enhancement completed: method={method.value}, "
                           f"improvement={quality_improvement:.3f}")
            
            return enhanced_array, result
            
        except Exception as e:
            raise ImageProcessingError(f"Image enhancement failed: {str(e)}")

    def _calculate_blur_metrics(self, image: np.ndarray) -> Dict[str, float]:
        """Calculate comprehensive blur metrics"""
        metrics = {}
        
        # Variance of Laplacian (primary blur metric)
        laplacian = cv2.Laplacian(image, cv2.CV_64F)
        metrics['variance_of_laplacian'] = laplacian.var()
        metrics['variance_of_laplacian_normalized'] = min(1.0, laplacian.var() / 1000.0)
        
        # Gradient magnitude
        grad_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        grad_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        metrics['gradient_mean'] = grad_magnitude.mean()
        metrics['gradient_std'] = grad_magnitude.std()
        
        # FFT-based blur detection
        f_transform = np.fft.fft2(image)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.log(np.abs(f_shift) + 1)
        
        # High frequency content
        h, w = image.shape
        center_x, center_y = w // 2, h // 2
        radius = min(center_x, center_y) // 3
        
        y, x = np.ogrid[:h, :w]
        mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
        
        low_freq = magnitude_spectrum[mask].mean()
        high_freq = magnitude_spectrum[~mask].mean()
        
        metrics['high_freq_ratio'] = high_freq / max(low_freq, 1e-6)
        
        # Brenner gradient
        brenner = 0
        for i in range(image.shape[0] - 2):
            for j in range(image.shape[1]):
                brenner += (int(image[i+2, j]) - int(image[i, j]))**2
        metrics['brenner_gradient'] = brenner / (image.shape[0] * image.shape[1])
        
        return metrics

    def _classify_blur_type(self, image: np.ndarray, metrics: Dict[str, float]) -> BlurType:
        """Classify the type of blur present in the image"""
        # Simple heuristic classification
        gradient_ratio = metrics['gradient_std'] / max(metrics['gradient_mean'], 1e-6)
        
        if gradient_ratio > 1.5:
            return BlurType.MOTION_BLUR
        elif metrics['high_freq_ratio'] < 0.3:
            return BlurType.GAUSSIAN_BLUR
        elif metrics['variance_of_laplacian_normalized'] < 0.2:
            return BlurType.DEFOCUS_BLUR
        else:
            return BlurType.UNKNOWN

    def _calculate_blur_confidence(self, metrics: Dict[str, float]) -> float:
        """Calculate confidence in blur detection"""
        # Combine multiple metrics for confidence calculation
        laplacian_conf = 1.0 - abs(metrics['variance_of_laplacian_normalized'] - 0.3)
        gradient_conf = min(1.0, metrics['gradient_mean'] / 100.0)
        freq_conf = min(1.0, metrics['high_freq_ratio'])
        
        return (laplacian_conf + gradient_conf + freq_conf) / 3.0

    def _recommend_enhancement_method(self, 
                                    blur_severity: float,
                                    blur_type: BlurType,
                                    metrics: Dict[str, float]) -> EnhancementMethod:
        """Recommend optimal enhancement method based on analysis"""
        if blur_severity < 0.2:  # Severe blur
            if blur_type == BlurType.MOTION_BLUR:
                return EnhancementMethod.WIENER_FILTER
            elif blur_type == BlurType.GAUSSIAN_BLUR:
                return EnhancementMethod.UNSHARP_MASK
            else:
                return EnhancementMethod.COMBINED
        elif blur_severity < 0.4:  # Moderate blur
            return EnhancementMethod.UNSHARP_MASK
        else:  # Light blur or sharp
            return EnhancementMethod.GAUSSIAN_SHARPEN

    def _apply_unsharp_mask(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply unsharp mask sharpening"""
        params = self.unsharp_params[strength]
        
        if len(image.shape) == 3:
            # Process each channel separately
            enhanced = np.zeros_like(image)
            for i in range(image.shape[2]):
                enhanced[:, :, i] = self._unsharp_mask_channel(
                    image[:, :, i], params['sigma'], params['amount'], params['threshold']
                )
        else:
            enhanced = self._unsharp_mask_channel(
                image, params['sigma'], params['amount'], params['threshold']
            )
        
        return enhanced

    def _unsharp_mask_channel(self, channel: np.ndarray, sigma: float, 
                            amount: float, threshold: int) -> np.ndarray:
        """Apply unsharp mask to single channel"""
        # Create Gaussian blur
        blurred = cv2.GaussianBlur(channel, (0, 0), sigma)
        
        # Calculate mask
        mask = channel.astype(np.float32) - blurred.astype(np.float32)
        
        # Apply threshold
        if threshold > 0:
            mask = np.where(np.abs(mask) > threshold, mask, 0)
        
        # Apply amount and add back to original
        sharpened = channel.astype(np.float32) + amount * mask
        
        # Clip to valid range
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def _apply_wiener_filter(self, image: np.ndarray, blur_analysis: BlurAnalysis) -> np.ndarray:
        """Apply Wiener filter deblurring (simplified implementation)"""
        # Convert to grayscale for processing
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            is_color = True
        else:
            gray = image.copy()
            is_color = False
        
        # Simple Wiener-like filter using frequency domain
        # FFT
        f_transform = np.fft.fft2(gray.astype(np.float32))
        f_shift = np.fft.fftshift(f_transform)
        
        # Create simple PSF (Point Spread Function)
        psf_size = self.wiener_params['psf_size']
        h, w = gray.shape
        psf = np.zeros((h, w))
        center_h, center_w = h // 2, w // 2
        psf[center_h-psf_size//2:center_h+psf_size//2,
            center_w-psf_size//2:center_w+psf_size//2] = 1.0 / (psf_size * psf_size)
        
        psf_fft = np.fft.fft2(psf)
        psf_fft_shift = np.fft.fftshift(psf_fft)
        
        # Wiener filter
        noise_var = self.wiener_params['noise_variance']
        psf_conj = np.conj(psf_fft_shift)
        psf_mag_sq = np.abs(psf_fft_shift) ** 2
        
        wiener_filter = psf_conj / (psf_mag_sq + noise_var)
        
        # Apply filter
        restored_fft = f_shift * wiener_filter
        restored_shift = np.fft.ifftshift(restored_fft)
        restored = np.real(np.fft.ifft2(restored_shift))
        
        # Normalize and convert back
        restored = np.clip(restored, 0, 255).astype(np.uint8)
        
        if is_color:
            # Apply same enhancement to color channels
            enhanced = image.copy()
            factor = restored.astype(np.float32) / np.maximum(gray.astype(np.float32), 1)
            for i in range(3):
                enhanced[:, :, i] = np.clip(
                    image[:, :, i].astype(np.float32) * factor, 0, 255
                ).astype(np.uint8)
            return enhanced
        else:
            return restored

    def _apply_gaussian_sharpen(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply Gaussian-based sharpening"""
        sigma = 1.0 + (0.5 if strength == 'strong' else 0.0)
        
        if len(image.shape) == 3:
            enhanced = np.zeros_like(image)
            for i in range(image.shape[2]):
                blurred = cv2.GaussianBlur(image[:, :, i], (0, 0), sigma)
                enhanced[:, :, i] = cv2.addWeighted(image[:, :, i], 1.5, blurred, -0.5, 0)
        else:
            blurred = cv2.GaussianBlur(image, (0, 0), sigma)
            enhanced = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
        
        return np.clip(enhanced, 0, 255).astype(np.uint8)

    def _apply_laplacian_sharpen(self, image: np.ndarray, strength: str) -> np.ndarray:
        """Apply Laplacian-based sharpening"""
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]) if strength != 'strong' else \
                 np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
        
        if len(image.shape) == 3:
            enhanced = np.zeros_like(image)
            for i in range(image.shape[2]):
                enhanced[:, :, i] = cv2.filter2D(image[:, :, i], -1, kernel)
        else:
            enhanced = cv2.filter2D(image, -1, kernel)
        
        return np.clip(enhanced, 0, 255).astype(np.uint8)

    def _apply_combined_enhancement(self, 
                                  image: np.ndarray,
                                  blur_analysis: BlurAnalysis,
                                  strength: str) -> np.ndarray:
        """Apply combined enhancement method based on blur analysis"""
        if blur_analysis.blur_severity < 0.3:
            # Use Wiener filter for severe blur
            temp_result = self._apply_wiener_filter(image, blur_analysis)
            # Follow with light unsharp mask
            return self._apply_unsharp_mask(temp_result, 'light')
        else:
            # Use unsharp mask for moderate blur
            return self._apply_unsharp_mask(image, strength)

    def _calculate_sharpness(self, image: np.ndarray) -> float:
        """Calculate image sharpness using Laplacian variance"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())

def enhance_medical_document(image_path: Union[str, Path],
                           method: EnhancementMethod = EnhancementMethod.COMBINED,
                           strength: str = 'medium') -> Tuple[Image.Image, EnhancementResult]:
    """
    Convenience function to enhance a medical document image
    
    Args:
        image_path: Path to the image file
        method: Enhancement method to use
        strength: Enhancement strength
        
    Returns:
        Tuple of enhanced PIL Image and enhancement result
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Initialize enhancer
        enhancer = ImageEnhancer()
        
        # Enhance image
        enhanced_array, result = enhancer.enhance_image(image, method, strength=strength)
        
        # Convert back to PIL Image
        if len(enhanced_array.shape) == 3:
            enhanced_image = Image.fromarray(enhanced_array, 'RGB')
        else:
            enhanced_image = Image.fromarray(enhanced_array, 'L')
        
        return enhanced_image, result
        
    except Exception as e:
        raise ImageProcessingError(f"Failed to enhance medical document: {str(e)}")