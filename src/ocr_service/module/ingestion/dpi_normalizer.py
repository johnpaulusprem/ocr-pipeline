"""
DPI estimation and normalization system for optimal OCR quality.
Targets 300-600 DPI range with intelligent scaling algorithms.
"""

import logging
import numpy as np
import cv2
from pathlib import Path
from typing import Union, Tuple, Optional, Dict, List
from dataclasses import dataclass
from PIL import Image, ImageOps
import math

from ...core.exceptions import (
    DocumentInvalidException, EngineFailureException, HealthcareOCRException
)
from ...shared.image_utils import load_image

logger = logging.getLogger(__name__)


@dataclass
class DPIEstimation:
    """Result of DPI estimation analysis"""
    estimated_dpi: int
    confidence: float
    method: str
    original_dimensions: Tuple[int, int]  # (width, height)
    analysis_notes: List[str]
    is_reliable: bool
    fallback_used: bool = False


@dataclass
class DPINormalizationResult:
    """Result of DPI normalization process"""
    original_dpi: int
    target_dpi: int
    final_dpi: int
    scaling_factor: float
    original_size: Tuple[int, int]
    final_size: Tuple[int, int]
    normalization_method: str
    quality_preserved: bool
    processing_time: float


class DPIEstimator:
    """
    Advanced DPI estimation using multiple techniques.
    Handles cases where DPI metadata is missing or unreliable.
    """
    
    def __init__(self):
        """Initialize DPI estimator with standard reference values"""
        # Standard document dimensions in inches (width, height)
        self.standard_formats = {
            'letter': (8.5, 11.0),
            'legal': (8.5, 14.0),
            'a4': (8.27, 11.69),
            'a3': (11.69, 16.54),
            'tabloid': (11.0, 17.0)
        }
        
        # Common medical form dimensions
        self.medical_formats = {
            'lab_report': (8.5, 11.0),
            'prescription': (8.5, 5.5),  # Half letter
            'insurance_form': (8.5, 11.0),
            'radiology': (8.27, 11.69),  # Often A4
            'fax': (8.27, 11.69)  # Standard fax
        }
        
        # DPI validation ranges
        self.valid_dpi_range = (50, 1200)
        self.common_dpi_values = [72, 96, 150, 200, 204, 300, 400, 600, 720, 1200]
        
        logger.debug("DPI estimator initialized with format standards")
    
    def estimate_dpi(self, image: Union[str, Path, np.ndarray, Image.Image],
                     document_type: Optional[str] = None) -> DPIEstimation:
        """
        Estimate DPI using multiple methods for maximum reliability
        
        Args:
            image: Input image (path, array, or PIL Image)
            document_type: Hint about document type for better estimation
            
        Returns:
            DPIEstimation with confidence score and method used
        """
        try:
            # Load and standardize image
            pil_image = load_image(image)
            
            analysis_notes = []
            
            # Method 1: Extract from metadata (most reliable when present)
            metadata_dpi, metadata_confidence = self._extract_metadata_dpi(pil_image)
            if metadata_dpi:
                analysis_notes.append(f"Metadata DPI: {metadata_dpi}")
                
                if self._validate_dpi(metadata_dpi):
                    return DPIEstimation(
                        estimated_dpi=metadata_dpi,
                        confidence=metadata_confidence,
                        method='metadata',
                        original_dimensions=pil_image.size,
                        analysis_notes=analysis_notes,
                        is_reliable=True
                    )
                else:
                    analysis_notes.append("Metadata DPI outside valid range")
            
            # Method 2: Format-based estimation
            format_dpi, format_confidence = self._estimate_by_format(
                pil_image, document_type
            )
            analysis_notes.append(f"Format-based DPI: {format_dpi}")
            
            # Method 3: Content analysis estimation
            content_dpi, content_confidence = self._estimate_by_content(pil_image)
            analysis_notes.append(f"Content analysis DPI: {content_dpi}")
            
            # Method 4: Statistical analysis of common values
            stat_dpi, stat_confidence = self._estimate_by_statistics(
                [metadata_dpi, format_dpi, content_dpi]
            )
            
            # Combine estimates with weighted confidence
            estimates = [
                (metadata_dpi, metadata_confidence * 1.0, 'metadata'),
                (format_dpi, format_confidence * 0.8, 'format'),
                (content_dpi, content_confidence * 0.6, 'content'),
                (stat_dpi, stat_confidence * 0.4, 'statistical')
            ]
            
            # Filter valid estimates
            valid_estimates = [
                (dpi, conf, method) for dpi, conf, method in estimates
                if dpi and self._validate_dpi(dpi) and conf > 0.3
            ]
            
            if not valid_estimates:
                # Fallback to common DPI values based on image size
                fallback_dpi = self._fallback_dpi_estimation(pil_image)
                analysis_notes.append(f"Using fallback DPI: {fallback_dpi}")
                
                return DPIEstimation(
                    estimated_dpi=fallback_dpi,
                    confidence=0.5,
                    method='fallback',
                    original_dimensions=pil_image.size,
                    analysis_notes=analysis_notes,
                    is_reliable=False,
                    fallback_used=True
                )
            
            # Select best estimate
            best_dpi, best_confidence, best_method = max(
                valid_estimates, key=lambda x: x[1]
            )
            
            # Cross-validate with other estimates
            final_confidence = self._cross_validate_estimates(
                best_dpi, valid_estimates, best_confidence
            )
            
            analysis_notes.append(f"Final estimate: {best_dpi} DPI (confidence: {final_confidence:.2f})")
            
            return DPIEstimation(
                estimated_dpi=best_dpi,
                confidence=final_confidence,
                method=best_method,
                original_dimensions=pil_image.size,
                analysis_notes=analysis_notes,
                is_reliable=final_confidence > 0.7
            )
            
        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise EngineFailureException(
                engine_name="dpi_estimator",
                message=f"DPI estimation failed: {str(e)}",
                context={"image_type": type(image).__name__}
            )

    def _extract_metadata_dpi(self, pil_image: Image.Image) -> Tuple[Optional[int], float]:
        """Extract DPI from image metadata"""
        try:
            # Check PIL info dict
            if hasattr(pil_image, 'info') and 'dpi' in pil_image.info:
                dpi_info = pil_image.info['dpi']
                
                if isinstance(dpi_info, (tuple, list)) and len(dpi_info) >= 2:
                    # Use average of X and Y DPI
                    avg_dpi = int((dpi_info[0] + dpi_info[1]) / 2)
                    confidence = 0.9 if abs(dpi_info[0] - dpi_info[1]) < 5 else 0.7
                    return avg_dpi, confidence
                elif isinstance(dpi_info, (int, float)):
                    return int(dpi_info), 0.9
            
            # Check EXIF data for resolution
            if hasattr(pil_image, '_getexif'):
                try:
                    exif = pil_image._getexif()
                    if exif:
                        x_res = exif.get(282)  # XResolution
                        y_res = exif.get(283)  # YResolution
                        res_unit = exif.get(296, 2)  # ResolutionUnit (2=inch, 3=cm)
                        
                        if x_res and y_res:
                            if isinstance(x_res, tuple):
                                x_dpi = x_res[0] / x_res[1]
                            else:
                                x_dpi = float(x_res)
                                
                            if isinstance(y_res, tuple):
                                y_dpi = y_res[0] / y_res[1]
                            else:
                                y_dpi = float(y_res)
                            
                            # Convert to DPI if needed
                            if res_unit == 3:  # cm -> inch
                                x_dpi *= 2.54
                                y_dpi *= 2.54
                            
                            avg_dpi = int((x_dpi + y_dpi) / 2)
                            confidence = 0.8
                            return avg_dpi, confidence
                except Exception:
                    pass
            
            return None, 0.0
            
        except Exception as e:
            logger.debug(f"Metadata DPI extraction failed: {e}")
            return None, 0.0
    
    def _estimate_by_format(self, pil_image: Image.Image, 
                           document_type: Optional[str] = None) -> Tuple[int, float]:
        """Estimate DPI based on standard document formats"""
        width, height = pil_image.size
        width_inch = width
        height_inch = height
        
        # Try different format assumptions
        candidates = []
        formats_to_check = self.medical_formats.copy()
        formats_to_check.update(self.standard_formats)
        
        # Prioritize based on document type hint
        if document_type and document_type in formats_to_check:
            format_size = formats_to_check[document_type]
            dpi_x = width / format_size[0]
            dpi_y = height / format_size[1]
            avg_dpi = int((dpi_x + dpi_y) / 2)
            
            if self._validate_dpi(avg_dpi):
                # High confidence for type-specific format match
                return avg_dpi, 0.9
        
        # Check all standard formats
        for format_name, (fmt_width, fmt_height) in formats_to_check.items():
            # Try both orientations
            orientations = [
                (fmt_width, fmt_height),  # Portrait
                (fmt_height, fmt_width)   # Landscape
            ]
            
            for orient_width, orient_height in orientations:
                dpi_x = width / orient_width
                dpi_y = height / orient_height
                
                # Check if DPI values are reasonable and consistent
                if (abs(dpi_x - dpi_y) / max(dpi_x, dpi_y) < 0.1 and  # Within 10%
                    self._validate_dpi(dpi_x)):
                    
                    avg_dpi = int((dpi_x + dpi_y) / 2)
                    
                    # Confidence based on how close to common DPI values
                    confidence = self._calculate_dpi_confidence(avg_dpi)
                    
                    candidates.append((avg_dpi, confidence, format_name))
        
        # Return best candidate
        if candidates:
            best_dpi, best_confidence, best_format = max(candidates, key=lambda x: x[1])
            logger.debug(f"Format estimation: {best_dpi} DPI ({best_format}, conf: {best_confidence:.2f})")
            return best_dpi, best_confidence
        
        return 300, 0.3  # Default fallback
    
    def _estimate_by_content(self, pil_image: Image.Image) -> Tuple[int, float]:
        """Estimate DPI based on content analysis (text size, line spacing)"""
        try:
            # Convert to grayscale for analysis
            if pil_image.mode != 'L':
                gray_image = pil_image.convert('L')
            else:
                gray_image = pil_image.copy()
            
            # Convert to numpy for OpenCV
            img_array = np.array(gray_image)
            
            # Estimate text line height (common indicator)
            line_height = self._estimate_text_line_height(img_array)
            
            if line_height > 0:
                # Typical text line heights at different DPI values
                # 12pt text ≈ 16-20 pixels at 300 DPI
                # Scale: 300 DPI → 16-20px, 150 DPI → 8-10px, etc.
                
                expected_line_heights = {
                    150: (8, 12),    # Low DPI
                    200: (11, 16),   # Fax quality
                    300: (16, 24),   # Standard
                    400: (21, 32),   # High quality
                    600: (32, 48)    # Very high quality
                }
                
                best_match = None
                best_score = 0
                
                for dpi, (min_height, max_height) in expected_line_heights.items():
                    if min_height <= line_height <= max_height:
                        # Score based on how centered in the range
                        center = (min_height + max_height) / 2
                        score = 1.0 - abs(line_height - center) / (max_height - min_height)
                        
                        if score > best_score:
                            best_score = score
                            best_match = dpi
                
                if best_match:
                    confidence = 0.4 + best_score * 0.4  # 0.4-0.8 range
                    logger.debug(f"Content analysis: {best_match} DPI based on line height {line_height}px")
                    return best_match, confidence
            
            # Fallback: analyze overall image characteristics
            return self._analyze_image_characteristics(img_array)
            
        except Exception as e:
            logger.debug(f"Content analysis failed: {e}")
            return 300, 0.2
    
    def _estimate_text_line_height(self, img_array: np.ndarray) -> float:
        """Estimate average text line height from image"""
        try:
            # Simple approach: analyze horizontal projection
            height, width = img_array.shape
            
            # Binarize image
            _, binary = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            # Invert so text is white
            binary = cv2.bitwise_not(binary)
            
            # Horizontal projection (sum of white pixels per row)
            horizontal_proj = np.sum(binary, axis=1)
            
            # Find peaks (text lines) - simplified peak detection without scipy
            # Use a simple peak detection algorithm
            peaks = []
            threshold = np.max(horizontal_proj) * 0.3
            
            for i in range(1, len(horizontal_proj) - 1):
                if (horizontal_proj[i] > threshold and 
                    horizontal_proj[i] > horizontal_proj[i-1] and 
                    horizontal_proj[i] > horizontal_proj[i+1]):
                    peaks.append(i)
            
            if len(peaks) > 1:
                # Calculate average distance between peaks
                distances = np.diff(peaks)
                avg_line_spacing = np.mean(distances)
                
                # Line height is typically 70-80% of line spacing
                estimated_line_height = avg_line_spacing * 0.75
                return float(estimated_line_height)
                
        except Exception:
            pass
        
        return 0.0
    
    def _analyze_image_characteristics(self, img_array: np.ndarray) -> Tuple[int, float]:
        """Analyze general image characteristics to estimate DPI"""
        height, width = img_array.shape
        
        # Very basic heuristics based on image size
        if width > 3000 or height > 3000:
            return 600, 0.3  # Large images often high DPI
        elif width > 2000 or height > 2000:
            return 300, 0.3  # Medium images
        elif width > 1000 or height > 1000:
            return 200, 0.3  # Smaller images
        else:
            return 150, 0.3  # Very small images
    
    def _estimate_by_statistics(self, estimates: List[Optional[int]]) -> Tuple[int, float]:
        """Statistical analysis of estimates to find consensus"""
        valid_estimates = [est for est in estimates if est and self._validate_dpi(est)]
        
        if not valid_estimates:
            return 300, 0.2
        
        if len(valid_estimates) == 1:
            return valid_estimates[0], 0.5
        
        # Look for consensus
        estimate_array = np.array(valid_estimates)
        std_dev = np.std(estimate_array)
        mean_est = np.mean(estimate_array)
        
        if std_dev < mean_est * 0.1:  # Low variance = high confidence
            confidence = 0.8
        elif std_dev < mean_est * 0.2:  # Medium variance
            confidence = 0.6
        else:  # High variance
            confidence = 0.3
        
        # Return closest common DPI value
        closest_dpi = min(self.common_dpi_values, key=lambda x: abs(x - mean_est))
        return closest_dpi, confidence
    
    def _validate_dpi(self, dpi: int) -> bool:
        """Validate if DPI value is reasonable"""
        return self.valid_dpi_range[0] <= dpi <= self.valid_dpi_range[1]
    
    def _calculate_dpi_confidence(self, dpi: int) -> float:
        """Calculate confidence based on how close DPI is to common values"""
        distances = [abs(dpi - common) for common in self.common_dpi_values]
        min_distance = min(distances)
        
        # Higher confidence for exact matches with common values
        if min_distance == 0:
            return 0.9
        elif min_distance <= 10:
            return 0.7
        elif min_distance <= 25:
            return 0.5
        else:
            return 0.3
    
    def _cross_validate_estimates(self, best_dpi: int, 
                                estimates: List[Tuple[int, float, str]],
                                base_confidence: float) -> float:
        """Cross-validate estimate with others to adjust confidence"""
        if len(estimates) <= 1:
            return base_confidence
        
        # Check how many estimates are close to the best one
        close_estimates = [
            est for est in estimates 
            if abs(est[0] - best_dpi) <= max(20, best_dpi * 0.1)
        ]
        
        agreement_ratio = len(close_estimates) / len(estimates)
        
        # Adjust confidence based on agreement
        confidence_multiplier = 0.5 + agreement_ratio * 0.5
        return min(base_confidence * confidence_multiplier, 0.95)
    
    def _fallback_dpi_estimation(self, pil_image: Image.Image) -> int:
        """Last resort DPI estimation based on image size patterns"""
        width, height = pil_image.size
        total_pixels = width * height
        
        # Common document size patterns
        if total_pixels > 6_000_000:  # Very large
            return 600
        elif total_pixels > 3_000_000:  # Large
            return 400
        elif total_pixels > 1_500_000:  # Medium
            return 300
        elif total_pixels > 800_000:   # Small
            return 200
        else:  # Very small
            return 150


class DPINormalizer:
    """
    DPI normalization system for optimal OCR quality.
    Targets 300-600 DPI range with quality preservation.
    """
    
    def __init__(self, 
                 target_dpi: int = 300,
                 max_dpi: int = 600,
                 min_dpi: int = 150):
        """
        Initialize DPI normalizer
        
        Args:
            target_dpi: Preferred target DPI
            max_dpi: Maximum DPI (downsample above this)
            min_dpi: Minimum DPI (upsample below this)
        """
        self.target_dpi = target_dpi
        self.max_dpi = max_dpi
        self.min_dpi = min_dpi
        
        self.dpi_estimator = DPIEstimator()
        
        logger.info(f"DPI normalizer: target={target_dpi}, range=[{min_dpi}, {max_dpi}]")
    
    def normalize_dpi(self, 
                      image: Union[str, Path, np.ndarray, Image.Image],
                      estimated_dpi: Optional[int] = None,
                      document_type: Optional[str] = None) -> Tuple[Image.Image, DPINormalizationResult]:
        """
        Normalize image DPI for optimal OCR quality
        
        Args:
            image: Input image
            estimated_dpi: Pre-estimated DPI (will estimate if None)
            document_type: Document type hint for better estimation
            
        Returns:
            Tuple of (normalized_image, normalization_result)
        """
        import time
        start_time = time.time()
        
        try:
            # Load image
            pil_image = load_image(image)
            original_size = pil_image.size
            
            # Estimate DPI if not provided
            if estimated_dpi is None:
                estimation = self.dpi_estimator.estimate_dpi(pil_image, document_type)
                estimated_dpi = estimation.estimated_dpi
                logger.debug(f"Estimated DPI: {estimated_dpi} (confidence: {estimation.confidence:.2f})")
            
            # Determine if normalization is needed
            if self.min_dpi <= estimated_dpi <= self.max_dpi:
                # DPI is in acceptable range
                processing_time = time.time() - start_time
                return pil_image, DPINormalizationResult(
                    original_dpi=estimated_dpi,
                    target_dpi=estimated_dpi,
                    final_dpi=estimated_dpi,
                    scaling_factor=1.0,
                    original_size=original_size,
                    final_size=original_size,
                    normalization_method='no_scaling',
                    quality_preserved=True,
                    processing_time=processing_time
                )
            
            # Calculate target DPI and scaling
            if estimated_dpi < self.min_dpi:
                # Upscale
                final_dpi = self.target_dpi
                scaling_factor = final_dpi / estimated_dpi
                method = 'upscale'
            else:  # estimated_dpi > self.max_dpi
                # Downscale  
                final_dpi = self.max_dpi
                scaling_factor = final_dpi / estimated_dpi
                method = 'downscale'
            
            logger.info(f"DPI normalization: {estimated_dpi} → {final_dpi} DPI (scale: {scaling_factor:.2f})")
            
            # Perform scaling
            normalized_image = self._scale_image(pil_image, scaling_factor, method)
            
            processing_time = time.time() - start_time
            
            return normalized_image, DPINormalizationResult(
                original_dpi=estimated_dpi,
                target_dpi=self.target_dpi,
                final_dpi=final_dpi,
                scaling_factor=scaling_factor,
                original_size=original_size,
                final_size=normalized_image.size,
                normalization_method=method,
                quality_preserved=self._assess_quality_preservation(scaling_factor),
                processing_time=processing_time
            )
            
        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise EngineFailureException(
                engine_name="dpi_normalizer",
                message=f"DPI normalization failed: {str(e)}",
                context={"original_dpi": estimated_dpi}
            )
    
    def _scale_image(self, pil_image: Image.Image, 
                    scaling_factor: float, method: str) -> Image.Image:
        """Scale image with optimal quality preservation"""
        
        original_width, original_height = pil_image.size
        new_width = int(original_width * scaling_factor)
        new_height = int(original_height * scaling_factor)
        
        # Select resampling method based on scaling type
        if method == 'upscale':
            # For upscaling, use high-quality interpolation
            if scaling_factor > 2.0:
                # Large upscaling - use Lanczos for sharpness
                resample = Image.LANCZOS
            else:
                # Moderate upscaling - bicubic for smoothness
                resample = Image.BICUBIC
                
        else:  # downscale
            # For downscaling, use antialiasing
            if scaling_factor < 0.5:
                # Significant downscaling - use area averaging
                resample = Image.LANCZOS
            else:
                # Moderate downscaling - use bicubic
                resample = Image.BICUBIC
        
        # Perform scaling
        scaled_image = pil_image.resize(
            (new_width, new_height), 
            resample=resample
        )
        
        # Update DPI metadata
        if hasattr(scaled_image, 'info'):
            # Calculate final DPI based on scaling
            if 'dpi' in scaled_image.info:
                original_dpi = scaled_image.info['dpi']
                if isinstance(original_dpi, (tuple, list)):
                    new_dpi = (int(original_dpi[0] * scaling_factor), 
                              int(original_dpi[1] * scaling_factor))
                else:
                    new_dpi = int(original_dpi * scaling_factor)
                scaled_image.info['dpi'] = new_dpi
        
        logger.debug(f"Scaled image: {original_width}x{original_height} → {new_width}x{new_height}")
        
        return scaled_image
    
    def _assess_quality_preservation(self, scaling_factor: float) -> bool:
        """Assess if quality is likely preserved after scaling"""
        # Conservative thresholds for quality assessment
        return 0.5 <= scaling_factor <= 2.0


def create_dpi_normalizer(target_dpi: int = 300) -> DPINormalizer:
    """Factory function to create DPI normalizer"""
    return DPINormalizer(target_dpi=target_dpi)


def create_dpi_estimator() -> DPIEstimator:
    """Factory function to create DPI estimator"""
    return DPIEstimator()