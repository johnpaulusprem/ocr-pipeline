"""
Advanced Background Cleaner for Medical Documents
Handles watermarks, stamps, bleed-through, and other background artifacts
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List, Dict, Union
import logging
from pathlib import Path
from dataclasses import dataclass
from enum import Enum

logger = logging.getLogger(__name__)


class ArtifactType(Enum):
    """Types of background artifacts that can be detected and removed"""
    WATERMARK = "watermark"
    STAMP = "stamp"
    BLEED_THROUGH = "bleed_through"
    BACKGROUND_PATTERN = "background_pattern"
    NOISE = "noise"
    SHADOW = "shadow"


@dataclass
class CleaningResult:
    """Result of background cleaning operation"""
    cleaned_image: np.ndarray
    artifacts_detected: List[ArtifactType]
    confidence_score: float
    metadata: Dict[str, any]


class BackgroundCleaner:
    """Advanced background cleaner for medical documents with artifacts removal"""

    def __init__(self,
                 aggressive_mode: bool = False,
                 preserve_faint_text: bool = True,
                 debug_mode: bool = False):
        """
        Initialize background cleaner

        Args:
            aggressive_mode: Use more aggressive cleaning (may remove some text)
            preserve_faint_text: Try to preserve very faint but legitimate text
            debug_mode: Save intermediate processing steps for debugging
        """
        self.aggressive_mode = aggressive_mode
        self.preserve_faint_text = preserve_faint_text
        self.debug_mode = debug_mode

        # Thresholds and parameters
        self.watermark_threshold = 0.3  # Transparency threshold for watermarks
        self.bleed_threshold = 0.4      # Intensity threshold for bleed-through
        self.stamp_min_area = 500       # Minimum area for stamp detection
        self.noise_kernel_size = 3      # Kernel size for noise removal

    def clean_background(self, image: np.ndarray) -> CleaningResult:
        """
        Comprehensive background cleaning pipeline

        Args:
            image: Input image (grayscale or color)

        Returns:
            CleaningResult with cleaned image and metadata
        """
        try:
            # Convert to grayscale if needed
            if len(image.shape) == 3:
                gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                original_color = image.copy()
            else:
                gray_image = image.copy()
                original_color = None

            original_image = gray_image.copy()
            artifacts_detected = []
            metadata = {}

            logger.info("Starting comprehensive background cleaning")

            # Stage 1: Remove watermarks
            cleaned_image, watermark_detected = self._remove_watermarks(gray_image)
            if watermark_detected:
                artifacts_detected.append(ArtifactType.WATERMARK)
                logger.debug("Watermark artifacts detected and removed")

            # Stage 2: Remove stamps and seals
            cleaned_image, stamp_detected = self._remove_stamps(cleaned_image, original_color)
            if stamp_detected:
                artifacts_detected.append(ArtifactType.STAMP)
                logger.debug("Stamp artifacts detected and removed")

            # Stage 3: Remove bleed-through from reverse side
            cleaned_image, bleed_detected = self._remove_bleed_through(cleaned_image)
            if bleed_detected:
                artifacts_detected.append(ArtifactType.BLEED_THROUGH)
                logger.debug("Bleed-through artifacts detected and removed")

            # Stage 4: Remove background patterns and textures
            cleaned_image, pattern_detected = self._remove_background_patterns(cleaned_image)
            if pattern_detected:
                artifacts_detected.append(ArtifactType.BACKGROUND_PATTERN)
                logger.debug("Background pattern artifacts detected and removed")

            # Stage 5: Remove shadows and uneven illumination
            cleaned_image, shadow_detected = self._remove_shadows(cleaned_image)
            if shadow_detected:
                artifacts_detected.append(ArtifactType.SHADOW)
                logger.debug("Shadow artifacts detected and removed")

            # Stage 6: Final noise cleanup
            cleaned_image = self._final_noise_cleanup(cleaned_image)
            artifacts_detected.append(ArtifactType.NOISE)

            # Calculate confidence score
            confidence = self._calculate_cleaning_confidence(original_image, cleaned_image)

            # Prepare metadata
            metadata = {
                'original_mean_intensity': float(np.mean(original_image)),
                'cleaned_mean_intensity': float(np.mean(cleaned_image)),
                'artifacts_removed': len(artifacts_detected),
                'processing_stages': 6,
                'aggressive_mode': self.aggressive_mode,
                'preserve_faint_text': self.preserve_faint_text
            }

            logger.info(f"Background cleaning completed. Confidence: {confidence:.2f}, Artifacts: {len(artifacts_detected)}")

            return CleaningResult(
                cleaned_image=cleaned_image,
                artifacts_detected=artifacts_detected,
                confidence_score=confidence,
                metadata=metadata
            )

        except Exception as e:
            logger.error(f"Background cleaning failed: {str(e)}")
            # Return original image with minimal processing
            return CleaningResult(
                cleaned_image=gray_image if len(image.shape) == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                artifacts_detected=[],
                confidence_score=0.0,
                metadata={'error': str(e)}
            )

    def _remove_watermarks(self, image: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Remove transparent watermarks and logos"""
        try:
            # Method 1: Detect low-contrast overlays
            # Apply morphological operations to separate foreground text from background
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

            # Create a mask for text regions (high contrast areas)
            text_mask = cv2.adaptiveThreshold(
                image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
            )

            # Dilate text mask to include nearby regions
            text_mask = cv2.dilate(text_mask, kernel, iterations=1)

            # Method 2: Background subtraction using morphological opening
            # Large kernel to capture background elements
            large_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
            background = cv2.morphologyEx(image, cv2.MORPH_OPEN, large_kernel)

            # Subtract background to remove watermarks
            foreground = cv2.absdiff(image, background)

            # Method 3: Frequency domain filtering for periodic watermarks
            # Apply FFT to detect repeating patterns
            f_transform = np.fft.fft2(image)
            f_shift = np.fft.fftshift(f_transform)
            magnitude_spectrum = np.log(np.abs(f_shift) + 1)

            # Detect if there are strong periodic components (watermarks)
            has_watermark = self._detect_periodic_patterns(magnitude_spectrum)

            if has_watermark:
                # Apply frequency domain filtering
                filtered = self._filter_periodic_noise(f_shift, image.shape)
                cleaned = np.real(np.fft.ifft2(np.fft.ifftshift(filtered)))
                cleaned = np.clip(cleaned, 0, 255).astype(np.uint8)
            else:
                # Use spatial domain methods
                cleaned = cv2.addWeighted(image, 0.7, foreground, 0.3, 0)

            # Preserve text regions
            if self.preserve_faint_text:
                cleaned = np.where(text_mask == 0, cleaned, image)

            return cleaned, has_watermark

        except Exception as e:
            logger.warning(f"Watermark removal failed: {e}")
            return image, False

    def _remove_stamps(self, image: np.ndarray, original_color: Optional[np.ndarray] = None) -> Tuple[np.ndarray, bool]:
        """Remove stamps, seals, and colored markings"""
        try:
            stamp_detected = False
            cleaned = image.copy()

            # Method 1: Color-based stamp detection (if color image available)
            if original_color is not None:
                cleaned, color_stamp_detected = self._remove_colored_stamps(image, original_color)
                stamp_detected = stamp_detected or color_stamp_detected

            # Method 2: Shape-based stamp detection (circular/rectangular patterns)
            contours, _ = cv2.findContours(
                cv2.adaptiveThreshold(cleaned, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2),
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            for contour in contours:
                area = cv2.contourArea(contour)
                if area > self.stamp_min_area and area < image.shape[0] * image.shape[1] * 0.3:
                    # Check if contour looks like a stamp (circular or rectangular)
                    if self._is_stamp_like_contour(contour):
                        # Create mask and inpaint
                        mask = np.zeros(image.shape, dtype=np.uint8)
                        cv2.fillPoly(mask, [contour], 255)

                        # Inpaint the stamp area
                        cleaned = cv2.inpaint(cleaned, mask, 3, cv2.INPAINT_TELEA)
                        stamp_detected = True

            return cleaned, stamp_detected

        except Exception as e:
            logger.warning(f"Stamp removal failed: {e}")
            return image, False

    def _remove_colored_stamps(self, gray_image: np.ndarray, color_image: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Remove colored stamps using HSV analysis"""
        try:
            hsv = cv2.cvtColor(color_image, cv2.COLOR_BGR2HSV)

            # Define color ranges for common stamp colors (red, blue, green)
            color_ranges = [
                # Red stamps
                ([0, 50, 50], [10, 255, 255]),
                ([170, 50, 50], [180, 255, 255]),
                # Blue stamps
                ([100, 50, 50], [130, 255, 255]),
                # Green stamps
                ([40, 50, 50], [80, 255, 255])
            ]

            stamp_mask = np.zeros(gray_image.shape, dtype=np.uint8)
            stamp_detected = False

            for lower, upper in color_ranges:
                # Create mask for this color range
                mask = cv2.inRange(hsv, np.array(lower), np.array(upper))

                # Apply morphological operations to clean up the mask
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

                # Check if significant colored regions are found
                if np.sum(mask) > 1000:  # Threshold for significant colored area
                    stamp_mask = cv2.bitwise_or(stamp_mask, mask)
                    stamp_detected = True

            if stamp_detected:
                # Inpaint colored stamp areas
                cleaned = cv2.inpaint(gray_image, stamp_mask, 3, cv2.INPAINT_TELEA)
                return cleaned, True

            return gray_image, False

        except Exception as e:
            logger.warning(f"Colored stamp removal failed: {e}")
            return gray_image, False

    def _remove_bleed_through(self, image: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Remove bleed-through from reverse side of paper"""
        try:
            # Method 1: Analyze intensity distribution
            # Bleed-through typically appears as faint, ghost-like text

            # Create binary image to separate foreground from background
            _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Calculate connected components
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(255 - binary)

            # Analyze components for bleed-through characteristics
            bleed_mask = np.zeros(image.shape, dtype=np.uint8)
            bleed_detected = False

            for i in range(1, num_labels):  # Skip background (label 0)
                area = stats[i, cv2.CC_STAT_AREA]
                width = stats[i, cv2.CC_STAT_WIDTH]
                height = stats[i, cv2.CC_STAT_HEIGHT]

                # Extract component region
                component_mask = (labels == i).astype(np.uint8) * 255
                component_region = cv2.bitwise_and(image, image, mask=component_mask)

                # Calculate intensity statistics for this component
                component_pixels = image[labels == i]
                mean_intensity = np.mean(component_pixels)
                std_intensity = np.std(component_pixels)

                # Characteristics of bleed-through:
                # 1. Moderate size (not too small like noise, not too large like main text)
                # 2. Low contrast (faint appearance)
                # 3. Low intensity variation
                if (50 < area < 2000 and
                    mean_intensity > 100 and mean_intensity < 200 and  # Faint intensity
                    std_intensity < 30):  # Low variation

                    bleed_mask = cv2.bitwise_or(bleed_mask, component_mask)
                    bleed_detected = True

            if bleed_detected:
                # Method 2: Enhance legitimate text while suppressing bleed-through
                # Use bilateral filter to preserve edges while smoothing faint artifacts
                smoothed = cv2.bilateralFilter(image, 9, 75, 75)

                # Combine original and smoothed based on bleed mask
                cleaned = np.where(bleed_mask > 0, smoothed, image)

                return cleaned, True

            return image, False

        except Exception as e:
            logger.warning(f"Bleed-through removal failed: {e}")
            return image, False

    def _remove_background_patterns(self, image: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Remove repeating background patterns and textures"""
        try:
            # Method 1: Morphological background removal
            # Use large structuring element to capture background structure
            kernel_size = min(image.shape[0], image.shape[1]) // 20
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))

            # Opening operation to extract background
            background = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)

            # Subtract background
            foreground = cv2.absdiff(image, background)

            # Method 2: Detect repeating patterns using template matching
            pattern_detected = self._detect_repeating_patterns(image)

            if pattern_detected or np.mean(foreground) > 10:
                # Apply background subtraction
                cleaned = cv2.add(foreground, 128)  # Add offset to avoid dark regions
                cleaned = np.clip(cleaned, 0, 255).astype(np.uint8)

                # Enhance contrast
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                cleaned = clahe.apply(cleaned)

                return cleaned, True

            return image, False

        except Exception as e:
            logger.warning(f"Background pattern removal failed: {e}")
            return image, False

    def _remove_shadows(self, image: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Remove shadows and uneven illumination"""
        try:
            # Method 1: Rolling ball background subtraction
            # Estimate background using morphological opening with large kernel
            kernel_size = max(50, min(image.shape) // 10)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            background = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)

            # Divide image by background to normalize illumination
            # Add small constant to avoid division by zero
            normalized = cv2.divide(image.astype(np.float32), background.astype(np.float32) + 1)
            normalized = normalized * 127  # Scale to reasonable range
            normalized = np.clip(normalized, 0, 255).astype(np.uint8)

            # Method 2: Gaussian background subtraction for gradual shadows
            gaussian_bg = cv2.GaussianBlur(image, (0, 0), kernel_size/3)
            gaussian_normalized = cv2.divide(image.astype(np.float32), gaussian_bg.astype(np.float32) + 1)
            gaussian_normalized = gaussian_normalized * 127
            gaussian_normalized = np.clip(gaussian_normalized, 0, 255).astype(np.uint8)

            # Choose best result based on contrast improvement
            contrast_original = np.std(image)
            contrast_morph = np.std(normalized)
            contrast_gaussian = np.std(gaussian_normalized)

            if contrast_morph > contrast_original or contrast_gaussian > contrast_original:
                if contrast_morph > contrast_gaussian:
                    return normalized, True
                else:
                    return gaussian_normalized, True

            return image, False

        except Exception as e:
            logger.warning(f"Shadow removal failed: {e}")
            return image, False

    def _final_noise_cleanup(self, image: np.ndarray) -> np.ndarray:
        """Final noise cleanup while preserving text"""
        try:
            # Light median filtering for salt-and-pepper noise
            cleaned = cv2.medianBlur(image, self.noise_kernel_size)

            # Morphological cleaning for small artifacts
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

            # If preserve_faint_text is enabled, be more conservative
            if self.preserve_faint_text:
                # Only apply noise reduction to very noisy areas
                noise_mask = self._detect_noise_regions(image)
                cleaned = np.where(noise_mask > 0, cleaned, image)

            return cleaned

        except Exception as e:
            logger.warning(f"Final noise cleanup failed: {e}")
            return image

    def _detect_periodic_patterns(self, magnitude_spectrum: np.ndarray) -> bool:
        """Detect periodic patterns in frequency domain"""
        try:
            # Look for peaks in frequency domain that indicate repeating patterns
            threshold = np.mean(magnitude_spectrum) + 2 * np.std(magnitude_spectrum)
            peaks = magnitude_spectrum > threshold

            # Count significant peaks
            peak_count = np.sum(peaks)
            total_pixels = magnitude_spectrum.size

            # If more than 0.1% of pixels are peaks, likely has repeating patterns
            return peak_count > total_pixels * 0.001

        except:
            return False

    def _filter_periodic_noise(self, f_shift: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """Filter periodic noise in frequency domain"""
        try:
            # Create a mask to remove high-frequency periodic components
            rows, cols = shape
            crow, ccol = rows // 2, cols // 2

            # Create bandpass filter
            mask = np.ones((rows, cols), dtype=np.float32)

            # Remove very high frequencies (noise) and very low frequencies (large patterns)
            r_outer = min(rows, cols) // 4
            r_inner = min(rows, cols) // 20

            y, x = np.ogrid[:rows, :cols]
            mask_area = (x - ccol) ** 2 + (y - crow) ** 2
            mask[mask_area > r_outer**2] = 0.1  # Reduce high frequencies
            mask[mask_area < r_inner**2] = 0.5   # Reduce very low frequencies

            return f_shift * mask

        except:
            return f_shift

    def _is_stamp_like_contour(self, contour: np.ndarray) -> bool:
        """Check if contour resembles a stamp or seal"""
        try:
            # Calculate contour properties
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)

            if perimeter == 0:
                return False

            # Circularity (4π * area / perimeter²)
            circularity = 4 * np.pi * area / (perimeter * perimeter)

            # Aspect ratio
            rect = cv2.minAreaRect(contour)
            width, height = rect[1]
            if height == 0:
                return False
            aspect_ratio = width / height

            # Stamps are typically:
            # - Somewhat circular (circularity > 0.3) or rectangular
            # - Reasonable aspect ratio (0.3 < ratio < 3.0)
            # - Moderate size
            is_circular = circularity > 0.3
            is_rectangular = 0.3 < aspect_ratio < 3.0 and circularity > 0.1
            is_reasonable_size = 500 < area < 50000

            return (is_circular or is_rectangular) and is_reasonable_size

        except:
            return False

    def _detect_repeating_patterns(self, image: np.ndarray) -> bool:
        """Detect if image has repeating background patterns"""
        try:
            # Use template matching with image regions to detect repetition
            h, w = image.shape
            template_size = 32

            if h < template_size * 2 or w < template_size * 2:
                return False

            # Extract template from center
            center_y, center_x = h // 2, w // 2
            template = image[center_y:center_y + template_size, center_x:center_x + template_size]

            # Match template across image
            result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)

            # Count strong matches
            strong_matches = np.sum(result > 0.8)

            # If multiple strong matches found, likely has repeating pattern
            return strong_matches > 3

        except:
            return False

    def _detect_noise_regions(self, image: np.ndarray) -> np.ndarray:
        """Detect regions with high noise levels"""
        try:
            # Calculate local variance to detect noisy regions
            kernel = np.ones((5, 5), dtype=np.float32) / 25
            mean = cv2.filter2D(image.astype(np.float32), -1, kernel)
            variance = cv2.filter2D((image.astype(np.float32) - mean) ** 2, -1, kernel)

            # Threshold high variance regions as noise
            noise_threshold = np.mean(variance) + np.std(variance)
            noise_mask = (variance > noise_threshold).astype(np.uint8) * 255

            return noise_mask

        except:
            return np.zeros(image.shape, dtype=np.uint8)

    def _calculate_cleaning_confidence(self, original: np.ndarray, cleaned: np.ndarray) -> float:
        """Calculate confidence score for cleaning operation"""
        try:
            # Calculate various quality metrics

            # 1. Contrast improvement
            contrast_original = np.std(original)
            contrast_cleaned = np.std(cleaned)
            contrast_improvement = contrast_cleaned / max(contrast_original, 1)

            # 2. Mean intensity preservation (should not change dramatically)
            mean_original = np.mean(original)
            mean_cleaned = np.mean(cleaned)
            intensity_preservation = 1.0 - abs(mean_original - mean_cleaned) / 255.0

            # 3. Edge preservation (important text should remain)
            edges_original = cv2.Canny(original, 50, 150)
            edges_cleaned = cv2.Canny(cleaned, 50, 150)
            edge_preservation = np.sum(edges_cleaned) / max(np.sum(edges_original), 1)

            # Combine metrics
            confidence = (
                contrast_improvement * 0.4 +
                intensity_preservation * 0.3 +
                edge_preservation * 0.3
            )

            return min(1.0, max(0.0, confidence))

        except:
            return 0.5  # Default moderate confidence