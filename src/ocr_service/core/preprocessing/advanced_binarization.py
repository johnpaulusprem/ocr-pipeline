"""
Advanced Binarization System for Healthcare OCR
Implements multiple adaptive binarization methods with automatic selection
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Any
from enum import Enum
from dataclasses import dataclass
import time

class BinarizationMethod(Enum):
    """Available binarization methods"""
    OTSU = "otsu"
    ADAPTIVE_MEAN = "adaptive_mean"
    ADAPTIVE_GAUSSIAN = "adaptive_gaussian"
    SAUVOLA = "sauvola"
    WOLF = "wolf"
    NIBLACK = "niblack"
    BERNSEN = "bernsen"
    BRADLEY = "bradley"

@dataclass
class BinarizationResult:
    """Result of binarization process"""
    method: BinarizationMethod
    binary_image: np.ndarray
    confidence_score: float
    processing_time: float
    parameters: Dict[str, Any]
    quality_metrics: Dict[str, float]

class AdvancedBinarizer:
    """
    Advanced binarization system with multiple methods and automatic selection
    Optimized for healthcare documents with varying quality and backgrounds
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

        # Default parameters for each method
        self.method_params = {
            BinarizationMethod.OTSU: {},
            BinarizationMethod.ADAPTIVE_MEAN: {
                'block_size': 11,
                'C': 2
            },
            BinarizationMethod.ADAPTIVE_GAUSSIAN: {
                'block_size': 11,
                'C': 2
            },
            BinarizationMethod.SAUVOLA: {
                'window_size': 15,
                'k': 0.2,
                'R': 128
            },
            BinarizationMethod.WOLF: {
                'window_size': 15,
                'k': 0.3
            },
            BinarizationMethod.NIBLACK: {
                'window_size': 15,
                'k': -0.2
            },
            BinarizationMethod.BERNSEN: {
                'window_size': 15,
                'contrast_threshold': 15
            },
            BinarizationMethod.BRADLEY: {
                'window_size': 15,
                'threshold': 0.15
            }
        }

    def binarize_image(self, image: np.ndarray,
                      method: Optional[BinarizationMethod] = None,
                      auto_select: bool = True) -> BinarizationResult:
        """
        Binarize image using specified method or automatic selection

        Args:
            image: Input grayscale image
            method: Specific method to use (None for auto-selection)
            auto_select: Whether to automatically select best method

        Returns:
            BinarizationResult with best binarization
        """

        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        if method and not auto_select:
            return self._apply_method(image, method)

        if auto_select:
            return self._auto_select_method(image)

        # Default to adaptive Gaussian if no specific method
        return self._apply_method(image, BinarizationMethod.ADAPTIVE_GAUSSIAN)

    def _auto_select_method(self, image: np.ndarray) -> BinarizationResult:
        """
        Automatically select best binarization method based on image characteristics
        """
        start_time = time.time()

        # Analyze image characteristics
        characteristics = self._analyze_image_characteristics(image)

        # Try multiple methods and evaluate results
        candidates = self._get_candidate_methods(characteristics)
        results = []

        for method in candidates:
            try:
                result = self._apply_method(image, method)
                quality_score = self._evaluate_binarization_quality(
                    image, result.binary_image, characteristics
                )
                result.confidence_score = quality_score
                results.append(result)

            except Exception as e:
                self.logger.warning(f"Failed to apply {method.value}: {e}")
                continue

        if not results:
            # Fallback to simple Otsu
            return self._apply_method(image, BinarizationMethod.OTSU)

        # Select best result
        best_result = max(results, key=lambda r: r.confidence_score)
        best_result.processing_time = time.time() - start_time

        self.logger.info(
            f"Auto-selected {best_result.method.value} "
            f"(confidence: {best_result.confidence_score:.3f})"
        )

        return best_result

    def _apply_method(self, image: np.ndarray,
                     method: BinarizationMethod) -> BinarizationResult:
        """Apply specific binarization method"""

        start_time = time.time()
        params = self.method_params[method].copy()

        try:
            if method == BinarizationMethod.OTSU:
                binary_image = self._apply_otsu(image)

            elif method == BinarizationMethod.ADAPTIVE_MEAN:
                binary_image = self._apply_adaptive_mean(image, params)

            elif method == BinarizationMethod.ADAPTIVE_GAUSSIAN:
                binary_image = self._apply_adaptive_gaussian(image, params)

            elif method == BinarizationMethod.SAUVOLA:
                binary_image = self._apply_sauvola(image, params)

            elif method == BinarizationMethod.WOLF:
                binary_image = self._apply_wolf(image, params)

            elif method == BinarizationMethod.NIBLACK:
                binary_image = self._apply_niblack(image, params)

            elif method == BinarizationMethod.BERNSEN:
                binary_image = self._apply_bernsen(image, params)

            elif method == BinarizationMethod.BRADLEY:
                binary_image = self._apply_bradley(image, params)

            else:
                raise ValueError(f"Unknown method: {method}")

            # Calculate quality metrics
            quality_metrics = self._calculate_quality_metrics(image, binary_image)

            return BinarizationResult(
                method=method,
                binary_image=binary_image,
                confidence_score=0.5,  # Will be updated if auto-selecting
                processing_time=time.time() - start_time,
                parameters=params,
                quality_metrics=quality_metrics
            )

        except Exception as e:
            self.logger.error(f"Failed to apply {method.value}: {e}")
            raise

    def _apply_otsu(self, image: np.ndarray) -> np.ndarray:
        """Apply Otsu's binarization"""
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary

    def _apply_adaptive_mean(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """Apply adaptive mean thresholding"""
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY,
            params['block_size'], params['C']
        )

    def _apply_adaptive_gaussian(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """Apply adaptive Gaussian thresholding"""
        return cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            params['block_size'], params['C']
        )

    def _apply_sauvola(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """Apply Sauvola binarization"""
        # Implementation of Sauvola's method
        window_size = params['window_size']
        k = params['k']
        R = params['R']

        # Ensure odd window size
        if window_size % 2 == 0:
            window_size += 1

        # Calculate local mean and standard deviation
        mean = cv2.boxFilter(image.astype(np.float32), -1, (window_size, window_size))
        mean_sq = cv2.boxFilter((image.astype(np.float32))**2, -1, (window_size, window_size))
        std = np.sqrt(mean_sq - mean**2)

        # Sauvola threshold
        threshold = mean * (1 + k * ((std / R) - 1))

        # Apply threshold
        binary = np.where(image >= threshold, 255, 0).astype(np.uint8)
        return binary

    def _apply_wolf(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """Apply Wolf-Jolion binarization"""
        window_size = params['window_size']
        k = params['k']

        if window_size % 2 == 0:
            window_size += 1

        # Calculate local statistics
        mean = cv2.boxFilter(image.astype(np.float32), -1, (window_size, window_size))
        mean_sq = cv2.boxFilter((image.astype(np.float32))**2, -1, (window_size, window_size))
        std = np.sqrt(mean_sq - mean**2)

        # Global statistics
        global_mean = np.mean(image)
        global_std = np.std(image)

        # Wolf threshold
        alpha = 1 - np.mean(std) / global_std if global_std > 0 else 0
        threshold = mean - k * alpha * std

        binary = np.where(image >= threshold, 255, 0).astype(np.uint8)
        return binary

    def _apply_niblack(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """Apply Niblack binarization"""
        window_size = params['window_size']
        k = params['k']

        if window_size % 2 == 0:
            window_size += 1

        # Calculate local mean and standard deviation
        mean = cv2.boxFilter(image.astype(np.float32), -1, (window_size, window_size))
        mean_sq = cv2.boxFilter((image.astype(np.float32))**2, -1, (window_size, window_size))
        std = np.sqrt(mean_sq - mean**2)

        # Niblack threshold
        threshold = mean + k * std

        binary = np.where(image >= threshold, 255, 0).astype(np.uint8)
        return binary

    def _apply_bernsen(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """Apply Bernsen binarization"""
        window_size = params['window_size']
        contrast_threshold = params['contrast_threshold']

        if window_size % 2 == 0:
            window_size += 1

        # Calculate local min and max
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (window_size, window_size))
        local_min = cv2.morphologyEx(image, cv2.MORPH_ERODE, kernel)
        local_max = cv2.morphologyEx(image, cv2.MORPH_DILATE, kernel)

        # Calculate local contrast and threshold
        contrast = local_max - local_min
        threshold = (local_max + local_min) / 2

        # Apply Bernsen method
        binary = np.zeros_like(image)
        high_contrast = contrast >= contrast_threshold
        binary[high_contrast] = np.where(
            image[high_contrast] >= threshold[high_contrast], 255, 0
        )
        binary[~high_contrast] = 128  # Medium gray for low contrast areas

        return binary.astype(np.uint8)

    def _apply_bradley(self, image: np.ndarray, params: Dict) -> np.ndarray:
        """Apply Bradley-Roth adaptive thresholding"""
        window_size = params['window_size']
        threshold_ratio = params['threshold']

        # Calculate integral image for fast local mean computation
        integral = cv2.integral(image.astype(np.float32))

        h, w = image.shape
        binary = np.zeros_like(image)

        half_window = window_size // 2

        for y in range(h):
            for x in range(w):
                # Define window boundaries
                y1 = max(0, y - half_window)
                y2 = min(h - 1, y + half_window)
                x1 = max(0, x - half_window)
                x2 = min(w - 1, x + half_window)

                # Calculate area and sum from integral image
                area = (y2 - y1) * (x2 - x1)
                if area > 0:
                    sum_val = (integral[y2 + 1, x2 + 1] -
                             integral[y1, x2 + 1] -
                             integral[y2 + 1, x1] +
                             integral[y1, x1])

                    mean_val = sum_val / area
                    threshold = mean_val * (1 - threshold_ratio)

                    binary[y, x] = 255 if image[y, x] > threshold else 0

        return binary.astype(np.uint8)

    def _analyze_image_characteristics(self, image: np.ndarray) -> Dict[str, float]:
        """Analyze image characteristics to guide method selection"""

        # Basic statistics
        mean_intensity = np.mean(image)
        std_intensity = np.std(image)

        # Local variance analysis
        kernel = np.ones((5, 5), np.float32) / 25
        local_mean = cv2.filter2D(image.astype(np.float32), -1, kernel)
        local_var = cv2.filter2D((image.astype(np.float32) - local_mean)**2, -1, kernel)

        # Background estimation (assume background is most common intensity)
        hist = cv2.calcHist([image], [0], None, [256], [0, 256])
        background_intensity = np.argmax(hist)

        # Contrast analysis
        gradient_x = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        gradient_y = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        edge_magnitude = np.sqrt(gradient_x**2 + gradient_y**2)
        edge_density = np.mean(edge_magnitude > np.percentile(edge_magnitude, 75))

        return {
            'mean_intensity': mean_intensity,
            'std_intensity': std_intensity,
            'background_intensity': background_intensity,
            'local_variance_mean': np.mean(local_var),
            'edge_density': edge_density,
            'contrast_ratio': std_intensity / mean_intensity if mean_intensity > 0 else 0
        }

    def _get_candidate_methods(self, characteristics: Dict[str, float]) -> List[BinarizationMethod]:
        """Select candidate methods based on image characteristics"""

        candidates = []

        # High contrast images work well with Otsu
        if characteristics['contrast_ratio'] > 0.4:
            candidates.append(BinarizationMethod.OTSU)

        # Always try adaptive methods for healthcare documents
        candidates.extend([
            BinarizationMethod.ADAPTIVE_GAUSSIAN,
            BinarizationMethod.ADAPTIVE_MEAN
        ])

        # For documents with uneven lighting (common in scans)
        if characteristics['local_variance_mean'] > 100:
            candidates.extend([
                BinarizationMethod.SAUVOLA,
                BinarizationMethod.WOLF
            ])

        # For faint text or dot-matrix prints
        if characteristics['edge_density'] < 0.1:
            candidates.extend([
                BinarizationMethod.NIBLACK,
                BinarizationMethod.BERNSEN
            ])

        # Remove duplicates while preserving order
        seen = set()
        unique_candidates = []
        for method in candidates:
            if method not in seen:
                seen.add(method)
                unique_candidates.append(method)

        return unique_candidates or [BinarizationMethod.ADAPTIVE_GAUSSIAN]

    def _evaluate_binarization_quality(self, original: np.ndarray,
                                     binary: np.ndarray,
                                     characteristics: Dict[str, float]) -> float:
        """
        Evaluate quality of binarization result
        Returns confidence score between 0 and 1
        """

        try:
            # Text/background separation quality
            foreground_pixels = binary == 0  # Assuming black text
            background_pixels = binary == 255

            if np.sum(foreground_pixels) == 0 or np.sum(background_pixels) == 0:
                return 0.1  # Poor separation

            # Calculate contrast between text and background
            fg_mean = np.mean(original[foreground_pixels])
            bg_mean = np.mean(original[background_pixels])
            contrast_score = abs(bg_mean - fg_mean) / 255.0

            # Calculate noise level (small isolated components)
            num_labels, labels = cv2.connectedComponents(255 - binary)
            component_sizes = np.bincount(labels.ravel())[1:]  # Exclude background

            if len(component_sizes) > 0:
                # Noise penalty for many tiny components
                tiny_components = np.sum(component_sizes < 10)
                noise_penalty = min(tiny_components / len(component_sizes), 0.5)
            else:
                noise_penalty = 0.5

            # Edge preservation score
            edges_original = cv2.Canny(original, 50, 150)
            edges_binary = cv2.Canny(binary, 50, 150)
            edge_overlap = np.sum(edges_original & edges_binary) / max(np.sum(edges_original), 1)

            # Combine scores
            quality_score = (
                contrast_score * 0.4 +
                (1 - noise_penalty) * 0.3 +
                edge_overlap * 0.3
            )

            return min(max(quality_score, 0.0), 1.0)

        except Exception as e:
            self.logger.warning(f"Error evaluating quality: {e}")
            return 0.3  # Default moderate score

    def _calculate_quality_metrics(self, original: np.ndarray,
                                 binary: np.ndarray) -> Dict[str, float]:
        """Calculate detailed quality metrics"""

        try:
            # Contrast metrics
            foreground = binary == 0
            background = binary == 255

            fg_ratio = np.sum(foreground) / binary.size if binary.size > 0 else 0

            # Component analysis
            num_components, _ = cv2.connectedComponents(255 - binary)

            # Edge preservation
            edges_orig = cv2.Canny(original, 50, 150)
            edges_bin = cv2.Canny(binary, 50, 150)
            edge_preservation = (np.sum(edges_orig & edges_bin) /
                               max(np.sum(edges_orig), 1))

            return {
                'foreground_ratio': fg_ratio,
                'num_components': num_components - 1,  # Exclude background
                'edge_preservation': edge_preservation
            }

        except Exception as e:
            self.logger.warning(f"Error calculating metrics: {e}")
            return {
                'foreground_ratio': 0.0,
                'num_components': 0,
                'edge_preservation': 0.0
            }

# Example usage and testing functions
def test_binarization_methods():
    """Test function to compare different binarization methods"""

    # This would be used for testing
    import matplotlib.pyplot as plt

    binarizer = AdvancedBinarizer()

    # Load test image (placeholder)
    # image = cv2.imread('test_image.png', cv2.IMREAD_GRAYSCALE)

    print("Advanced Binarization System initialized successfully!")
    print(f"Available methods: {[m.value for m in BinarizationMethod]}")

if __name__ == "__main__":
    test_binarization_methods()