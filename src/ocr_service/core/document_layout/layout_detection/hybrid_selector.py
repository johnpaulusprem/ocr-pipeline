"""
Hybrid Layout Detector

Intelligently selects between XY-Cut and Docstrum based on document characteristics.
Provides "auto" mode for optimal performance and accuracy.

Selection logic:
- XY-Cut for structured documents (forms, reports)
- Docstrum for complex/irregular layouts (handwritten, mixed content)
- Automatic selection based on image analysis
"""

import logging
from pathlib import Path
from typing import Optional
import numpy as np
import cv2

from .base_detector import BaseLayoutDetector
from .xycut_detector import XYCutDetector
from .docstrum_detector import DocstrumDetector
from ..models import LayoutDetectionResult

logger = logging.getLogger(__name__)


class HybridLayoutDetector(BaseLayoutDetector):
    """
    Hybrid detector that intelligently selects between XY-Cut and Docstrum.
    Analyzes document characteristics to choose optimal method.
    """

    def __init__(self, min_region_size: int = 100):
        """
        Initialize hybrid detector

        Args:
            min_region_size: Minimum region size (pixels)
        """
        super().__init__(min_region_size)

        # Initialize both detectors
        self.xycut = XYCutDetector(min_region_size=min_region_size)
        self.docstrum = DocstrumDetector(min_region_size=min_region_size)

        # Complexity thresholds for method selection
        self.complexity_threshold = 0.5  # 0-1 scale

    @property
    def method_name(self) -> str:
        return "hybrid"

    @property
    def typical_speed_ms(self) -> int:
        return 150  # Average of XY-Cut (80ms) and Docstrum (300ms)

    def detect_layout(self, image_path: Path, method: str = "auto", **kwargs) -> LayoutDetectionResult:
        """
        Detect layout using hybrid method selection.

        Args:
            image_path: Path to document image
            method: Detection method - 'xycut', 'docstrum', or 'auto'
            **kwargs: Additional parameters passed to selected detector

        Returns:
            LayoutDetectionResult from selected method

        Raises:
            ValueError: If method is unknown
        """
        # Explicit method selection
        if method == "xycut":
            self.logger.info("Using XY-Cut (explicit)")
            return self.xycut.detect_layout(image_path, **kwargs)

        elif method == "docstrum":
            self.logger.info("Using Docstrum (explicit)")
            return self.docstrum.detect_layout(image_path, **kwargs)

        elif method == "auto":
            # Automatic method selection
            selected_method = self._select_method(image_path)
            self.logger.info(f"Auto-selected method: {selected_method}")

            if selected_method == "xycut":
                return self.xycut.detect_layout(image_path, **kwargs)
            else:
                return self.docstrum.detect_layout(image_path, **kwargs)

        else:
            raise ValueError(f"Unknown detection method: {method}. Use 'xycut', 'docstrum', or 'auto'")

    def _select_method(self, image_path: Path) -> str:
        """
        Automatically select detection method based on document analysis.

        Analyzes:
        - Layout regularity (structured vs irregular)
        - Text density
        - Component size variation
        - Edge complexity

        Args:
            image_path: Path to document image

        Returns:
            'xycut' or 'docstrum'
        """
        # Load and analyze image
        image = self.load_image(image_path)

        # Compute complexity score
        complexity = self._compute_complexity(image)

        self.logger.debug(f"Document complexity: {complexity:.2f}")

        # Selection logic
        if complexity < self.complexity_threshold:
            # Low complexity → Use fast XY-Cut
            return "xycut"
        else:
            # High complexity → Use robust Docstrum
            return "docstrum"

    def _compute_complexity(self, image: np.ndarray) -> float:
        """
        Compute document complexity score (0-1 scale).

        Higher score = more complex/irregular layout

        Args:
            image: Grayscale image

        Returns:
            Complexity score (0=simple, 1=complex)
        """
        # Binarize image
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Extract connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )

        if num_labels <= 1:  # Only background
            return 0.0

        # Analyze component characteristics
        areas = stats[1:, cv2.CC_STAT_AREA]  # Skip background
        widths = stats[1:, cv2.CC_STAT_WIDTH]
        heights = stats[1:, cv2.CC_STAT_HEIGHT]

        # Metric 1: Component size variation (higher = more irregular)
        if len(areas) > 1:
            area_cv = np.std(areas) / np.mean(areas) if np.mean(areas) > 0 else 0
            size_complexity = min(area_cv / 5.0, 1.0)  # Normalize to 0-1
        else:
            size_complexity = 0.0

        # Metric 2: Projection profile irregularity
        h_profile = np.sum(binary, axis=1)
        v_profile = np.sum(binary, axis=0)

        # Compute variance in profiles (higher = more irregular)
        h_variance = np.var(h_profile) / (np.mean(h_profile) ** 2) if np.mean(h_profile) > 0 else 0
        v_variance = np.var(v_profile) / (np.mean(v_profile) ** 2) if np.mean(v_profile) > 0 else 0

        profile_complexity = min((h_variance + v_variance) / 2.0, 1.0)

        # Metric 3: Edge complexity using Canny
        edges = cv2.Canny(image, 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        edge_complexity = min(edge_density * 10, 1.0)  # Normalize

        # Combined complexity score (weighted average)
        complexity = (
            0.4 * size_complexity +
            0.3 * profile_complexity +
            0.3 * edge_complexity
        )

        return min(complexity, 1.0)


def create_layout_detector(min_region_size: int = 100) -> HybridLayoutDetector:
    """
    Factory function to create hybrid layout detector.

    Args:
        min_region_size: Minimum region size in pixels

    Returns:
        Configured HybridLayoutDetector instance
    """
    return HybridLayoutDetector(min_region_size=min_region_size)
