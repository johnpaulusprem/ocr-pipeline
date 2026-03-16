"""
Base Layout Detector

Abstract base class for all layout detection algorithms.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union
import numpy as np
from PIL import Image
import logging

from ..models import LayoutDetectionResult

logger = logging.getLogger(__name__)


class BaseLayoutDetector(ABC):
    """
    Abstract base class for layout detection algorithms.

    All detectors must implement detect_layout() method.
    """

    def __init__(self, min_region_size: int = 100):
        """
        Initialize base detector

        Args:
            min_region_size: Minimum region size in pixels (filters small noise)
        """
        self.min_region_size = min_region_size
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

    @abstractmethod
    def detect_layout(self, image_path: Path, **kwargs) -> LayoutDetectionResult:
        """
        Detect layout regions in a document image.

        Must be implemented by subclasses.

        Args:
            image_path: Path to document image file
            **kwargs: Algorithm-specific parameters

        Returns:
            LayoutDetectionResult with detected regions

        Raises:
            ValueError: If image cannot be loaded
            RuntimeError: If detection fails
        """
        pass

    def load_image(self, image_path: Path) -> np.ndarray:
        """
        Load image as numpy array.

        Args:
            image_path: Path to image file

        Returns:
            Image as numpy array (grayscale)

        Raises:
            ValueError: If image cannot be loaded
        """
        try:
            img = Image.open(image_path)

            # Convert to grayscale for layout analysis
            if img.mode != 'L':
                img = img.convert('L')

            return np.array(img)

        except Exception as e:
            raise ValueError(f"Failed to load image {image_path}: {str(e)}")

    def validate_image(self, image: np.ndarray):
        """
        Validate image dimensions and content.

        Args:
            image: Input image array

        Raises:
            ValueError: If image is invalid
        """
        if image is None or image.size == 0:
            raise ValueError("Image is empty")

        if len(image.shape) not in [2, 3]:
            raise ValueError(f"Invalid image shape: {image.shape}")

        height, width = image.shape[:2]
        if height < 10 or width < 10:
            raise ValueError(f"Image too small: {width}x{height}")

        self.logger.debug(f"Image validated: {width}x{height}")

    @property
    @abstractmethod
    def method_name(self) -> str:
        """Return the name of this detection method"""
        pass

    @property
    @abstractmethod
    def typical_speed_ms(self) -> int:
        """Return typical processing speed in milliseconds per page"""
        pass
