"""
Base analyzer class for document profiling components
"""

import time
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
import numpy as np
import cv2
from pathlib import Path
from ....shared.image_utils import load_image as load_pil_image, image_to_numpy


class BaseAnalyzer(ABC):
    """Base class for all document analyzers"""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.analysis_start_time = 0.0
        
    def start_timing(self) -> None:
        """Start timing the analysis"""
        self.analysis_start_time = time.time()
        
    def get_analysis_time(self) -> float:
        """Get elapsed analysis time"""
        return time.time() - self.analysis_start_time
        
    def load_image(self, image_path: str) -> np.ndarray:
        """Load and validate image"""
        pil_image = load_pil_image(image_path)
        return image_to_numpy(pil_image)
        
    def convert_to_grayscale(self, image: np.ndarray) -> np.ndarray:
        """Convert image to grayscale if needed"""
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
        
    @abstractmethod
    def analyze(self, image_path: str, image: Optional[np.ndarray] = None) -> Any:
        """Analyze the document and return component-specific results"""
        pass