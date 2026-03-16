"""Abstract base class for local VLM-based OCR adapters."""
from abc import ABC, abstractmethod

import numpy as np
import torch


class LocalOCRAdapter(ABC):
    """Pluggable adapter for local VLM-based OCR models.

    Lifecycle:
        adapter = SomeAdapter(model_name, max_tokens)
        adapter.load_model(device, dtype)    # Called once, lazy
        text, conf = adapter.recognize_page(image)  # Called per page
        adapter.unload()                     # Cleanup
    """

    @abstractmethod
    def load_model(self, device: str, dtype: torch.dtype) -> None:
        """Load model and processor into memory. Called once on first use."""

    @abstractmethod
    def recognize_page(self, image: np.ndarray) -> tuple[str, float]:
        """Run OCR on a full page image.

        Args:
            image: Page image as numpy array (BGR, from OpenCV).

        Returns:
            (extracted_text, confidence) where confidence is 0.0-100.0.
        """

    @abstractmethod
    def unload(self) -> None:
        """Release model from GPU/memory."""

    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model is currently loaded in memory."""
