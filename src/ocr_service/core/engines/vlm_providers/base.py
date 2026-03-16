"""Base class for VLM providers."""
import base64
import io
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class VLMResult:
    """Result from a VLM provider."""
    text: str
    confidence: float
    provider: str
    processing_time: float


class VLMProviderBase(ABC):
    """Abstract base for VLM providers (GPT-4o, Claude, Gemini)."""

    def __init__(self, model: str = "", max_tokens: int = 4096, timeout: int = 30):
        self.model = model
        self.max_tokens = max_tokens
        self.timeout = timeout

    @abstractmethod
    async def recognize_region(self, image: np.ndarray, prompt: str) -> VLMResult:
        """Send a cropped region image to the VLM and extract text."""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Check if the provider is configured and ready."""
        ...

    @staticmethod
    def _image_to_base64(image: np.ndarray) -> str:
        """Convert numpy array to base64-encoded PNG string."""
        pil_image = Image.fromarray(image)
        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")
