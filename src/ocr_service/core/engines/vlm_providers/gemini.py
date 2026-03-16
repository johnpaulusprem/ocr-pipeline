"""Google Gemini VLM provider for handwriting OCR."""
import logging
import os
import time

import numpy as np
from PIL import Image

from .base import VLMProviderBase, VLMResult

logger = logging.getLogger(__name__)


class GeminiProvider(VLMProviderBase):
    """Google Gemini vision provider."""

    def __init__(self, model: str = "gemini-2.0-flash", max_tokens: int = 4096, timeout: int = 30):
        super().__init__(model=model, max_tokens=max_tokens, timeout=timeout)
        self._model = None
        if self.is_available():
            try:
                import google.generativeai as genai
                genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
                self._model = genai.GenerativeModel(self.model)
            except ImportError:
                logger.warning("google-generativeai package not installed")

    def is_available(self) -> bool:
        return bool(os.environ.get("GOOGLE_API_KEY"))

    async def recognize_region(self, image: np.ndarray, prompt: str) -> VLMResult:
        start = time.time()
        pil_image = Image.fromarray(image)

        response = await self._model.generate_content_async(
            [prompt, pil_image],
            generation_config={"max_output_tokens": self.max_tokens},
        )

        text = response.text or ""
        return VLMResult(
            text=text.strip(),
            confidence=0.85,
            provider="gemini",
            processing_time=time.time() - start,
        )
