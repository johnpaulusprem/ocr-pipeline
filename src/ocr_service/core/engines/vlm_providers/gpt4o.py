"""GPT-4o VLM provider for handwriting OCR."""
import logging
import os
import time

import numpy as np

from .base import VLMProviderBase, VLMResult

logger = logging.getLogger(__name__)


class GPT4oProvider(VLMProviderBase):
    """GPT-4o vision provider."""

    def __init__(self, model: str = "gpt-4o", max_tokens: int = 4096, timeout: int = 30):
        super().__init__(model=model, max_tokens=max_tokens, timeout=timeout)
        self._client = None
        if self.is_available():
            try:
                from openai import AsyncOpenAI
                self._client = AsyncOpenAI(timeout=self.timeout)
            except ImportError:
                logger.warning("openai package not installed")

    def is_available(self) -> bool:
        return bool(os.environ.get("OPENAI_API_KEY"))

    async def recognize_region(self, image: np.ndarray, prompt: str) -> VLMResult:
        start = time.time()
        b64_image = self._image_to_base64(image)

        response = await self._client.chat.completions.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_image}"}},
                ],
            }],
        )

        text = response.choices[0].message.content or ""
        return VLMResult(
            text=text.strip(),
            confidence=0.85,  # VLM providers don't return confidence; use default
            provider="gpt-4o",
            processing_time=time.time() - start,
        )
