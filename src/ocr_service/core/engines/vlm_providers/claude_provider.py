"""Claude VLM provider for handwriting OCR."""
import logging
import os
import time

import numpy as np

from .base import VLMProviderBase, VLMResult

logger = logging.getLogger(__name__)


class ClaudeProvider(VLMProviderBase):
    """Anthropic Claude vision provider."""

    def __init__(self, model: str = "claude-sonnet-4-20250514", max_tokens: int = 4096, timeout: int = 30):
        super().__init__(model=model, max_tokens=max_tokens, timeout=timeout)
        self._client = None
        if self.is_available():
            try:
                from anthropic import AsyncAnthropic
                self._client = AsyncAnthropic(timeout=self.timeout)
            except ImportError:
                logger.warning("anthropic package not installed")

    def is_available(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))

    async def recognize_region(self, image: np.ndarray, prompt: str) -> VLMResult:
        start = time.time()
        b64_image = self._image_to_base64(image)

        response = await self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_image}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )

        text = response.content[0].text if response.content else ""
        return VLMResult(
            text=text.strip(),
            confidence=0.85,
            provider="claude",
            processing_time=time.time() - start,
        )
