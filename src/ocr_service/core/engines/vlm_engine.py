"""VLM Engine — OCREngine adapter wrapping VLM providers."""
import logging
from typing import Any, Optional

import numpy as np

from . import OCREngineType
from .engine_manager import OCREngine
from .vlm_router import VLMRouter
from .vlm_providers.base import VLMProviderBase, VLMResult
from ..config.pipeline_config import VLMConfig

logger = logging.getLogger(__name__)


class VLMEngine(OCREngine):
    """OCREngine adapter for VLM providers.

    Delegates to VLMProviderBase implementations via VLMRouter.
    """

    def __init__(self, vlm_config: VLMConfig = None):
        super().__init__(engine_type=OCREngineType.VLM, config={})
        self._vlm_config = vlm_config or VLMConfig()
        self._router: Optional[VLMRouter] = None
        self._providers: dict[str, VLMProviderBase] = {}

    def initialize(self) -> bool:
        if not self._vlm_config.enabled:
            logger.info("VLM engine disabled in config")
            return False

        self._router = VLMRouter(
            providers_config=self._vlm_config.providers,
            routing_rules=self._vlm_config.routing_rules,
        )

        # Lazy-initialize providers only when first used
        self.is_initialized = True
        logger.info("VLM engine initialized with router")
        return True

    def process_image(self, image: Any) -> Any:
        """Not used directly — use recognize_region() for individual regions."""
        raise NotImplementedError("VLMEngine processes regions, not full images. Use recognize_region().")

    async def recognize_region(
        self,
        image: np.ndarray,
        prompt: str,
        document_type: str = "default",
        retry_count: int = 2,
    ) -> VLMResult:
        """Send a cropped region to the best VLM provider with fallback.

        Args:
            image: Cropped region as numpy array.
            prompt: Text extraction prompt.
            document_type: Document type for routing rule matching.
            retry_count: Number of retries per provider before trying next.

        Returns:
            VLMResult from the first successful provider.
        """
        if not self.is_initialized or not self._router:
            raise RuntimeError("VLM engine not initialized")

        chain = self._router.get_provider_chain(document_type)

        for provider_name in chain:
            provider = self._get_or_create_provider(provider_name)
            if not provider or not provider.is_available():
                logger.warning(f"VLM provider '{provider_name}' not available, trying next")
                continue

            for attempt in range(retry_count + 1):
                try:
                    result = await provider.recognize_region(image, prompt)
                    return result
                except Exception as e:
                    logger.warning(f"VLM provider '{provider_name}' attempt {attempt+1} failed: {e}")
                    if attempt < retry_count:
                        continue
                    break

        # All providers failed
        raise RuntimeError(f"All VLM providers failed for document_type='{document_type}'")

    def _get_or_create_provider(self, provider_name: str) -> Optional[VLMProviderBase]:
        """Lazy-load a VLM provider instance."""
        if provider_name in self._providers:
            return self._providers[provider_name]

        config = self._router.get_provider_config(provider_name)
        if not config:
            return None

        provider = self._create_provider(provider_name, config)
        if provider:
            self._providers[provider_name] = provider
        return provider

    def _create_provider(self, name: str, config: Any) -> Optional[VLMProviderBase]:
        """Create a provider instance by name."""
        try:
            if "gpt" in name.lower() or "openai" in name.lower():
                from .vlm_providers.gpt4o import GPT4oProvider
                return GPT4oProvider(model=config.model, max_tokens=config.max_tokens, timeout=config.timeout)
            elif "claude" in name.lower() or "anthropic" in name.lower():
                from .vlm_providers.claude_provider import ClaudeProvider
                return ClaudeProvider(model=config.model, max_tokens=config.max_tokens, timeout=config.timeout)
            elif "gemini" in name.lower() or "google" in name.lower():
                from .vlm_providers.gemini import GeminiProvider
                return GeminiProvider(model=config.model, max_tokens=config.max_tokens, timeout=config.timeout)
            else:
                logger.warning(f"Unknown VLM provider: {name}")
                return None
        except Exception as e:
            logger.warning(f"Failed to create VLM provider '{name}': {e}")
            return None

    def cleanup(self):
        self._providers.clear()
        self._router = None
        self.is_initialized = False
        logger.info("VLM engine cleaned up")
