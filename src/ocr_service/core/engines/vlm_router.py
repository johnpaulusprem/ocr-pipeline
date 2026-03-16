"""Best-for-task VLM provider routing based on YAML rules."""
import logging
from typing import Optional

from ..config.pipeline_config import VLMProviderConfig, VLMRoutingRule

logger = logging.getLogger(__name__)


class VLMRouter:
    """Select VLM provider based on document type and routing rules."""

    def __init__(
        self,
        providers_config: dict[str, VLMProviderConfig],
        routing_rules: dict[str, VLMRoutingRule],
    ):
        self._providers_config = providers_config
        self._routing_rules = routing_rules

    def select_provider(self, document_type: str) -> str:
        """Select primary provider for a document type."""
        rule = self._routing_rules.get(document_type)
        if not rule:
            rule = self._routing_rules.get("default")
        if not rule:
            # Fallback to first available provider
            return next(iter(self._providers_config), "")
        return rule.primary

    def get_provider_chain(self, document_type: str) -> list[str]:
        """Get ordered list of providers to try (primary + fallbacks)."""
        rule = self._routing_rules.get(document_type)
        if not rule:
            rule = self._routing_rules.get("default")
        if not rule:
            return list(self._providers_config.keys())
        chain = [rule.primary] + list(rule.fallback)
        return chain

    def get_provider_config(self, provider_name: str) -> Optional[VLMProviderConfig]:
        """Get configuration for a specific provider."""
        return self._providers_config.get(provider_name)
