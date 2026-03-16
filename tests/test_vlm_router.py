"""Tests for VLM routing and VLM engine wrapper."""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock


def test_router_selects_primary_provider():
    from ocr_service.core.engines.vlm_router import VLMRouter
    from ocr_service.core.config.pipeline_config import VLMRoutingRule, VLMProviderConfig

    providers = {
        "gpt-4o": VLMProviderConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o"),
        "claude": VLMProviderConfig(api_key_env="ANTHROPIC_API_KEY", model="claude-sonnet-4-20250514"),
    }
    rules = {
        "prescription": VLMRoutingRule(primary="claude", fallback=["gpt-4o"]),
        "default": VLMRoutingRule(primary="gpt-4o", fallback=["claude"]),
    }
    router = VLMRouter(providers_config=providers, routing_rules=rules)

    selected = router.select_provider("prescription")
    assert selected == "claude"


def test_router_uses_default_for_unknown_type():
    from ocr_service.core.engines.vlm_router import VLMRouter
    from ocr_service.core.config.pipeline_config import VLMRoutingRule, VLMProviderConfig

    providers = {
        "gpt-4o": VLMProviderConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o"),
    }
    rules = {
        "default": VLMRoutingRule(primary="gpt-4o", fallback=[]),
    }
    router = VLMRouter(providers_config=providers, routing_rules=rules)

    selected = router.select_provider("unknown_doc_type")
    assert selected == "gpt-4o"


def test_router_returns_fallback_chain():
    from ocr_service.core.engines.vlm_router import VLMRouter
    from ocr_service.core.config.pipeline_config import VLMRoutingRule, VLMProviderConfig

    providers = {
        "gpt-4o": VLMProviderConfig(api_key_env="OPENAI_API_KEY", model="gpt-4o"),
        "claude": VLMProviderConfig(api_key_env="ANTHROPIC_API_KEY", model="claude-sonnet-4-20250514"),
        "gemini": VLMProviderConfig(api_key_env="GOOGLE_API_KEY", model="gemini-2.0-flash"),
    }
    rules = {
        "medical_handwriting": VLMRoutingRule(primary="claude", fallback=["gpt-4o", "gemini"]),
        "default": VLMRoutingRule(primary="gpt-4o", fallback=[]),
    }
    router = VLMRouter(providers_config=providers, routing_rules=rules)

    chain = router.get_provider_chain("medical_handwriting")
    assert chain == ["claude", "gpt-4o", "gemini"]


def test_vlm_engine_initialization():
    from ocr_service.core.engines.vlm_engine import VLMEngine
    from ocr_service.core.config.pipeline_config import VLMConfig

    vlm_config = VLMConfig(enabled=True, providers={}, routing_rules={})
    engine = VLMEngine(vlm_config=vlm_config)
    assert engine.initialize() is True
    assert engine.is_available() is True
