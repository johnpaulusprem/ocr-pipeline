"""Tests for VLM provider implementations."""
import pytest
import numpy as np
from unittest.mock import patch, MagicMock, AsyncMock


@pytest.fixture
def sample_image():
    return np.zeros((100, 200, 3), dtype=np.uint8)


def test_provider_base_interface():
    from ocr_service.core.engines.vlm_providers.base import VLMProviderBase, VLMResult
    # Verify abstract methods exist
    assert hasattr(VLMProviderBase, "recognize_region")
    assert hasattr(VLMProviderBase, "is_available")


def test_vlm_result_dataclass():
    from ocr_service.core.engines.vlm_providers.base import VLMResult
    result = VLMResult(text="Hello", confidence=0.9, provider="gpt-4o", processing_time=0.5)
    assert result.text == "Hello"
    assert result.provider == "gpt-4o"


@pytest.mark.asyncio
async def test_gpt4o_provider_recognize(sample_image):
    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}):
        from ocr_service.core.engines.vlm_providers.gpt4o import GPT4oProvider
        provider = GPT4oProvider(model="gpt-4o", max_tokens=4096, timeout=30)

        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Extracted text"

        with patch.object(provider, "_client") as mock_client:
            mock_client.chat.completions.create = AsyncMock(return_value=mock_response)
            result = await provider.recognize_region(sample_image, "Extract text")
            assert result.text == "Extracted text"
            assert result.provider == "gpt-4o"


def test_gpt4o_not_available_without_key():
    with patch.dict("os.environ", {}, clear=True):
        from ocr_service.core.engines.vlm_providers.gpt4o import GPT4oProvider
        provider = GPT4oProvider(model="gpt-4o")
        # Remove key from env if present
        import os
        os.environ.pop("OPENAI_API_KEY", None)
        assert provider.is_available() is False


@pytest.mark.asyncio
async def test_claude_provider_recognize(sample_image):
    with patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}):
        from ocr_service.core.engines.vlm_providers.claude_provider import ClaudeProvider
        provider = ClaudeProvider(model="claude-sonnet-4-20250514", max_tokens=4096, timeout=30)

        mock_response = MagicMock()
        mock_response.content = [MagicMock(text="Claude extracted")]

        with patch.object(provider, "_client") as mock_client:
            mock_client.messages.create = AsyncMock(return_value=mock_response)
            result = await provider.recognize_region(sample_image, "Extract text")
            assert result.text == "Claude extracted"
            assert result.provider == "claude"


@pytest.mark.asyncio
async def test_gemini_provider_recognize(sample_image):
    with patch.dict("os.environ", {"GOOGLE_API_KEY": "test-key"}):
        from ocr_service.core.engines.vlm_providers.gemini import GeminiProvider
        provider = GeminiProvider(model="gemini-2.0-flash", max_tokens=4096, timeout=30)

        mock_response = MagicMock()
        mock_response.text = "Gemini extracted"

        with patch.object(provider, "_model") as mock_model:
            mock_model.generate_content_async = AsyncMock(return_value=mock_response)
            result = await provider.recognize_region(sample_image, "Extract text")
            assert result.text == "Gemini extracted"
            assert result.provider == "gemini"
