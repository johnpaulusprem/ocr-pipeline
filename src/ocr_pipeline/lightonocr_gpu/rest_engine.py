"""LightOnOCR REST API engine — calls external LightOnOCR endpoint instead of local GPU.

Expects an OpenAI-compatible vision endpoint (vLLM-style chat/completions).

Configure via config/services.yaml OR environment variables (env takes precedence):

  services.yaml:
    lightonocr_gpu:
      api_url: "http://lightonocr-server:8005/v1/chat/completions"
      api_model: "lightonai/LightOnOCR-2-1B"
      api_timeout: 120

  Environment variables:
    LIGHTONOCR_API_URL      - API endpoint URL (overrides config api_url)
    LIGHTONOCR_API_MODEL    - Model identifier (default: lightonai/LightOnOCR-2-1B)
    LIGHTONOCR_API_TIMEOUT  - Request timeout in seconds (default: 120)
"""
import base64
import json
import logging
import os
import time

import cv2
import numpy as np
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

logger = logging.getLogger(__name__)


def _confidence_heuristic(text: str, config: dict = None) -> float:
    """Confidence heuristic. Returns 0.0-1.0 scale."""
    config = config or {}
    min_words = config.get("min_words_for_good", 5)
    low_conf = config.get("low_confidence", 0.30)
    multiplier = config.get("word_multiplier", 0.02)
    max_conf = config.get("max_confidence", 0.85)
    word_count = len(text.split())
    if word_count > min_words:
        return min(max_conf, word_count * multiplier)
    return low_conf


def _image_to_data_url(image: np.ndarray) -> str:
    """Encode numpy BGR image as a base64 PNG data URL."""
    _, encoded = cv2.imencode(".png", image)
    b64 = base64.b64encode(encoded.tobytes()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def _extract_text_from_response(result: dict) -> str:
    """Extract text from OpenAI-compatible chat-completions response."""
    if isinstance(result, str):
        return result.strip()
    if not isinstance(result, dict):
        return str(result).strip()

    choices = result.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message")
        if isinstance(msg, dict) and msg.get("content"):
            return str(msg["content"]).strip()
        if choices[0].get("text"):
            return str(choices[0]["text"]).strip()

    for key in ("text", "extracted_text", "output", "content", "result"):
        val = result.get(key)
        if isinstance(val, str):
            return val.strip()
    return ""


class LightOnOCRRESTEngine:
    """Drop-in replacement for LightOnOCREngine that calls an external REST API.

    Environment variables override config values:
      LIGHTONOCR_API_URL, LIGHTONOCR_API_MODEL, LIGHTONOCR_API_TIMEOUT
    """

    output_format = "html"

    def __init__(self, config: dict):
        self._api_url = os.environ.get("LIGHTONOCR_API_URL", config.get("api_url", "")).rstrip("/")
        self._model_id = os.environ.get("LIGHTONOCR_API_MODEL",
                                        config.get("api_model", config.get("model", "lightonai/LightOnOCR-2-1B")))
        self._max_tokens = int(config.get("max_tokens", 1024))
        self._timeout = int(os.environ.get("LIGHTONOCR_API_TIMEOUT", config.get("api_timeout", 120)))
        self._confidence_config = config.get("confidence_heuristic", {})
        self._is_loaded = False

    def is_loaded(self) -> bool:
        return self._is_loaded

    def load(self, device: str = "auto"):
        """Verify the REST API is reachable. Device param ignored for REST mode."""
        if not self._api_url:
            raise RuntimeError("LightOnOCR REST engine: no api_url (set LIGHTONOCR_API_URL or config api_url)")
        try:
            base_url = self._api_url.rsplit("/v1", 1)[0] if "/v1" in self._api_url else self._api_url
            health_url = f"{base_url}/health"
            req = Request(health_url, method="GET")
            with urlopen(req, timeout=5) as resp:
                logger.info(f"LightOnOCR REST API healthy: {base_url} (status={resp.status})")
        except Exception as e:
            logger.warning(f"LightOnOCR REST API health check failed: {e}. Will try anyway.")
        self._is_loaded = True
        logger.info(f"LightOnOCR REST engine: url={self._api_url}, model={self._model_id}")

    def recognize(self, image: np.ndarray) -> tuple[str, float]:
        """Perform OCR on a single image via the REST API.

        Returns (text, confidence) — same interface as local engine.
        """
        if not self._is_loaded:
            raise RuntimeError("LightOnOCR REST engine not loaded. Call load() first.")

        data_url = _image_to_data_url(image)

        payload = {
            "model": self._model_id,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            "max_tokens": self._max_tokens,
            "temperature": 0.0,
        }

        body = json.dumps(payload).encode("utf-8")
        req = Request(self._api_url, data=body, headers={"Content-Type": "application/json"}, method="POST")

        start = time.time()
        try:
            with urlopen(req, timeout=self._timeout) as resp:
                response_body = resp.read().decode("utf-8")
                elapsed = round(time.time() - start, 3)
                logger.debug(f"LightOnOCR REST API responded in {elapsed}s")
                result = json.loads(response_body)
        except HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace") if e.fp else ""
            logger.error(f"LightOnOCR REST API HTTP {e.code}: {error_body[:500]}")
            raise RuntimeError(f"LightOnOCR REST API returned HTTP {e.code}") from e
        except URLError as e:
            logger.error(f"LightOnOCR REST API connection error: {e.reason}")
            raise RuntimeError(f"LightOnOCR REST API connection failed: {e.reason}") from e

        text = _extract_text_from_response(result)

        # Handle [ASSISTANT] marker if present (LightOnOCR-specific)
        if "[ASSISTANT]" in text:
            text = text.split("[ASSISTANT]")[-1].strip()

        confidence = _confidence_heuristic(text, self._confidence_config)
        logger.info(f"LightOnOCR REST: {len(text.split())} words, confidence {confidence:.2f}")
        return text, confidence

    def unload(self):
        """No local resources to clean up."""
        self._is_loaded = False
