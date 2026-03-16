"""PaddleOCR stub engine — disabled by default, full implementation pending."""
import logging
from typing import Any

from . import OCREngineType
from .engine_manager import OCREngine

logger = logging.getLogger(__name__)


class PaddleOCRStubEngine(OCREngine):
    """Stub for PaddleOCR v5 — slot between Surya and VLM in pipeline."""

    def __init__(self, config: dict[str, Any] = None):
        super().__init__(engine_type=OCREngineType.PADDLE, config=config or {})

    def initialize(self) -> bool:
        logger.info("PaddleOCR v5 integration pending — stub engine, not initializing")
        return False

    def process_image(self, image: Any) -> Any:
        raise NotImplementedError("PaddleOCR v5 integration pending")

    def cleanup(self):
        self.is_initialized = False
