"""LightOnOCR engine wrapper for handwriting OCR."""
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger(__name__)


def _confidence_heuristic(text: str, config: dict = None) -> float:
    """Confidence heuristic. Returns 0.0-1.0 scale (consistent with Surya)."""
    config = config or {}
    min_words = config.get("min_words_for_good", 5)
    low_conf = config.get("low_confidence", 0.30)
    multiplier = config.get("word_multiplier", 0.02)
    max_conf = config.get("max_confidence", 0.85)
    word_count = len(text.split())
    if word_count > min_words:
        return min(max_conf, word_count * multiplier)
    return low_conf


class LightOnOCREngine:
    output_format = "html"

    def __init__(self, model_name: str = "lightonai/LightOnOCR-2-1B",
                 max_tokens: int = 1024, confidence_config: dict = None):
        self._model_name = model_name
        self._max_tokens = max_tokens
        self._confidence_config = confidence_config or {}
        self._model = None
        self._processor = None
        self._device = None

    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self, device: str = "auto"):
        import torch
        from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
        if device == "auto":
            if torch.cuda.is_available():
                device, dtype = "cuda", torch.bfloat16
            elif torch.backends.mps.is_available():
                device, dtype = "mps", torch.float32
            else:
                device, dtype = "cpu", torch.float32
        else:
            dtype = torch.float32 if device in ("mps", "cpu") else torch.bfloat16
        self._processor = LightOnOcrProcessor.from_pretrained(self._model_name)
        self._model = LightOnOcrForConditionalGeneration.from_pretrained(
            self._model_name, torch_dtype=dtype
        ).to(device)
        self._device = device

    def recognize(self, image: np.ndarray) -> tuple[str, float]:
        if not self.is_loaded():
            raise RuntimeError("LightOnOCR model not loaded. Call load() first.")
        from PIL import Image
        if len(image.shape) == 3 and image.shape[2] == 3:
            pil_image = Image.fromarray(image[:, :, ::-1])
        else:
            pil_image = Image.fromarray(image)
        conversation = [{"role": "user", "content": [{"type": "image", "url": pil_image}]}]
        prompt = self._processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self._processor(prompt, pil_image, return_tensors="pt").to(self._device)
        output = self._model.generate(**inputs, max_new_tokens=self._max_tokens)
        decoded = self._processor.decode(output[0], skip_special_tokens=True)
        text = decoded.split("[ASSISTANT]")[-1].strip() if "[ASSISTANT]" in decoded else decoded
        confidence = _confidence_heuristic(text, self._confidence_config)
        return text, confidence

    def unload(self):
        import torch
        self._model = None
        self._processor = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
