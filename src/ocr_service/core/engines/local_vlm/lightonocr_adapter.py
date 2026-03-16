"""LightOnOCR adapter — wraps lightonai/LightOnOCR-2-1B for full-page OCR."""
import cv2
import numpy as np
import torch
from PIL import Image

from .adapter import LocalOCRAdapter
from .registry import register_adapter


def _import_transformers():
    """Import transformers classes. Separated for testability."""
    from transformers import LightOnOcrForConditionalGeneration, LightOnOcrProcessor
    return LightOnOcrForConditionalGeneration, LightOnOcrProcessor


class LightOnOCRAdapter(LocalOCRAdapter):
    """Adapter for LightOn's LightOnOCR-2-1B VLM."""

    def __init__(self, model_name: str, max_tokens: int = 1024):
        self._model_name = model_name
        self._max_tokens = max_tokens
        self._model = None
        self._processor = None
        self._device: str = "cpu"
        self._dtype: torch.dtype = torch.float32

    def load_model(self, device: str, dtype: torch.dtype) -> None:
        ModelCls, ProcessorCls = _import_transformers()
        self._device = device
        self._dtype = dtype
        self._model = ModelCls.from_pretrained(
            self._model_name, torch_dtype=dtype
        ).to(device)
        self._processor = ProcessorCls.from_pretrained(self._model_name)

    def recognize_page(self, image: np.ndarray) -> tuple[str, float]:
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Convert BGR numpy → PIL RGB
        pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        # HF chat template uses "url" key for both URLs and PIL Image objects
        conversation = [{"role": "user", "content": [{"type": "image", "url": pil_image}]}]

        inputs = self._processor.apply_chat_template(
            conversation,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = {
            k: v.to(device=self._device, dtype=self._dtype) if v.is_floating_point() else v.to(self._device)
            for k, v in inputs.items()
        }

        output_ids = self._model.generate(**inputs, max_new_tokens=self._max_tokens)
        generated_ids = output_ids[0, inputs["input_ids"].shape[1]:]
        text = self._processor.decode(generated_ids, skip_special_tokens=True)

        # LightOnOCR doesn't return confidence — use word count heuristic
        word_count = len(text.split())
        confidence = min(85.0, word_count * 2.0) if word_count > 5 else 30.0

        return text, confidence

    def unload(self) -> None:
        del self._model
        del self._processor
        self._model = None
        self._processor = None
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()

    def is_loaded(self) -> bool:
        return self._model is not None


# Auto-register
register_adapter("lightonocr", LightOnOCRAdapter)
