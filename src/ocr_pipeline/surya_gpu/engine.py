"""Surya engine with batch recognition and layout analysis."""
import logging
import os
import time
from dataclasses import dataclass, field
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

try:
    import torch
except ImportError:
    torch = None

try:
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    from surya.layout import LayoutPredictor
    HAS_SURYA = True
except ImportError:
    HAS_SURYA = False

@dataclass
class OCRResult:
    text: str
    confidence: float
    processing_time: float = 0.0
    line_bboxes: list = field(default_factory=list)
    line_texts: list = field(default_factory=list)
    line_confidences: list = field(default_factory=list)

class SuryaBatchEngine:
    def __init__(self):
        self.is_initialized = False
        self._recognition_predictor = None
        self._detection_predictor = None
        self._layout_predictor = None

    def initialize(self) -> bool:
        if not HAS_SURYA:
            logger.error("surya-ocr not installed")
            return False
        try:
            device = "cuda" if torch and torch.cuda.is_available() else "cpu"
            if torch and torch.backends.mps.is_available():
                device = "mps"
            os.environ["TORCH_DEVICE"] = device
            foundation = FoundationPredictor()
            self._recognition_predictor = RecognitionPredictor(foundation)
            self._detection_predictor = DetectionPredictor()
            self._layout_predictor = LayoutPredictor(foundation)
            self.is_initialized = True
            return True
        except Exception as e:
            logger.error(f"Surya init failed: {e}")
            return False

    def recognize_batch(self, images: list[np.ndarray]) -> list[OCRResult]:
        if not self.is_initialized:
            raise RuntimeError("SuryaBatchEngine not initialized. Call initialize() first.")
        if not images:
            return []
        start = time.time()
        pil_images = []
        for img in images:
            if len(img.shape) == 3 and img.shape[2] == 3:
                pil_images.append(Image.fromarray(img[:, :, ::-1]))
            else:
                pil_images.append(Image.fromarray(img))
        predictions = self._recognition_predictor(pil_images, det_predictor=self._detection_predictor)
        elapsed = time.time() - start
        per_image = elapsed / len(images) if images else 0
        results = []
        for pred in predictions:
            lines = pred.text_lines
            if not lines:
                results.append(OCRResult(text="", confidence=0.0, processing_time=per_image))
                continue
            text = "\n".join(l.text for l in lines)
            conf = sum(l.confidence for l in lines) / len(lines)
            results.append(OCRResult(
                text=text, confidence=conf, processing_time=per_image,
                line_bboxes=[l.bbox for l in lines],
                line_texts=[l.text for l in lines],
                line_confidences=[l.confidence for l in lines],
            ))
        return results

    def layout_batch(self, images: list[np.ndarray]) -> list[dict]:
        if not self.is_initialized:
            raise RuntimeError("SuryaBatchEngine not initialized. Call initialize() first.")
        if not images:
            return []
        pil_images = []
        for img in images:
            if len(img.shape) == 3 and img.shape[2] == 3:
                pil_images.append(Image.fromarray(img[:, :, ::-1]))
            else:
                pil_images.append(Image.fromarray(img))
        layout_preds = self._layout_predictor(pil_images)
        results = []
        for pred in layout_preds:
            regions = [{"label": box.label, "bbox": box.bbox, "position": box.position} for box in pred.bboxes]
            results.append({"regions": regions})
        return results

    def cleanup(self):
        """Release GPU memory."""
        self._recognition_predictor = None
        self._detection_predictor = None
        self._layout_predictor = None
        self.is_initialized = False
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass
        logger.info("Surya engine cleaned up")
