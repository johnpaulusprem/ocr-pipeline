"""Surya OCR engine wrapper — detection, recognition, layout analysis."""
import logging
import os
import time
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from .device_config import get_device_config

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
    FoundationPredictor = None
    RecognitionPredictor = None
    DetectionPredictor = None
    LayoutPredictor = None
    HAS_SURYA = False


@dataclass
class SuryaOCRResult:
    """Result from Surya OCR processing."""
    text: str
    confidence: float
    processing_time: float
    line_bboxes: List[List[int]] = field(default_factory=list)
    line_texts: List[str] = field(default_factory=list)
    line_confidences: List[float] = field(default_factory=list)
    layout_info: Optional[Dict[str, Any]] = None
    reading_order: Optional[List[int]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class SuryaEngine:
    """Surya OCR engine with auto device detection and lazy model loading."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.is_initialized = False
        self._device_config = get_device_config()
        self._recognition_predictor = None
        self._detection_predictor = None
        self._layout_predictor = None
        self._warm_up_complete = False
        self.logger = logging.getLogger(f"{__name__}.surya")

    def initialize(self) -> bool:
        """Initialize Surya models. Returns True if successful."""
        if not HAS_SURYA:
            self.logger.error("surya-ocr package not installed")
            return False

        try:
            # Set device via environment before loading models
            os.environ["TORCH_DEVICE"] = self._device_config.device
            os.environ["DETECTOR_BATCH_SIZE"] = str(self._device_config.surya_det_batch)
            os.environ["RECOGNITION_BATCH_SIZE"] = str(self._device_config.surya_rec_batch)

            # Share one FoundationPredictor to avoid doubling memory (~4-6GB each)
            foundation = FoundationPredictor()
            self._recognition_predictor = RecognitionPredictor(foundation)
            self._detection_predictor = DetectionPredictor()
            self._layout_predictor = LayoutPredictor(foundation)

            self.is_initialized = True
            self.logger.info(
                f"Surya initialized on {self._device_config.device} "
                f"(det_batch={self._device_config.surya_det_batch}, "
                f"rec_batch={self._device_config.surya_rec_batch})"
            )

            # Background warm-up
            if self._device_config.warm_up:
                thread = threading.Thread(target=self._warm_up, daemon=True)
                thread.start()

            return True

        except Exception as e:
            self.logger.error(f"Surya initialization failed: {e}")
            self.is_initialized = False
            return False

    def _warm_up(self):
        """Run a dummy image through the pipeline to warm up models."""
        try:
            dummy = Image.fromarray(np.zeros((100, 200, 3), dtype=np.uint8))
            self._recognition_predictor([dummy], det_predictor=self._detection_predictor)
            self._warm_up_complete = True
            self.logger.info("Surya warm-up complete")
        except Exception as e:
            self.logger.warning(f"Surya warm-up failed: {e}")

    def recognize_text(
        self,
        image: np.ndarray,
        region_bbox: Optional[Tuple[int, int, int, int]] = None,
        detect_layout: bool = False,
        reading_order: bool = False,
    ) -> SuryaOCRResult:
        """Process image and extract text using Surya.

        Args:
            image: Input image as numpy array (BGR or RGB, HxWxC)
            region_bbox: Optional (x1, y1, x2, y2) to crop before processing
            detect_layout: Run layout analysis
            reading_order: Include reading order in results

        Returns:
            SuryaOCRResult with extracted text and metadata
        """
        if not self.is_initialized:
            raise RuntimeError("Surya engine not initialized. Call initialize() first.")

        start_time = time.time()

        # Crop to region if specified
        if region_bbox is not None:
            x1, y1, x2, y2 = region_bbox
            image = image[y1:y2, x1:x2]

        # Convert numpy (BGR) to PIL (RGB)
        if len(image.shape) == 3 and image.shape[2] == 3:
            pil_image = Image.fromarray(image[:, :, ::-1])
        else:
            pil_image = Image.fromarray(image)

        # Run recognition (includes detection)
        predictions = self._recognition_predictor(
            [pil_image], det_predictor=self._detection_predictor
        )

        # Extract results
        pred = predictions[0]
        lines = pred.text_lines

        if not lines:
            return SuryaOCRResult(
                text="",
                confidence=0.0,
                processing_time=time.time() - start_time,
                line_bboxes=[],
                line_texts=[],
                line_confidences=[],
                metadata={"engine": "surya", "device": self._device_config.device},
            )

        text = "\n".join(line.text for line in lines)
        avg_confidence = sum(line.confidence for line in lines) / len(lines)
        line_bboxes = [line.bbox for line in lines]
        line_texts = [line.text for line in lines]
        line_confidences = [line.confidence for line in lines]

        # Optional layout analysis
        layout_info = None
        layout_reading_order = None
        if detect_layout:
            layout_preds = self._layout_predictor([pil_image])
            layout_pred = layout_preds[0]
            layout_info = {
                "regions": [
                    {
                        "label": box.label,
                        "bbox": box.bbox,
                        "position": box.position,
                    }
                    for box in layout_pred.bboxes
                ]
            }
            if reading_order:
                layout_reading_order = [box.position for box in layout_pred.bboxes]

        processing_time = time.time() - start_time

        return SuryaOCRResult(
            text=text,
            confidence=avg_confidence,
            processing_time=processing_time,
            line_bboxes=line_bboxes,
            line_texts=line_texts,
            line_confidences=line_confidences,
            layout_info=layout_info,
            reading_order=layout_reading_order,
            metadata={
                "engine": "surya",
                "device": self._device_config.device,
                "num_lines": len(lines),
                "image_bbox": pred.image_bbox,
            },
        )

    def cleanup(self):
        """Clean up Surya engine resources and clear device cache."""
        self._recognition_predictor = None
        self._detection_predictor = None
        self._layout_predictor = None
        self.is_initialized = False

        # Device-aware cache clearing
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    logger.info("Cleared CUDA cache")
                elif torch.backends.mps.is_available():
                    torch.mps.empty_cache()
                    logger.info("Cleared MPS cache")
            except Exception as e:
                logger.warning(f"Failed to clear device cache: {e}")

        logger.info("Surya engine cleaned up")
