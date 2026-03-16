import pytest
import numpy as np
from unittest.mock import MagicMock, patch

class TestSuryaBatchEngine:
    @patch("ocr_pipeline.surya_gpu.engine.HAS_SURYA", False)
    def test_initialize_fails_without_surya(self):
        from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
        engine = SuryaBatchEngine()
        assert engine.initialize() is False

    def test_recognize_batch_returns_list(self):
        from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
        engine = SuryaBatchEngine()
        engine._recognition_predictor = MagicMock()
        engine._detection_predictor = MagicMock()
        engine.is_initialized = True
        mock_line = MagicMock()
        mock_line.text = "Hello"
        mock_line.confidence = 0.95
        mock_line.bbox = [0, 0, 100, 20]
        mock_pred = MagicMock()
        mock_pred.text_lines = [mock_line]
        mock_pred.image_bbox = [0, 0, 200, 300]
        engine._recognition_predictor.return_value = [mock_pred, mock_pred]
        images = [np.zeros((100, 200, 3), dtype=np.uint8)] * 2
        results = engine.recognize_batch(images)
        assert len(results) == 2
        assert results[0].text == "Hello"
        assert results[0].confidence == 0.95

    def test_layout_batch_returns_regions(self):
        from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
        engine = SuryaBatchEngine()
        engine._layout_predictor = MagicMock()
        engine.is_initialized = True
        mock_box = MagicMock()
        mock_box.label = "Text"
        mock_box.bbox = [10, 20, 300, 400]
        mock_box.position = 0
        mock_pred = MagicMock()
        mock_pred.bboxes = [mock_box]
        engine._layout_predictor.return_value = [mock_pred]
        images = [np.zeros((100, 200, 3), dtype=np.uint8)]
        results = engine.layout_batch(images)
        assert len(results) == 1
        assert results[0]["regions"][0]["label"] == "Text"

    def test_recognize_batch_empty_lines(self):
        from ocr_pipeline.surya_gpu.engine import SuryaBatchEngine
        engine = SuryaBatchEngine()
        engine._recognition_predictor = MagicMock()
        engine._detection_predictor = MagicMock()
        engine.is_initialized = True
        mock_pred = MagicMock()
        mock_pred.text_lines = []
        engine._recognition_predictor.return_value = [mock_pred]
        results = engine.recognize_batch([np.zeros((100, 200, 3), dtype=np.uint8)])
        assert results[0].text == ""
        assert results[0].confidence == 0.0

class TestBatcher:
    def test_collects_until_full(self):
        from ocr_pipeline.surya_gpu.batcher import Batcher
        batcher = Batcher(max_size=3, timeout_ms=5000)
        batcher.add("a")
        batcher.add("b")
        batcher.add("c")
        assert batcher.is_ready()
        batch = batcher.flush()
        assert len(batch) == 3

    def test_empty_flush(self):
        from ocr_pipeline.surya_gpu.batcher import Batcher
        batcher = Batcher(max_size=10, timeout_ms=500)
        assert batcher.flush() == []

    def test_not_ready_when_partial(self):
        from ocr_pipeline.surya_gpu.batcher import Batcher
        batcher = Batcher(max_size=5, timeout_ms=5000)
        batcher.add("a")
        assert not batcher.is_ready()

    def test_len(self):
        from ocr_pipeline.surya_gpu.batcher import Batcher
        batcher = Batcher(max_size=10, timeout_ms=500)
        batcher.add("x")
        batcher.add("y")
        assert len(batcher) == 2
