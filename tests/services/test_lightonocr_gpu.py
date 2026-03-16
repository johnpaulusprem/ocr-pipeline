import pytest
import numpy as np
from unittest.mock import MagicMock, patch


class TestLightOnOCREngine:
    def test_not_loaded_initially(self):
        from ocr_pipeline.lightonocr_gpu.engine import LightOnOCREngine
        engine = LightOnOCREngine(model_name="test")
        assert engine.is_loaded() is False

    def test_output_format_is_html(self):
        from ocr_pipeline.lightonocr_gpu.engine import LightOnOCREngine
        engine = LightOnOCREngine(model_name="test")
        assert engine.output_format == "html"

    def test_confidence_config_stored(self):
        from ocr_pipeline.lightonocr_gpu.engine import LightOnOCREngine
        conf = {"min_words_for_good": 10, "max_confidence": 90.0}
        engine = LightOnOCREngine(model_name="test", confidence_config=conf)
        assert engine._confidence_config == conf


class TestConfidenceHeuristic:
    def test_few_words_low_confidence(self):
        from ocr_pipeline.lightonocr_gpu.engine import _confidence_heuristic
        config = {"min_words_for_good": 5, "low_confidence": 30.0, "word_multiplier": 2.0, "max_confidence": 85.0}
        assert _confidence_heuristic("hello world", config=config) == 30.0

    def test_many_words_scaled(self):
        from ocr_pipeline.lightonocr_gpu.engine import _confidence_heuristic
        config = {"min_words_for_good": 5, "low_confidence": 30.0, "word_multiplier": 2.0, "max_confidence": 85.0}
        text = " ".join(["word"] * 20)
        assert _confidence_heuristic(text, config=config) == min(85.0, 20 * 2.0)

    def test_capped_at_max(self):
        from ocr_pipeline.lightonocr_gpu.engine import _confidence_heuristic
        config = {"min_words_for_good": 5, "low_confidence": 30.0, "word_multiplier": 2.0, "max_confidence": 85.0}
        text = " ".join(["word"] * 100)
        assert _confidence_heuristic(text, config=config) == 85.0

    def test_custom_config(self):
        from ocr_pipeline.lightonocr_gpu.engine import _confidence_heuristic
        config = {"min_words_for_good": 3, "low_confidence": 10.0, "word_multiplier": 5.0, "max_confidence": 95.0}
        text = "one two three four"  # 4 words > 3
        assert _confidence_heuristic(text, config=config) == min(95.0, 4 * 5.0)

    def test_default_config(self):
        from ocr_pipeline.lightonocr_gpu.engine import _confidence_heuristic
        assert _confidence_heuristic("hello world") == 30.0  # default low_confidence
