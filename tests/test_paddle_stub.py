"""Tests for PaddleOCR stub engine."""
import pytest


def test_paddle_stub_initialize_returns_false():
    from ocr_service.core.engines.paddle_engine import PaddleOCRStubEngine
    engine = PaddleOCRStubEngine()
    assert engine.initialize() is False


def test_paddle_stub_process_image_raises():
    from ocr_service.core.engines.paddle_engine import PaddleOCRStubEngine
    engine = PaddleOCRStubEngine()
    with pytest.raises(NotImplementedError, match="PaddleOCR v5 integration pending"):
        engine.process_image(None)


def test_paddle_stub_cleanup_no_error():
    from ocr_service.core.engines.paddle_engine import PaddleOCRStubEngine
    engine = PaddleOCRStubEngine()
    engine.cleanup()  # Should not raise
