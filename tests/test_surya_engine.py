"""Tests for Surya OCR engine wrapper."""
import numpy as np
import pytest
from unittest.mock import patch, MagicMock


@pytest.fixture
def mock_surya_predictors():
    """Mock Surya predictors to avoid loading real models in tests."""
    mock_foundation = MagicMock()
    mock_recognition = MagicMock()
    mock_detection = MagicMock()
    mock_layout = MagicMock()

    with patch("ocr_service.core.engines.surya_engine.HAS_SURYA", True), \
         patch("ocr_service.core.engines.surya_engine.FoundationPredictor", return_value=mock_foundation), \
         patch("ocr_service.core.engines.surya_engine.RecognitionPredictor", return_value=mock_recognition), \
         patch("ocr_service.core.engines.surya_engine.DetectionPredictor", return_value=mock_detection), \
         patch("ocr_service.core.engines.surya_engine.LayoutPredictor", return_value=mock_layout):
        yield {
            "foundation": mock_foundation,
            "recognition": mock_recognition,
            "detection": mock_detection,
            "layout": mock_layout,
        }


def _make_mock_text_line(text="Patient Name: John", confidence=0.95, bbox=(10, 20, 200, 40)):
    line = MagicMock()
    line.text = text
    line.confidence = confidence
    line.bbox = list(bbox)
    line.polygon = [[bbox[0], bbox[1]], [bbox[2], bbox[1]], [bbox[2], bbox[3]], [bbox[0], bbox[3]]]
    return line


def _make_mock_prediction(text_lines=None):
    pred = MagicMock()
    if text_lines is None:
        text_lines = [_make_mock_text_line()]
    pred.text_lines = text_lines
    pred.image_bbox = [0, 0, 800, 600]
    return pred


def test_engine_initializes(mock_surya_predictors):
    from ocr_service.core.engines.surya_engine import SuryaEngine
    engine = SuryaEngine()
    assert engine.initialize() is True
    assert engine.is_initialized is True


def test_engine_not_initialized_before_init():
    with patch("ocr_service.core.engines.surya_engine.FoundationPredictor"), \
         patch("ocr_service.core.engines.surya_engine.RecognitionPredictor"), \
         patch("ocr_service.core.engines.surya_engine.DetectionPredictor"), \
         patch("ocr_service.core.engines.surya_engine.LayoutPredictor"):
        from ocr_service.core.engines.surya_engine import SuryaEngine
        engine = SuryaEngine()
        assert engine.is_initialized is False


def test_recognize_text_returns_result(mock_surya_predictors):
    from ocr_service.core.engines.surya_engine import SuryaEngine, SuryaOCRResult

    mock_pred = _make_mock_prediction([
        _make_mock_text_line("Patient Name: John Doe", 0.95, (10, 20, 300, 40)),
        _make_mock_text_line("DOB: 1990-01-15", 0.92, (10, 50, 250, 70)),
    ])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    result = engine.recognize_text(image)

    assert isinstance(result, SuryaOCRResult)
    assert "Patient Name: John Doe" in result.text
    assert "DOB: 1990-01-15" in result.text
    assert result.confidence > 0
    assert result.processing_time >= 0
    assert len(result.line_bboxes) == 2


def test_recognize_text_with_region_bbox(mock_surya_predictors):
    from ocr_service.core.engines.surya_engine import SuryaEngine

    mock_pred = _make_mock_prediction([_make_mock_text_line("Test", 0.90)])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    result = engine.recognize_text(image, region_bbox=(10, 20, 300, 200))
    assert result.text == "Test"


def test_recognize_text_empty_result(mock_surya_predictors):
    from ocr_service.core.engines.surya_engine import SuryaEngine

    mock_pred = _make_mock_prediction([])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    result = engine.recognize_text(image)
    assert result.text == ""
    assert result.confidence == 0.0


def test_cleanup(mock_surya_predictors):
    from ocr_service.core.engines.surya_engine import SuryaEngine
    engine = SuryaEngine()
    engine.initialize()
    engine.cleanup()
    assert engine.is_initialized is False


def test_recognize_text_without_init_raises(mock_surya_predictors):
    from ocr_service.core.engines.surya_engine import SuryaEngine
    engine = SuryaEngine()
    image = np.zeros((600, 800, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError, match="not initialized"):
        engine.recognize_text(image)


def test_recognize_text_with_layout_detection(mock_surya_predictors):
    """Test layout detection path."""
    from ocr_service.core.engines.surya_engine import SuryaEngine

    mock_pred = _make_mock_prediction([
        _make_mock_text_line("Header", 0.98, (10, 10, 400, 30)),
        _make_mock_text_line("Body text", 0.93, (10, 50, 400, 70)),
    ])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    # Mock layout predictor
    mock_layout_result = MagicMock()
    mock_layout_result.bboxes = []
    mock_surya_predictors["layout"].return_value = [mock_layout_result]

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    result = engine.recognize_text(image, detect_layout=True)
    assert "Header" in result.text
    assert "Body text" in result.text


def test_recognize_text_grayscale_image(mock_surya_predictors):
    """Test with single-channel grayscale image input."""
    from ocr_service.core.engines.surya_engine import SuryaEngine

    mock_pred = _make_mock_prediction([_make_mock_text_line("Grayscale", 0.88)])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    engine = SuryaEngine()
    engine.initialize()

    # Grayscale image (2D, no color channels)
    image = np.zeros((600, 800), dtype=np.uint8)
    result = engine.recognize_text(image)
    assert result.text == "Grayscale"


def test_recognize_text_handles_recognition_error(mock_surya_predictors):
    """Test that recognition errors are handled gracefully."""
    from ocr_service.core.engines.surya_engine import SuryaEngine

    mock_surya_predictors["recognition"].side_effect = RuntimeError("Model crashed")

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    with pytest.raises(RuntimeError):
        engine.recognize_text(image)


def test_device_config_auto_detection():
    """Test DeviceConfig auto-detection."""
    from ocr_service.core.engines.device_config import get_device_config

    config = get_device_config()
    assert config.device in ("mps", "cuda", "cpu")
    assert config.surya_det_batch > 0
    assert config.surya_rec_batch > 0


def test_device_config_env_override():
    """Test DeviceConfig environment variable overrides."""
    import os
    from ocr_service.core.engines.device_config import get_device_config

    os.environ["SURYA_DEVICE"] = "cpu"
    os.environ["SURYA_DET_BATCH_SIZE"] = "4"
    os.environ["SURYA_REC_BATCH_SIZE"] = "8"
    try:
        config = get_device_config()
        assert config.device == "cpu"
        assert config.surya_det_batch == 4
        assert config.surya_rec_batch == 8
    finally:
        del os.environ["SURYA_DEVICE"]
        del os.environ["SURYA_DET_BATCH_SIZE"]
        del os.environ["SURYA_REC_BATCH_SIZE"]


def test_engine_double_initialize(mock_surya_predictors):
    """Test that double initialization doesn't raise."""
    from ocr_service.core.engines.surya_engine import SuryaEngine
    engine = SuryaEngine()
    assert engine.initialize() is True
    assert engine.initialize() is True  # Should be idempotent
    assert engine.is_initialized is True


def test_cleanup_without_init(mock_surya_predictors):
    """Test that cleanup on uninitialized engine doesn't raise."""
    from ocr_service.core.engines.surya_engine import SuryaEngine
    engine = SuryaEngine()
    engine.cleanup()  # Should not raise
    assert engine.is_initialized is False


def test_cleanup_clears_device_cache(mock_surya_predictors):
    """Test that cleanup calls device-specific cache clearing."""
    from ocr_service.core.engines.surya_engine import SuryaEngine
    import ocr_service.core.engines.surya_engine as surya_module

    engine = SuryaEngine()
    engine.initialize()

    mock_torch = MagicMock()
    mock_torch.backends.mps.is_available.return_value = True
    mock_torch.cuda.is_available.return_value = False

    with patch.object(surya_module, "torch", mock_torch):
        engine.cleanup()
        mock_torch.mps.empty_cache.assert_called_once()

    assert engine.is_initialized is False


def test_recognize_text_returns_per_line_data(mock_surya_predictors):
    """Test that SuryaOCRResult includes per-line text and confidence."""
    from ocr_service.core.engines.surya_engine import SuryaEngine, SuryaOCRResult

    mock_pred = _make_mock_prediction([
        _make_mock_text_line("Line One", 0.95, (10, 20, 300, 40)),
        _make_mock_text_line("Line Two", 0.88, (10, 50, 250, 70)),
    ])
    mock_surya_predictors["recognition"].return_value = [mock_pred]

    engine = SuryaEngine()
    engine.initialize()

    image = np.zeros((600, 800, 3), dtype=np.uint8)
    result = engine.recognize_text(image)

    assert result.line_texts == ["Line One", "Line Two"]
    assert result.line_confidences == [0.95, 0.88]
    assert len(result.line_texts) == len(result.line_bboxes)


def test_cleanup_clears_cuda_cache(mock_surya_predictors):
    """Test that cleanup calls CUDA cache clearing when on CUDA."""
    from ocr_service.core.engines.surya_engine import SuryaEngine
    import ocr_service.core.engines.surya_engine as surya_module

    engine = SuryaEngine()
    engine.initialize()

    mock_torch = MagicMock()
    mock_torch.backends.mps.is_available.return_value = False
    mock_torch.cuda.is_available.return_value = True

    with patch.object(surya_module, "torch", mock_torch):
        engine.cleanup()
        mock_torch.cuda.empty_cache.assert_called_once()

    assert engine.is_initialized is False
