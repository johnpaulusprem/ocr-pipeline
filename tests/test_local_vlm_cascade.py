"""Tests for local VLM cascade integration in ocr_service.py."""
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestDeviceResolution:
    """Test _resolve_device helper."""

    def test_auto_with_cuda(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        with patch.object(torch.cuda, "is_available", return_value=True):
            device, dtype = _resolve_device("auto")
        assert device == "cuda"
        assert dtype == torch.bfloat16

    def test_auto_with_mps(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        with patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(torch.backends.mps, "is_available", return_value=True):
            device, dtype = _resolve_device("auto")
        assert device == "mps"
        assert dtype == torch.float32

    def test_auto_cpu_fallback(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        with patch.object(torch.cuda, "is_available", return_value=False), \
             patch.object(torch.backends.mps, "is_available", return_value=False):
            device, dtype = _resolve_device("auto")
        assert device == "cpu"
        assert dtype == torch.float32

    def test_explicit_mps(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        device, dtype = _resolve_device("mps")
        assert device == "mps"
        assert dtype == torch.float32

    def test_explicit_cuda(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        device, dtype = _resolve_device("cuda")
        assert device == "cuda"
        assert dtype == torch.bfloat16

    def test_explicit_cpu(self):
        import torch
        from ocr_service.api.services.ocr_service import _resolve_device
        device, dtype = _resolve_device("cpu")
        assert device == "cpu"
        assert dtype == torch.float32


class TestLocalVLMIntegration:
    """Test local VLM as cascade fallback."""

    def test_perform_ocr_local_vlm_calls_adapter(self):
        """perform_ocr_local_vlm calls adapter.recognize_page."""
        from ocr_service.api.services.ocr_service import perform_ocr_local_vlm
        mock_adapter = MagicMock()
        mock_adapter.recognize_page.return_value = ("OCR text here", 75.0)
        mock_adapter.is_loaded.return_value = True

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch("ocr_service.api.services.ocr_service._local_vlm_adapter", mock_adapter):
            text, conf = perform_ocr_local_vlm(image)
        assert text == "OCR text here"
        assert conf == 75.0
        mock_adapter.recognize_page.assert_called_once()

    def test_perform_ocr_local_vlm_lazy_loads(self):
        """perform_ocr_local_vlm loads adapter if not yet loaded."""
        from ocr_service.api.services.ocr_service import perform_ocr_local_vlm
        mock_adapter = MagicMock()
        mock_adapter.is_loaded.return_value = False
        mock_adapter.recognize_page.return_value = ("text", 70.0)

        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch("ocr_service.api.services.ocr_service._local_vlm_adapter", mock_adapter), \
             patch("ocr_service.api.services.ocr_service._resolve_device", return_value=("cpu", __import__("torch").float32)):
            text, conf = perform_ocr_local_vlm(image)
        mock_adapter.load_model.assert_called_once()

    def test_perform_ocr_auto_falls_through_to_local_vlm(self):
        """Auto mode reaches local VLM when Surya and Tesseract produce poor results."""
        import ocr_service.api.services.ocr_service as svc

        image = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch.object(svc, "SURYA_AVAILABLE", True), \
             patch.object(svc, "perform_ocr_surya", return_value=("bad", 20.0)), \
             patch.object(svc, "perform_ocr_tesseract", return_value=("also bad", 25.0)), \
             patch.object(svc, "LOCAL_VLM_AVAILABLE", True), \
             patch.object(svc, "perform_ocr_local_vlm", return_value=("good VLM text from the model", 80.0)):
            text, conf, engine = svc.perform_ocr(image, "auto")

        assert engine == "local_vlm"
        assert "good VLM text" in text
        assert conf == 80.0

    def test_perform_ocr_auto_stops_at_surya_if_good(self):
        """Auto mode returns Surya result when it's good quality."""
        import ocr_service.api.services.ocr_service as svc

        image = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch.object(svc, "SURYA_AVAILABLE", True), \
             patch.object(svc, "perform_ocr_surya", return_value=("Great Surya text with lots of words and high confidence", 90.0)):
            text, conf, engine = svc.perform_ocr(image, "auto")

        assert engine == "surya"
        assert conf == 90.0

    def test_perform_ocr_local_vlm_engine_direct(self):
        """Direct engine='local_vlm' routes to local VLM."""
        import ocr_service.api.services.ocr_service as svc

        image = np.zeros((100, 100, 3), dtype=np.uint8)

        with patch.object(svc, "LOCAL_VLM_AVAILABLE", True), \
             patch.object(svc, "perform_ocr_local_vlm", return_value=("direct vlm text result here", 78.0)):
            text, conf, engine = svc.perform_ocr(image, "local_vlm")

        assert engine == "local_vlm"
        assert conf == 78.0


class TestEasyOCRRemoved:
    """Verify EasyOCR is fully removed from the service."""

    def test_no_easyocr_import(self):
        """The module should not import easyocr."""
        import ocr_service.api.services.ocr_service as svc
        assert not hasattr(svc, "EASYOCR_AVAILABLE")

    def test_no_easyocr_in_health_model(self):
        """HealthResponse should not have easyocr_available field."""
        from ocr_service.api.services.ocr_service import HealthResponse
        fields = HealthResponse.model_fields
        assert "easyocr_available" not in fields
        assert "local_vlm_available" in fields

    def test_no_easyocr_engine_option(self):
        """engine='easyocr' should not be a valid route."""
        import ocr_service.api.services.ocr_service as svc
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        text, conf, engine = svc.perform_ocr(image, "easyocr")
        assert engine != "easyocr"
