"""Tests for device configuration auto-detection."""
import os
import pytest
from unittest.mock import patch


def test_get_device_config_returns_dataclass():
    from ocr_service.core.engines.device_config import get_device_config, DeviceConfig
    config = get_device_config()
    assert isinstance(config, DeviceConfig)
    assert config.device in ("mps", "cuda", "cpu")
    assert config.surya_det_batch > 0
    assert config.surya_rec_batch > 0


def test_cpu_fallback():
    from ocr_service.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=False):
        config = get_device_config()
        assert config.device == "cpu"
        assert config.surya_det_batch == 8
        assert config.surya_rec_batch == 16


def test_mps_detection():
    from ocr_service.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=True):
        config = get_device_config()
        assert config.device == "mps"
        assert config.surya_det_batch == 32
        assert config.surya_rec_batch == 128


def test_cuda_detection():
    from ocr_service.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=True):
        config = get_device_config()
        assert config.device == "cuda"
        assert config.surya_det_batch == 512
        assert config.surya_rec_batch == 1024


def test_env_var_override():
    from ocr_service.core.engines.device_config import get_device_config
    with patch.dict(os.environ, {
        "SURYA_DEVICE": "cpu",
        "SURYA_DET_BATCH_SIZE": "4",
        "SURYA_REC_BATCH_SIZE": "8",
    }):
        config = get_device_config()
        assert config.device == "cpu"
        assert config.surya_det_batch == 4
        assert config.surya_rec_batch == 8


def test_warm_up_skipped_on_cpu():
    from ocr_service.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=False):
        config = get_device_config()
        assert config.warm_up is False


def test_warm_up_enabled_on_gpu():
    from ocr_service.core.engines.device_config import get_device_config
    with patch("torch.cuda.is_available", return_value=True):
        config = get_device_config()
        assert config.warm_up is True
