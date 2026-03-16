"""Device auto-detection and batch size configuration for OCR engines."""
import os
import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceConfig:
    """Device and batch size configuration."""
    device: str
    surya_det_batch: int
    surya_rec_batch: int
    warm_up: bool


# Default batch sizes per device
_DEVICE_DEFAULTS = {
    "mps": {"surya_det_batch": 32, "surya_rec_batch": 128, "warm_up": True},
    "cuda": {"surya_det_batch": 512, "surya_rec_batch": 1024, "warm_up": True},
    "cpu": {"surya_det_batch": 8, "surya_rec_batch": 16, "warm_up": False},
}


def _detect_device() -> str:
    """Auto-detect best available device."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_device_config() -> DeviceConfig:
    """Get device config with env var overrides.

    Environment variables:
        SURYA_DEVICE: Override device (mps, cuda, cpu)
        SURYA_DET_BATCH_SIZE: Override detection batch size
        SURYA_REC_BATCH_SIZE: Override recognition batch size
    """
    device = os.environ.get("SURYA_DEVICE", _detect_device())
    defaults = _DEVICE_DEFAULTS.get(device, _DEVICE_DEFAULTS["cpu"])

    config = DeviceConfig(
        device=device,
        surya_det_batch=int(os.environ.get("SURYA_DET_BATCH_SIZE", defaults["surya_det_batch"])),
        surya_rec_batch=int(os.environ.get("SURYA_REC_BATCH_SIZE", defaults["surya_rec_batch"])),
        warm_up=defaults["warm_up"],
    )

    logger.info(f"Device config: {config}")
    return config
