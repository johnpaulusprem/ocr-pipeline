"""Local VLM adapter package for pluggable OCR models."""
from .adapter import LocalOCRAdapter
from .registry import register_adapter, get_adapter

# Import built-in adapters to trigger auto-registration.
# This ensures get_adapter("lightonocr") works whenever the package is imported.
from . import lightonocr_adapter as _  # noqa: F401

__all__ = ["LocalOCRAdapter", "register_adapter", "get_adapter"]
