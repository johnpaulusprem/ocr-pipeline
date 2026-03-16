"""Registry mapping adapter names to their classes."""
from .adapter import LocalOCRAdapter

_ADAPTER_REGISTRY: dict[str, type[LocalOCRAdapter]] = {}


def register_adapter(name: str, cls: type[LocalOCRAdapter]) -> None:
    """Register a local OCR adapter class under a name."""
    _ADAPTER_REGISTRY[name] = cls


def get_adapter(name: str) -> type[LocalOCRAdapter]:
    """Look up a registered adapter class by name."""
    if name not in _ADAPTER_REGISTRY:
        raise KeyError(f"Unknown local VLM adapter: {name!r}. Available: {list(_ADAPTER_REGISTRY.keys())}")
    return _ADAPTER_REGISTRY[name]
