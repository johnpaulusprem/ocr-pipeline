"""Collects items until batch is full or timeout expires."""
import time

class Batcher:
    """Batch collector. max_size and timeout_ms come from config/services.yaml."""
    def __init__(self, max_size: int, timeout_ms: int):
        self._max_size = max_size
        self._timeout_ms = timeout_ms
        self._items: list = []
        self._first_add_time: float = 0

    def add(self, item) -> None:
        if not self._items:
            self._first_add_time = time.monotonic()
        self._items.append(item)

    def is_ready(self) -> bool:
        if len(self._items) >= self._max_size:
            return True
        if self._items and (time.monotonic() - self._first_add_time) * 1000 >= self._timeout_ms:
            return True
        return False

    def flush(self) -> list:
        items = self._items
        self._items = []
        self._first_add_time = 0
        return items

    def __len__(self) -> int:
        return len(self._items)
