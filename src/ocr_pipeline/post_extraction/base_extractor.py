"""Base extractor interface — pluggable per industry."""
from abc import ABC, abstractmethod


class BaseExtractor(ABC):
    @abstractmethod
    def extract(self, text: str, doc_type: str) -> dict:
        ...
