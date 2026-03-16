"""Document validator interface — pluggable per industry."""
from abc import ABC, abstractmethod
from typing import Optional
import numpy as np

class DocumentValidator(ABC):
    @abstractmethod
    def validate(self, image: Optional[np.ndarray], text: Optional[str] = None) -> dict:
        """Returns {is_target, doc_type, confidence, rejection_reason?}."""
        ...
