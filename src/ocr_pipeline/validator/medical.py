"""Medical document validator. All keywords from config."""
import re
from typing import Optional
import numpy as np
from ocr_pipeline.validator.base import DocumentValidator

class MedicalValidator(DocumentValidator):
    def __init__(self, config: dict = None):
        config = config or {}
        self._keywords = set(config.get("medical_keywords", []))
        self._doc_type_patterns = {k: set(v) for k, v in config.get("doc_type_patterns", {}).items()}
        self._min_score = config.get("min_keyword_score", 0.3)
        self._keywords_for_match = config.get("keywords_for_match", 5)

    def validate(self, image: Optional[np.ndarray], text: Optional[str] = None) -> dict:
        if not text:
            return {"is_target": False, "doc_type": "unknown", "confidence": 0.0,
                    "rejection_reason": "No text available for classification"}
        words = set(re.findall(r'\b\w+\b', text.lower()))
        matches = words & self._keywords
        score = min(1.0, len(matches) / max(self._keywords_for_match, 1))
        if score < self._min_score:
            return {"is_target": False, "doc_type": "unknown", "confidence": 1.0 - score,
                    "rejection_reason": f"Only {len(matches)} keywords found"}
        best_type = "unknown_medical"
        best_overlap = 0
        for dtype, keywords in self._doc_type_patterns.items():
            overlap = len(words & keywords)
            if overlap > best_overlap:
                best_overlap = overlap
                best_type = dtype
        return {"is_target": True, "doc_type": best_type, "confidence": score}
