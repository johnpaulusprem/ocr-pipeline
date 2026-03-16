"""DSPy module for HI Type classification via LLM (Gemma 3 fallback)."""
import dspy
from fhir_service.dspy_modules.signatures import ClassifyHIType


class ClassifyModule(dspy.Module):
    """Classifies a document when BioLORD confidence is too low."""

    def __init__(self):
        super().__init__()
        self.classify = dspy.ChainOfThought(ClassifyHIType)

    def forward(self, ocr_text: str):
        result = self.classify(ocr_text=ocr_text)
        return result
