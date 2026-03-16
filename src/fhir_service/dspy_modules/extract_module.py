"""DSPy module for template-guided structured extraction via LLM."""
import json
import dspy
from fhir_service.dspy_modules.signatures import ExtractToTemplate
from fhir_service.dspy_modules.assertions import validate_json, matches_schema


class ExtractModule(dspy.Module):
    """Extracts structured data from OCR text into an HI Type template."""

    def __init__(self):
        super().__init__()
        self.extract = dspy.ChainOfThought(ExtractToTemplate)

    def forward(self, ocr_text: str, hi_type: str, template_schema: str):
        result = self.extract(
            ocr_text=ocr_text,
            hi_type=hi_type,
            template_schema=template_schema,
        )
        filled = result.filled_json
        if not validate_json(filled):
            dspy.Assert(False, "Output is not valid JSON")
        template = json.loads(template_schema)
        if not matches_schema(filled, template):
            dspy.Assert(False, "Output JSON missing required template keys")
        return result
