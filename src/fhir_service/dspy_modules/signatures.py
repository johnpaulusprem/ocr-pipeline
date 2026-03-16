"""DSPy signatures for HI Type classification and template extraction."""
import dspy


class ClassifyHIType(dspy.Signature):
    """Classify a medical document's OCR text into one of the ABDM Health Information Types:
    Prescription, Diagnostic Report, Discharge Summary, OP Consultation,
    Immunization Record, Wellness Record, Health Document Record."""

    ocr_text: str = dspy.InputField(desc="Raw OCR text from a medical document")
    hi_type: str = dspy.OutputField(desc="One of: Prescription, Diagnostic Report, Discharge Summary, OP Consultation, Immunization Record, Wellness Record, Health Document Record")
    confidence: float = dspy.OutputField(desc="Confidence score between 0.0 and 1.0")


class ExtractToTemplate(dspy.Signature):
    """Extract structured medical data from OCR text into an ABDM HI Type JSON template.
    Fill all applicable fields. Return valid JSON matching the template schema exactly."""

    ocr_text: str = dspy.InputField(desc="Raw OCR text from a medical document, may span multiple pages marked with [PAGE N]")
    hi_type: str = dspy.InputField(desc="The classified document type")
    template_schema: str = dspy.InputField(desc="JSON template schema to fill with extracted data")
    filled_json: str = dspy.OutputField(desc="Completed JSON matching the template schema with extracted data")
