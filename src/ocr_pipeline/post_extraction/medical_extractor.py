"""Medical field extraction from OCR text."""
import re

from ocr_pipeline.post_extraction.base_extractor import BaseExtractor


class MedicalExtractor(BaseExtractor):
    def extract(self, text: str, doc_type: str) -> dict:
        result = {"raw_text": text, "doc_type": doc_type}
        m = re.search(r'(?:Patient\s*(?:Name)?)\s*[:\-]?\s*([A-Za-z][A-Za-z\'-]+(?:[ \t]+[A-Za-z][A-Za-z\'-]+)*)', text)
        if m:
            result["patient"] = {"name": m.group(1)}
        m = re.search(r'(?:Age)\s*[:\-]?\s*(\d+)', text)
        if m:
            result.setdefault("patient", {})["age"] = int(m.group(1))
        m = re.search(r'(?:Diagnosis|Dx)\s*[:\-]?\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
        if m:
            result["diagnosis"] = m.group(1).strip()
        return result
