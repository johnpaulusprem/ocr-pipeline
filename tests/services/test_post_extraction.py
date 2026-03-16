import pytest


class TestNormalizer:
    def test_plain_text_passthrough(self):
        from ocr_pipeline.post_extraction.normalizer import normalize_region
        assert normalize_region("Hello world", "plain") == "Hello world"

    def test_html_table_extraction(self):
        from ocr_pipeline.post_extraction.normalizer import normalize_region
        html = "<table><tr><td>Med</td><td>500mg</td></tr></table>"
        result = normalize_region(html, "html")
        assert "Med" in result
        assert "500mg" in result

    def test_html_strips_tags(self):
        from ocr_pipeline.post_extraction.normalizer import normalize_region
        html = "<p><b>Bold</b> normal</p>"
        result = normalize_region(html, "html")
        assert "Bold" in result
        assert "<b>" not in result

    def test_unknown_format_passthrough(self):
        from ocr_pipeline.post_extraction.normalizer import normalize_region
        assert normalize_region("text", "unknown") == "text"


class TestExtractorInterface:
    def test_interface_exists(self):
        from ocr_pipeline.post_extraction.base_extractor import BaseExtractor
        assert hasattr(BaseExtractor, "extract")

    def test_cannot_instantiate(self):
        from ocr_pipeline.post_extraction.base_extractor import BaseExtractor
        with pytest.raises(TypeError):
            BaseExtractor()


class TestMedicalExtractor:
    def test_extract_patient_name(self):
        from ocr_pipeline.post_extraction.medical_extractor import MedicalExtractor
        ext = MedicalExtractor()
        result = ext.extract("Patient Name: John Doe\nAge: 45\nDiagnosis: Hypertension", "prescription")
        assert result["patient"]["name"] == "John Doe"
        assert result["patient"]["age"] == 45
        assert result["diagnosis"] == "Hypertension"

    def test_extract_minimal(self):
        from ocr_pipeline.post_extraction.medical_extractor import MedicalExtractor
        ext = MedicalExtractor()
        result = ext.extract("some random text", "unknown")
        assert result["raw_text"] == "some random text"
        assert result["doc_type"] == "unknown"

    def test_always_has_raw_text(self):
        from ocr_pipeline.post_extraction.medical_extractor import MedicalExtractor
        ext = MedicalExtractor()
        result = ext.extract("anything", "lab_report")
        assert "raw_text" in result
