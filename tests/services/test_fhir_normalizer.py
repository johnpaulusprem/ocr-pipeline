import pytest


class TestNormalize:
    def test_plain_text_passthrough(self):
        from fhir_service.normalizer import normalize_text
        regions = [{"text": "Patient: John", "format": "plain", "source": "surya"}]
        result = normalize_text(regions)
        assert "Patient: John" in result

    def test_html_strips_tags_preserves_newlines(self):
        from fhir_service.normalizer import normalize_text
        regions = [{"text": "<table><tr><td>Med</td><td>500mg</td></tr></table>", "format": "html", "source": "lightonocr"}]
        result = normalize_text(regions)
        assert "Med" in result
        assert "500mg" in result
        assert "<table>" not in result

    def test_pymupdf_digital_text(self):
        from fhir_service.normalizer import normalize_text
        regions = [{"text": "Digital text from PyMuPDF", "format": "plain", "source": "pymupdf"}]
        result = normalize_text(regions)
        assert "Digital text from PyMuPDF" in result

    def test_mixed_formats(self):
        from fhir_service.normalizer import normalize_text
        regions = [
            {"text": "Header from Surya", "format": "plain", "source": "surya"},
            {"text": "<b>Handwritten note</b>", "format": "html", "source": "lightonocr"},
        ]
        result = normalize_text(regions)
        assert "Header from Surya" in result
        assert "Handwritten note" in result

    def test_multi_page_markers(self):
        from fhir_service.normalizer import normalize_pages
        pages = [
            {"page_num": 0, "regions": [{"text": "Page 1 content", "format": "plain"}]},
            {"page_num": 1, "regions": [{"text": "Page 2 content", "format": "plain"}]},
        ]
        result = normalize_pages(pages)
        assert "[PAGE 1]" in result
        assert "[PAGE 2]" in result
        assert "Page 1 content" in result
        assert "Page 2 content" in result

    def test_empty_regions(self):
        from fhir_service.normalizer import normalize_text
        result = normalize_text([])
        assert result == ""
