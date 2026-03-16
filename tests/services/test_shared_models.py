"""Tests for shared Pydantic models used in inter-service communication."""

import pytest
from ocr_pipeline.shared.models import (
    JobMessage,
    JobStatus,
    LayoutRegion,
    LayoutResult,
    MergedDocument,
    OCRRegionRequest,
    OCRRegionResult,
    PostExtractionResult,
    PrepResult,
    ValidationResult,
)


class TestJobMessage:
    """Tests for JobMessage model."""

    def test_create_with_callback(self):
        msg = JobMessage(
            job_id="job-001",
            s3_key="uploads/doc.pdf",
            file_type="pdf",
            callback_url="https://api.example.com/callback",
        )
        assert msg.job_id == "job-001"
        assert msg.s3_key == "uploads/doc.pdf"
        assert msg.file_type == "pdf"
        assert msg.callback_url == "https://api.example.com/callback"

    def test_create_without_callback(self):
        msg = JobMessage(
            job_id="job-002",
            s3_key="uploads/scan.png",
            file_type="image",
        )
        assert msg.job_id == "job-002"
        assert msg.s3_key == "uploads/scan.png"
        assert msg.file_type == "image"
        assert msg.callback_url is None


class TestPrepResult:
    """Tests for PrepResult model."""

    def test_scanned_pdf(self):
        result = PrepResult(
            job_id="job-010",
            page_s3_keys=["pages/job-010/page_0.png", "pages/job-010/page_1.png"],
            page_count=2,
            dpi_used=300,
        )
        assert result.job_id == "job-010"
        assert len(result.page_s3_keys) == 2
        assert result.digital_text_pages == {}
        assert result.page_count == 2
        assert result.dpi_used == 300

    def test_hybrid_pdf_with_digital_text(self):
        result = PrepResult(
            job_id="job-011",
            page_s3_keys=[
                "pages/job-011/page_0.png",
                "pages/job-011/page_1.png",
                "pages/job-011/page_2.png",
            ],
            digital_text_pages={
                0: "This is digitally embedded text on page 0.",
                2: "Digital text on page 2.",
            },
            page_count=3,
            dpi_used=200,
        )
        assert result.job_id == "job-011"
        assert len(result.page_s3_keys) == 3
        assert result.page_count == 3
        assert result.dpi_used == 200
        assert 0 in result.digital_text_pages
        assert 2 in result.digital_text_pages
        assert 1 not in result.digital_text_pages
        assert result.digital_text_pages[0] == "This is digitally embedded text on page 0."


class TestLayoutRegion:
    """Tests for LayoutRegion model."""

    def test_text_region(self):
        region = LayoutRegion(
            label="text",
            bbox=[100, 200, 500, 400],
            position=0,
        )
        assert region.label == "text"
        assert region.bbox == [100, 200, 500, 400]
        assert region.position == 0

    def test_handwriting_region(self):
        region = LayoutRegion(
            label="handwriting",
            bbox=[50, 600, 450, 750],
            position=3,
        )
        assert region.label == "handwriting"
        assert region.bbox == [50, 600, 450, 750]
        assert region.position == 3


class TestOCRRegionResult:
    """Tests for OCRRegionResult model."""

    def test_surya_result_plain(self):
        result = OCRRegionResult(
            job_id="job-020",
            region_id="page0_region0",
            text="Patient Name: John Doe",
            confidence=0.95,
            format="plain",
            source="surya",
        )
        assert result.job_id == "job-020"
        assert result.region_id == "page0_region0"
        assert result.text == "Patient Name: John Doe"
        assert result.confidence == 0.95
        assert result.format == "plain"
        assert result.source == "surya"

    def test_lightonocr_result_html(self):
        result = OCRRegionResult(
            job_id="job-021",
            region_id="page1_region2",
            text="<table><tr><td>Lab</td><td>Value</td></tr></table>",
            confidence=0.88,
            format="html",
            source="lightonocr",
        )
        assert result.job_id == "job-021"
        assert result.region_id == "page1_region2"
        assert "<table>" in result.text
        assert result.confidence == 0.88
        assert result.format == "html"
        assert result.source == "lightonocr"


class TestJobStatus:
    """Tests for JobStatus enum."""

    def test_all_status_values(self):
        assert JobStatus.PENDING == "pending"
        assert JobStatus.PROCESSING == "processing"
        assert JobStatus.COMPLETED == "completed"
        assert JobStatus.FAILED == "failed"
        assert JobStatus.REJECTED == "rejected"

    def test_status_count(self):
        assert len(JobStatus) == 5

    def test_status_is_string(self):
        for status in JobStatus:
            assert isinstance(status, str)
            assert isinstance(status.value, str)


class TestValidationResult:
    """Tests for ValidationResult model."""

    def test_valid_target_document(self):
        result = ValidationResult(
            job_id="job-030",
            doc_type="prescription",
            is_target=True,
            confidence=0.92,
        )
        assert result.job_id == "job-030"
        assert result.doc_type == "prescription"
        assert result.is_target is True
        assert result.confidence == 0.92
        assert result.rejection_reason is None

    def test_rejected_document(self):
        result = ValidationResult(
            job_id="job-031",
            doc_type="unknown",
            is_target=False,
            confidence=0.3,
            rejection_reason="Document does not match any supported type",
        )
        assert result.is_target is False
        assert result.rejection_reason == "Document does not match any supported type"


class TestLayoutResult:
    """Tests for LayoutResult model."""

    def test_layout_result(self):
        result = LayoutResult(
            job_id="job-040",
            pages=[
                {
                    "page_index": 0,
                    "regions": [
                        {"label": "text", "bbox": [0, 0, 100, 50], "position": 0}
                    ],
                }
            ],
        )
        assert result.job_id == "job-040"
        assert len(result.pages) == 1
        assert result.pages[0]["page_index"] == 0


class TestOCRRegionRequest:
    """Tests for OCRRegionRequest model."""

    def test_request_with_defaults(self):
        req = OCRRegionRequest(job_id="job-050")
        assert req.job_id == "job-050"
        assert req.page_s3_keys == []
        assert req.regions == []
        assert req.region_crops_s3_keys == []
        assert req.region_ids == []

    def test_request_with_all_fields(self):
        req = OCRRegionRequest(
            job_id="job-051",
            page_s3_keys=["pages/job-051/page_0.png"],
            regions=[{"label": "text", "bbox": [0, 0, 100, 50]}],
            region_crops_s3_keys=["crops/job-051/region_0.png"],
            region_ids=["page0_region0"],
        )
        assert len(req.page_s3_keys) == 1
        assert len(req.regions) == 1
        assert len(req.region_crops_s3_keys) == 1
        assert len(req.region_ids) == 1


class TestMergedDocument:
    """Tests for MergedDocument model."""

    def test_merged_document(self):
        doc = MergedDocument(
            job_id="job-060",
            doc_type="lab_report",
            pages=[
                {"page_index": 0, "text": "CBC Report"},
                {"page_index": 1, "text": "Results continued"},
            ],
        )
        assert doc.job_id == "job-060"
        assert doc.doc_type == "lab_report"
        assert len(doc.pages) == 2


class TestPostExtractionResult:
    """Tests for PostExtractionResult model."""

    def test_post_extraction_result(self):
        result = PostExtractionResult(
            job_id="job-070",
            structured_json_s3_key="results/job-070/structured.json",
            status="completed",
        )
        assert result.job_id == "job-070"
        assert result.structured_json_s3_key == "results/job-070/structured.json"
        assert result.status == "completed"
