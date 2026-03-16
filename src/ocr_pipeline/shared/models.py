"""Shared Pydantic models for inter-service communication in the OCR pipeline."""

from enum import Enum
from typing import Optional

from pydantic import BaseModel


class JobStatus(str, Enum):
    """Status of a processing job throughout the pipeline."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    REJECTED = "rejected"


class JobMessage(BaseModel):
    """Message published to initiate a new job in the pipeline."""

    job_id: str
    s3_key: str
    file_type: str
    callback_url: Optional[str] = None


class PrepResult(BaseModel):
    """Result from the Prep Service after PDF/image preprocessing."""

    job_id: str
    page_s3_keys: list[str]
    digital_text_pages: dict[int, str] = {}
    page_count: int
    dpi_used: int


class ValidationResult(BaseModel):
    """Result from the Document Validator service."""

    job_id: str
    doc_type: str
    is_target: bool
    confidence: float
    rejection_reason: Optional[str] = None


class LayoutRegion(BaseModel):
    """A single detected region within a page layout."""

    label: str
    bbox: list[int]
    position: int


class LayoutResult(BaseModel):
    """Result from the Layout Analysis service for all pages."""

    job_id: str
    pages: list[dict]


class OCRRegionRequest(BaseModel):
    """Request to perform OCR on specific regions of page images."""

    job_id: str
    page_s3_keys: list[str] = []
    regions: list[dict] = []
    region_crops_s3_keys: list[str] = []
    region_ids: list[str] = []


class OCRRegionResult(BaseModel):
    """OCR result for a single region, from any OCR engine."""

    job_id: str
    region_id: str
    text: str
    confidence: float
    format: str
    source: str


class MergedDocument(BaseModel):
    """Merged document combining OCR results across all pages."""

    job_id: str
    doc_type: str
    pages: list[dict]


class PostExtractionResult(BaseModel):
    """Result from the Post-Extraction service with structured output."""

    job_id: str
    structured_json_s3_key: str
    status: str
