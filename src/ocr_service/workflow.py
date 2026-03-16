"""Direct document processing without API server.

Usage from Claude Code or any script:
    from ocr_service.workflow import process_document
    result = process_document("/path/to/file.pdf")
"""
from __future__ import annotations

from ocr_service.core.orchestrator.document_router import DocumentRouter
from ocr_service.core.orchestrator.data_types import DocumentResult
from ocr_service.core.config.pipeline_config import PipelineConfig


def process_document(file_path: str, config: PipelineConfig | None = None) -> DocumentResult:
    """Process a document file directly.

    Args:
        file_path: Path to PDF or image file.
        config: Optional pipeline config. Uses default if not provided.

    Returns:
        DocumentResult with extracted text and metadata.
    """
    config = config or PipelineConfig.from_env()
    router = DocumentRouter(config)
    router.initialize()
    try:
        return router.process_document(file_path)
    finally:
        router.cleanup()
