"""Tests for workflow direct-call entry point."""
from unittest.mock import patch, MagicMock
from pathlib import Path


def test_workflow_module_exists():
    """workflow.py must exist."""
    path = Path(__file__).parent.parent / "src" / "ocr_service" / "workflow.py"
    assert path.exists()


def test_process_document_importable():
    """process_document must be importable."""
    from ocr_service.workflow import process_document
    assert callable(process_document)


@patch("ocr_service.workflow.DocumentRouter")
@patch("ocr_service.workflow.PipelineConfig")
def test_process_document_initializes_and_cleans_up(mock_config_cls, mock_router_cls):
    """process_document must initialize router and cleanup after."""
    from ocr_service.workflow import process_document

    mock_config = MagicMock()
    mock_config_cls.from_env.return_value = mock_config

    mock_router = MagicMock()
    mock_router_cls.return_value = mock_router
    mock_router.process_document.return_value = MagicMock()

    result = process_document("/fake/path.pdf")

    mock_router_cls.assert_called_once_with(mock_config)
    mock_router.initialize.assert_called_once()
    mock_router.process_document.assert_called_once_with("/fake/path.pdf")
    mock_router.cleanup.assert_called_once()


@patch("ocr_service.workflow.DocumentRouter")
@patch("ocr_service.workflow.PipelineConfig")
def test_process_document_cleans_up_on_error(mock_config_cls, mock_router_cls):
    """cleanup must run even if processing raises."""
    from ocr_service.workflow import process_document

    mock_config = MagicMock()
    mock_config_cls.from_env.return_value = mock_config

    mock_router = MagicMock()
    mock_router_cls.return_value = mock_router
    mock_router.process_document.side_effect = RuntimeError("OCR failed")

    try:
        process_document("/fake/path.pdf")
    except RuntimeError:
        pass

    mock_router.cleanup.assert_called_once()


@patch("ocr_service.workflow.DocumentRouter")
def test_process_document_accepts_custom_config(mock_router_cls):
    """process_document must accept a custom PipelineConfig."""
    from ocr_service.workflow import process_document
    from ocr_service.core.config.pipeline_config import PipelineConfig

    custom_config = MagicMock(spec=PipelineConfig)
    mock_router = MagicMock()
    mock_router_cls.return_value = mock_router
    mock_router.process_document.return_value = MagicMock()

    process_document("/fake/path.pdf", config=custom_config)

    mock_router_cls.assert_called_once_with(custom_config)
