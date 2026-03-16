"""Tests for OCREngineType enum."""


def test_engine_type_has_pymupdf():
    from ocr_service.core.engines import OCREngineType
    assert OCREngineType.PYMUPDF.value == "pymupdf"


def test_engine_type_has_vlm():
    from ocr_service.core.engines import OCREngineType
    assert OCREngineType.VLM.value == "vlm"


def test_engine_type_has_paddle():
    from ocr_service.core.engines import OCREngineType
    assert OCREngineType.PADDLE.value == "paddle"


def test_all_engine_types_present():
    from ocr_service.core.engines import OCREngineType
    expected = {"surya", "tesseract", "easyocr", "pymupdf", "vlm", "paddle", "local_vlm"}
    actual = {e.value for e in OCREngineType}
    assert expected == actual
