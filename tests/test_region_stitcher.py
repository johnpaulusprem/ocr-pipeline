"""Tests for region stitcher — merge multi-source results in reading order."""
import pytest
from ocr_service.core.orchestrator.data_types import RegionResult


def _region(bbox, text, source="surya", confidence=0.9):
    return RegionResult(bbox=bbox, text=text, source=source, confidence=confidence,
                        region_type="printed", low_confidence_warning=False)


def test_single_column_reading_order():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    regions = [
        _region((10, 50, 200, 70), "Second line"),
        _region((10, 10, 200, 30), "First line"),
        _region((10, 90, 200, 110), "Third line"),
    ]
    result = stitcher.stitch(regions)
    assert result == "First line\nSecond line\nThird line"


def test_two_column_layout():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    regions = [
        _region((10, 10, 200, 30), "Col1 Row1"),
        _region((300, 10, 500, 30), "Col2 Row1"),
        _region((10, 50, 200, 70), "Col1 Row2"),
        _region((300, 50, 500, 70), "Col2 Row2"),
    ]
    result = stitcher.stitch(regions)
    lines = result.split("\n")
    # Same row: left before right
    assert lines[0] == "Col1 Row1"
    assert lines[1] == "Col2 Row1"
    assert lines[2] == "Col1 Row2"
    assert lines[3] == "Col2 Row2"


def test_overlapping_regions_higher_confidence_wins():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    regions = [
        _region((10, 10, 200, 30), "Surya text", source="surya", confidence=0.70),
        _region((10, 10, 200, 30), "VLM text", source="vlm", confidence=0.90),
    ]
    result = stitcher.stitch(regions)
    assert "VLM text" in result
    assert "Surya text" not in result


def test_empty_regions():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    result = stitcher.stitch([])
    assert result == ""


def test_mixed_sources():
    from ocr_service.core.orchestrator.region_stitcher import RegionStitcher

    stitcher = RegionStitcher()
    regions = [
        _region((10, 10, 200, 30), "Printed text", source="surya"),
        _region((10, 50, 200, 70), "Handwritten", source="vlm"),
    ]
    result = stitcher.stitch(regions)
    assert "Printed text" in result
    assert "Handwritten" in result
