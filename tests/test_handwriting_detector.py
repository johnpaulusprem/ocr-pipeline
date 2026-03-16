"""Tests for handwriting detection using confidence heuristic + layout labels."""
import pytest


def test_no_handwriting_high_confidence():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting"],
    )
    lines = [
        {"confidence": 0.95, "bbox": [0, 0, 200, 30]},
        {"confidence": 0.92, "bbox": [0, 40, 200, 70]},
    ]
    layout_regions = [
        {"label": "Text", "bbox": [0, 0, 200, 70]},
    ]
    result = detector.detect(lines, layout_regions)
    assert result.handwriting_percentage < 0.10
    assert len(result.handwriting_regions) == 0


def test_handwriting_detected_by_low_confidence():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting"],
    )
    lines = [
        {"confidence": 0.95, "bbox": [0, 0, 200, 30]},  # printed
        {"confidence": 0.35, "bbox": [0, 40, 200, 70]},  # low confidence → handwriting
        {"confidence": 0.40, "bbox": [0, 80, 200, 110]},  # low confidence → handwriting
    ]
    layout_regions = []
    result = detector.detect(lines, layout_regions)
    assert result.handwriting_percentage > 0.0
    assert len(result.handwriting_regions) >= 1


def test_handwriting_detected_by_layout_label():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting", "Handwritten"],
    )
    lines = [
        {"confidence": 0.95, "bbox": [0, 0, 200, 30]},
    ]
    layout_regions = [
        {"label": "Text", "bbox": [0, 0, 200, 30]},
        {"label": "Handwriting", "bbox": [0, 40, 200, 100]},
    ]
    result = detector.detect(lines, layout_regions)
    assert result.handwriting_percentage > 0.0
    assert len(result.handwriting_regions) >= 1


def test_combined_signals_take_max():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting"],
    )
    # All lines high confidence but layout says handwriting
    lines = [
        {"confidence": 0.95, "bbox": [0, 0, 200, 30]},
        {"confidence": 0.90, "bbox": [0, 40, 200, 70]},
    ]
    layout_regions = [
        {"label": "Handwriting", "bbox": [0, 40, 300, 200]},
    ]
    result = detector.detect(lines, layout_regions)
    # Layout signal should dominate even though confidence is high
    assert result.handwriting_percentage > 0.0


def test_empty_inputs():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector()
    result = detector.detect([], [])
    assert result.handwriting_percentage == 0.0
    assert result.handwriting_regions == []


def test_region_areas_below_min_skipped():
    from ocr_service.core.engines.handwriting_detector import HandwritingDetector

    detector = HandwritingDetector(
        line_confidence_floor=0.60,
        handwriting_labels=["Handwriting"],
        min_region_area=1000,
    )
    # Tiny handwriting region — should be skipped
    lines = [
        {"confidence": 0.30, "bbox": [0, 0, 10, 10]},  # area=100, below min
    ]
    result = detector.detect(lines, [])
    assert len(result.handwriting_regions) == 0
