"""Dual-signal handwriting detection: confidence heuristic + layout label matching."""
import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class HandwritingRegion:
    """A detected handwriting region."""
    bbox: tuple[int, int, int, int]
    signal: str  # "confidence" or "layout"
    area: float


@dataclass
class HandwritingResult:
    """Result of handwriting detection for a page."""
    handwriting_percentage: float
    handwriting_regions: list[HandwritingRegion]
    confidence_signal: float  # percentage from confidence heuristic
    layout_signal: float  # percentage from layout labels


class HandwritingDetector:
    """Detect handwriting regions using dual signals."""

    def __init__(
        self,
        line_confidence_floor: float = 0.60,
        handwriting_labels: list[str] = None,
        min_region_area: int = 500,
    ):
        self._confidence_floor = line_confidence_floor
        self._handwriting_labels = set(handwriting_labels or ["Handwriting", "Handwritten"])
        self._min_area = min_region_area

    def detect(
        self,
        lines: list[dict[str, Any]],
        layout_regions: list[dict[str, Any]],
    ) -> HandwritingResult:
        """Detect handwriting from OCR lines and layout regions.

        Args:
            lines: List of dicts with 'confidence' and 'bbox' [x1, y1, x2, y2] keys.
            layout_regions: List of dicts with 'label' and 'bbox' keys from layout detection.

        Returns:
            HandwritingResult with percentage and flagged regions.
        """
        if not lines and not layout_regions:
            return HandwritingResult(
                handwriting_percentage=0.0,
                handwriting_regions=[],
                confidence_signal=0.0,
                layout_signal=0.0,
            )

        # Signal 1: Confidence heuristic
        confidence_regions, confidence_signal, total_line_area = self._confidence_signal(lines)

        # Signal 2: Layout label matching
        layout_regions_found, layout_signal = self._layout_signal(layout_regions, total_line_area)

        # Combine: take max of both signals
        handwriting_pct = max(confidence_signal, layout_signal)

        # Merge all detected regions, filter by min area
        all_regions = []
        seen_bboxes = set()
        for r in confidence_regions + layout_regions_found:
            bbox_key = r.bbox
            if bbox_key not in seen_bboxes and r.area >= self._min_area:
                all_regions.append(r)
                seen_bboxes.add(bbox_key)

        return HandwritingResult(
            handwriting_percentage=handwriting_pct,
            handwriting_regions=all_regions,
            confidence_signal=confidence_signal,
            layout_signal=layout_signal,
        )

    def _confidence_signal(
        self, lines: list[dict[str, Any]]
    ) -> tuple[list[HandwritingRegion], float, float]:
        """Signal 1: Flag lines with confidence below floor."""
        if not lines:
            return [], 0.0, 0.0

        total_area = 0.0
        low_conf_area = 0.0
        regions = []

        for line in lines:
            bbox = line.get("bbox", [0, 0, 0, 0])
            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
            area = abs((x2 - x1) * (y2 - y1))
            total_area += area

            if line.get("confidence", 1.0) < self._confidence_floor:
                low_conf_area += area
                regions.append(HandwritingRegion(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    signal="confidence",
                    area=area,
                ))

        signal = low_conf_area / total_area if total_area > 0 else 0.0
        return regions, signal, total_area

    def _layout_signal(
        self, layout_regions: list[dict[str, Any]], total_line_area: float
    ) -> tuple[list[HandwritingRegion], float]:
        """Signal 2: Match layout labels against handwriting label set."""
        if not layout_regions:
            return [], 0.0

        hw_area = 0.0
        regions = []

        # Calculate total layout area for normalization if no line area available
        total_layout_area = 0.0
        for region in layout_regions:
            bbox = region.get("bbox", [0, 0, 0, 0])
            x1, y1, x2, y2 = bbox[0], bbox[1], bbox[2], bbox[3]
            area = abs((x2 - x1) * (y2 - y1))
            total_layout_area += area

            if region.get("label", "") in self._handwriting_labels:
                hw_area += area
                regions.append(HandwritingRegion(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    signal="layout",
                    area=area,
                ))

        # Normalize against line area (preferred) or layout area
        ref_area = total_line_area if total_line_area > 0 else total_layout_area
        signal = hw_area / ref_area if ref_area > 0 else 0.0
        return regions, signal
