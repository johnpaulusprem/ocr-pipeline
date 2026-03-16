"""Region stitcher — merge multi-source OCR results in reading order."""
import logging
from typing import Optional

from .data_types import RegionResult

logger = logging.getLogger(__name__)


class RegionStitcher:
    """Merge region results from multiple engines into reading-order text.

    Reading order: group regions into rows by y-coordinate clustering,
    then sort left-to-right within each row.
    """

    def stitch(self, regions: list[RegionResult]) -> str:
        """Stitch regions into reading-order text.

        Args:
            regions: List of RegionResult from various engines.

        Returns:
            Full text in reading order, newline-separated.
        """
        if not regions:
            return ""

        # Deduplicate overlapping regions — higher confidence wins
        deduped = self._deduplicate(regions)

        # Sort into reading order
        sorted_regions = self._sort_reading_order(deduped)

        return "\n".join(r.text for r in sorted_regions if r.text.strip())

    def _deduplicate(self, regions: list[RegionResult]) -> list[RegionResult]:
        """Remove overlapping regions, keeping the higher-confidence one."""
        if len(regions) <= 1:
            return list(regions)

        # Sort by confidence descending so higher confidence is kept
        sorted_by_conf = sorted(regions, key=lambda r: r.confidence, reverse=True)
        kept: list[RegionResult] = []

        for region in sorted_by_conf:
            if not any(self._overlaps(region.bbox, k.bbox) for k in kept):
                kept.append(region)

        return kept

    def _overlaps(self, bbox1: tuple, bbox2: tuple, threshold: float = 0.7) -> bool:
        """Check if two bboxes overlap significantly (IoU-like)."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])

        if x2 <= x1 or y2 <= y1:
            return False

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        smaller_area = min(area1, area2)

        if smaller_area <= 0:
            return False

        return (intersection / smaller_area) >= threshold

    def _sort_reading_order(self, regions: list[RegionResult]) -> list[RegionResult]:
        """Sort regions top-to-bottom, left-to-right with row clustering."""
        if not regions:
            return []

        # Compute median line height for row clustering tolerance
        heights = [(r.bbox[3] - r.bbox[1]) for r in regions]
        median_height = sorted(heights)[len(heights) // 2] if heights else 20

        # Group into rows: regions with similar y-center (within median_height/2)
        rows: list[list[RegionResult]] = []
        sorted_by_y = sorted(regions, key=lambda r: (r.bbox[1] + r.bbox[3]) / 2)

        for region in sorted_by_y:
            y_center = (region.bbox[1] + region.bbox[3]) / 2
            placed = False
            for row in rows:
                row_y_center = sum((r.bbox[1] + r.bbox[3]) / 2 for r in row) / len(row)
                if abs(y_center - row_y_center) <= median_height / 2:
                    row.append(region)
                    placed = True
                    break
            if not placed:
                rows.append([region])

        # Sort rows by average y, then sort within each row by x
        rows.sort(key=lambda row: sum((r.bbox[1] + r.bbox[3]) / 2 for r in row) / len(row))
        result = []
        for row in rows:
            row.sort(key=lambda r: r.bbox[0])
            result.extend(row)

        return result
