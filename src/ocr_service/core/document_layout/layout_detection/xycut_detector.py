"""
XY-Cut Layout Detector

Fast rule-based page segmentation using recursive projection profile analysis.
CPU-only, ~80ms per page.

Algorithm:
1. Compute horizontal and vertical projection profiles
2. Identify "valleys" (gaps) in projections
3. Recursively split at widest valleys
4. Classify regions by position and size

Good for: Structured documents (forms, reports, simple layouts)
Struggles with: Complex overlapping layouts, rotated text
"""

import time
from pathlib import Path
from typing import List, Tuple, Optional
import numpy as np
import cv2

from .base_detector import BaseLayoutDetector
from ..models import LayoutDetectionResult, LayoutRegion, RegionType


class XYCutDetector(BaseLayoutDetector):
    """
    XY-Cut algorithm for fast layout detection.
    Uses projection profiles to recursively split document into regions.
    """

    def __init__(self, min_region_size: int = 100, split_threshold: int = 20):
        """
        Initialize XY-Cut detector

        Args:
            min_region_size: Minimum region size (pixels)
            split_threshold: Minimum gap size for splitting (pixels)
        """
        super().__init__(min_region_size)
        self.split_threshold = split_threshold

    @property
    def method_name(self) -> str:
        return "xycut"

    @property
    def typical_speed_ms(self) -> int:
        return 80  # ~80ms per page on CPU

    def detect_layout(self, image_path: Path, **kwargs) -> LayoutDetectionResult:
        """
        Detect layout using XY-Cut algorithm.

        Args:
            image_path: Path to document image
            **kwargs: Optional parameters:
                - split_threshold: Override default split threshold

        Returns:
            LayoutDetectionResult with detected regions
        """
        start_time = time.time()

        # Load and validate image
        image = self.load_image(image_path)
        self.validate_image(image)

        height, width = image.shape[:2]
        self.logger.info(f"XY-Cut detecting layout: {width}x{height}")

        # Override parameters if provided
        split_threshold = kwargs.get('split_threshold', self.split_threshold)

        # Binarize image for projection analysis
        binary = self._binarize(image)

        # Recursive XY-Cut segmentation
        bboxes = self._recursive_xy_cut(binary, 0, 0, width, height, split_threshold)

        # Filter small regions
        bboxes = [bbox for bbox in bboxes if
                  (bbox[2] * bbox[3]) >= self.min_region_size]

        # Classify regions by position
        regions = self._classify_regions(bboxes, width, height)

        # Assign reading order (top-to-bottom, left-to-right)
        regions = self._assign_reading_order(regions)

        # Create result
        processing_time = time.time() - start_time

        result = LayoutDetectionResult(
            page_number=1,  # Will be updated by caller
            total_regions=len(regions),
            regions=regions,
            detection_method="xycut",
            processing_time=processing_time,
            page_width=width,
            page_height=height,
            confidence=0.85  # XY-Cut has good confidence for structured docs
        )

        self.logger.info(f"✓ XY-Cut detected {len(regions)} regions in {processing_time*1000:.0f}ms")
        return result

    def _binarize(self, image: np.ndarray) -> np.ndarray:
        """
        Binarize image for projection profile analysis.

        Args:
            image: Grayscale image

        Returns:
            Binary image (0=background, 255=foreground)
        """
        # Use Otsu's thresholding for automatic threshold selection
        _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return binary

    def _recursive_xy_cut(self, binary: np.ndarray, x: int, y: int,
                          width: int, height: int, threshold: int) -> List[Tuple[int, int, int, int]]:
        """
        Recursively split region using XY-Cut algorithm.

        Args:
            binary: Binary image
            x, y: Top-left corner of region
            width, height: Region dimensions
            threshold: Minimum gap size for splitting

        Returns:
            List of bounding boxes [x, y, width, height]
        """
        # Extract region
        region = binary[y:y+height, x:x+width]

        # Compute projection profiles
        h_profile = np.sum(region, axis=1)  # Horizontal projection (sum across rows)
        v_profile = np.sum(region, axis=0)  # Vertical projection (sum across columns)

        # Find split points
        h_split = self._find_best_split(h_profile, threshold)
        v_split = self._find_best_split(v_profile, threshold)

        # Decide split direction (prefer horizontal splits for readability)
        if h_split is None and v_split is None:
            # Leaf node - no more splits
            return [(x, y, width, height)]

        elif h_split is not None and (v_split is None or height > width):
            # Horizontal split (split into top and bottom)
            split_pos = h_split
            top_boxes = self._recursive_xy_cut(binary, x, y, width, split_pos, threshold)
            bottom_boxes = self._recursive_xy_cut(binary, x, y + split_pos, width,
                                                   height - split_pos, threshold)
            return top_boxes + bottom_boxes

        else:
            # Vertical split (split into left and right)
            split_pos = v_split
            left_boxes = self._recursive_xy_cut(binary, x, y, split_pos, height, threshold)
            right_boxes = self._recursive_xy_cut(binary, x + split_pos, y,
                                                  width - split_pos, height, threshold)
            return left_boxes + right_boxes

    def _find_best_split(self, profile: np.ndarray, threshold: int) -> Optional[int]:
        """
        Find best split position in projection profile.

        Looks for the widest "valley" (gap) that exceeds threshold.

        Args:
            profile: Projection profile (1D array)
            threshold: Minimum gap size

        Returns:
            Split position (index), or None if no suitable split found
        """
        # Find valleys (runs of zeros or near-zeros)
        valleys = []
        in_valley = False
        valley_start = 0

        # Consider values below 10% of max as valleys
        max_val = np.max(profile)
        valley_threshold = max_val * 0.1 if max_val > 0 else 0

        for i, val in enumerate(profile):
            if val <= valley_threshold:
                if not in_valley:
                    valley_start = i
                    in_valley = True
            else:
                if in_valley:
                    valley_width = i - valley_start
                    if valley_width >= threshold:
                        valley_mid = valley_start + valley_width // 2
                        valleys.append((valley_width, valley_mid))
                    in_valley = False

        # Handle valley at end
        if in_valley:
            valley_width = len(profile) - valley_start
            if valley_width >= threshold:
                valley_mid = valley_start + valley_width // 2
                valleys.append((valley_width, valley_mid))

        # Return midpoint of widest valley
        if valleys:
            valleys.sort(reverse=True)  # Sort by width (descending)
            return valleys[0][1]  # Return position of widest valley

        return None

    def _classify_regions(self, bboxes: List[Tuple[int, int, int, int]],
                          page_width: int, page_height: int) -> List[LayoutRegion]:
        """
        Classify regions by position and size.

        Simple heuristic classification:
        - Top 10% of page → HEADER
        - Bottom 10% of page → FOOTER
        - Everything else → BODY or TEXT_BLOCK

        Args:
            bboxes: List of bounding boxes
            page_width: Page width
            page_height: Page height

        Returns:
            List of LayoutRegion objects with classifications
        """
        regions = []
        header_threshold = page_height * 0.10
        footer_threshold = page_height * 0.90

        for idx, bbox in enumerate(bboxes):
            x, y, width, height = bbox

            # Classify by vertical position
            center_y = y + height / 2

            if center_y < header_threshold:
                region_type = RegionType.HEADER
                confidence = 0.8
            elif center_y > footer_threshold:
                region_type = RegionType.FOOTER
                confidence = 0.8
            elif width > page_width * 0.7:  # Wide regions are likely text blocks
                region_type = RegionType.TEXT_BLOCK
                confidence = 0.85
            else:
                region_type = RegionType.BODY
                confidence = 0.75

            regions.append(LayoutRegion(
                region_id=idx + 1,
                region_type=region_type,
                bbox=(x, y, width, height),
                reading_order=0,  # Will be assigned later
                confidence=confidence,
                image=None,
                metadata={}
            ))

        return regions

    def _assign_reading_order(self, regions: List[LayoutRegion]) -> List[LayoutRegion]:
        """
        Assign reading order to regions (top-to-bottom, left-to-right).

        Args:
            regions: List of regions

        Returns:
            Regions with reading_order assigned
        """
        # Sort by Y position (top to bottom), then X position (left to right)
        sorted_regions = sorted(regions, key=lambda r: (r.y, r.x))

        for order, region in enumerate(sorted_regions, start=1):
            region.reading_order = order

        return sorted_regions
