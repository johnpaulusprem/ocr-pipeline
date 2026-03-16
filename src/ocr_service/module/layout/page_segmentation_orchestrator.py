"""
Page Segmentation and Layout Analysis Orchestrator
Coordinates all layout analysis components to provide comprehensive document structure understanding
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
import asyncio
import time

from .region_detector import RegionDetector, RegionType, LayoutPattern, DetectedRegion
from ..detectors.table_detector import TableDetector, TableType, TableCell
from ..detectors.form_detector import FormDetector
from ..detectors.handwriting_detector import HandwritingDetector
from ..detectors.checkbox_detector import CheckboxDetector
from ...core.optimized_base import MemoryOptimizedImageManager

logger = logging.getLogger(__name__)


class DocumentType(Enum):
    """High-level document type classification"""
    PRESCRIPTION = "prescription"
    LAB_REPORT = "lab_report"
    MEDICAL_FORM = "medical_form"
    DISCHARGE_SUMMARY = "discharge_summary"
    MEDICAL_RECORD = "medical_record"
    INSURANCE_FORM = "insurance_form"
    REFERRAL_LETTER = "referral_letter"
    MIXED_MEDICAL = "mixed_medical"
    UNKNOWN = "unknown"


class SegmentationQuality(Enum):
    """Quality assessment for segmentation results"""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"


@dataclass
class PageSegment:
    """Represents a segmented region of the page"""
    segment_id: str
    region_type: RegionType
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float
    content_preview: str = ""
    sub_segments: List['PageSegment'] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LayoutStructure:
    """Complete layout structure of a document page"""
    page_dimensions: Tuple[int, int]  # width, height
    document_type: DocumentType
    layout_pattern: LayoutPattern
    segments: List[PageSegment]
    reading_order: List[str]  # List of segment_ids in reading order
    quality_score: float
    processing_time: float
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SegmentationResult:
    """Result of page segmentation analysis"""
    success: bool
    layout_structure: Optional[LayoutStructure]
    error_message: Optional[str] = None
    confidence_score: float = 0.0
    processing_metadata: Dict[str, Any] = field(default_factory=dict)


class PageSegmentationOrchestrator:
    """
    Orchestrates page segmentation and layout analysis for medical documents
    """

    def __init__(self,
                 enable_table_detection: bool = True,
                 enable_form_detection: bool = True,
                 enable_handwriting_detection: bool = True,
                 enable_checkbox_detection: bool = True,
                 quality_threshold: float = 0.6,
                 debug_mode: bool = False):
        """
        Initialize the page segmentation orchestrator

        Args:
            enable_table_detection: Enable table detection
            enable_form_detection: Enable form field detection
            enable_handwriting_detection: Enable handwriting detection
            enable_checkbox_detection: Enable checkbox detection
            quality_threshold: Minimum quality threshold for results
            debug_mode: Enable debug logging and intermediate outputs
        """
        self.enable_table_detection = enable_table_detection
        self.enable_form_detection = enable_form_detection
        self.enable_handwriting_detection = enable_handwriting_detection
        self.enable_checkbox_detection = enable_checkbox_detection
        self.quality_threshold = quality_threshold
        self.debug_mode = debug_mode

        # Initialize component detectors
        self.region_detector = RegionDetector()

        if self.enable_table_detection:
            self.table_detector = TableDetector()

        if self.enable_form_detection:
            self.form_detector = FormDetector()

        if self.enable_handwriting_detection:
            self.handwriting_detector = HandwritingDetector()

        if self.enable_checkbox_detection:
            self.checkbox_detector = CheckboxDetector()

        logger.info(f"PageSegmentationOrchestrator initialized with components: "
                   f"table={enable_table_detection}, form={enable_form_detection}, "
                   f"handwriting={enable_handwriting_detection}, checkbox={enable_checkbox_detection}")

    async def analyze_page_layout(self, image_input: Union[Path, np.ndarray]) -> SegmentationResult:
        """
        Comprehensive page layout analysis

        Args:
            image_input: Input image as file path or numpy array

        Returns:
            SegmentationResult with complete layout structure
        """
        start_time = time.time()

        try:
            # Load and prepare image
            if isinstance(image_input, Path):
                with MemoryOptimizedImageManager.load_image(str(image_input)) as image:
                    return await self._process_image(image, start_time)
            else:
                return await self._process_image(image_input, start_time)

        except Exception as e:
            error_msg = f"Page segmentation failed: {str(e)}"
            logger.error(error_msg)
            return SegmentationResult(
                success=False,
                layout_structure=None,
                error_message=error_msg,
                processing_metadata={'processing_time': time.time() - start_time}
            )

    async def _process_image(self, image: np.ndarray, start_time: float) -> SegmentationResult:
        """Process image for layout analysis"""

        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray_image = image.copy()

        logger.info(f"Starting page segmentation for image {image.shape}")

        # Stage 1: Basic region detection
        regions_result = await self._detect_basic_regions(gray_image)
        if not regions_result['success']:
            return SegmentationResult(
                success=False,
                layout_structure=None,
                error_message="Basic region detection failed"
            )

        detected_regions = regions_result['regions']
        layout_pattern = regions_result['layout_pattern']

        # Stage 2: Specialized component detection
        specialized_results = await self._detect_specialized_components(gray_image, detected_regions)

        # Stage 3: Document type classification
        document_type = self._classify_document_type(detected_regions, specialized_results)

        # Stage 4: Generate page segments
        segments = await self._generate_page_segments(
            detected_regions, specialized_results, gray_image.shape
        )

        # Stage 5: Determine reading order
        reading_order = self._determine_reading_order(segments, layout_pattern)

        # Stage 6: Quality assessment
        quality_score = self._assess_segmentation_quality(segments, image.shape)

        # Create layout structure
        layout_structure = LayoutStructure(
            page_dimensions=(image.shape[1], image.shape[0]),
            document_type=document_type,
            layout_pattern=layout_pattern,
            segments=segments,
            reading_order=reading_order,
            quality_score=quality_score,
            processing_time=time.time() - start_time,
            metadata={
                'total_segments': len(segments),
                'region_types': list(set(seg.region_type for seg in segments)),
                'has_tables': any(seg.region_type == RegionType.TABLE for seg in segments),
                'has_forms': any(seg.region_type == RegionType.FORM_FIELD for seg in segments),
                'has_handwriting': any(seg.region_type == RegionType.HANDWRITING for seg in segments)
            }
        )

        success = quality_score >= self.quality_threshold
        confidence = min(quality_score * 1.2, 1.0)  # Boost confidence slightly

        logger.info(f"Page segmentation completed: {len(segments)} segments, "
                   f"quality={quality_score:.2f}, document_type={document_type.value}")

        return SegmentationResult(
            success=success,
            layout_structure=layout_structure,
            confidence_score=confidence,
            processing_metadata={
                'processing_time': time.time() - start_time,
                'components_used': self._get_enabled_components()
            }
        )

    async def _detect_basic_regions(self, image: np.ndarray) -> Dict[str, Any]:
        """Detect basic document regions"""
        try:
            # Use region detector for basic layout analysis
            result = await asyncio.to_thread(
                self.region_detector.detect_regions, image
            )

            if not result.success:
                return {'success': False}

            # Extract regions and determine layout pattern
            detected_regions = result.detected_regions
            layout_pattern = self._analyze_layout_pattern(detected_regions, image.shape)

            return {
                'success': True,
                'regions': detected_regions,
                'layout_pattern': layout_pattern
            }

        except Exception as e:
            logger.error(f"Basic region detection failed: {e}")
            return {'success': False}

    async def _detect_specialized_components(self,
                                           image: np.ndarray,
                                           basic_regions: List[DetectedRegion]) -> Dict[str, Any]:
        """Detect specialized components like tables, forms, etc."""
        specialized_results = {}

        # Parallel detection of specialized components
        detection_tasks = []

        if self.enable_table_detection:
            detection_tasks.append(
                asyncio.create_task(
                    self._detect_tables(image), name="table_detection"
                )
            )

        if self.enable_form_detection:
            detection_tasks.append(
                asyncio.create_task(
                    self._detect_forms(image), name="form_detection"
                )
            )

        if self.enable_handwriting_detection:
            detection_tasks.append(
                asyncio.create_task(
                    self._detect_handwriting(image), name="handwriting_detection"
                )
            )

        if self.enable_checkbox_detection:
            detection_tasks.append(
                asyncio.create_task(
                    self._detect_checkboxes(image), name="checkbox_detection"
                )
            )

        # Wait for all detections to complete
        if detection_tasks:
            completed_tasks = await asyncio.gather(*detection_tasks, return_exceptions=True)

            for task, result in zip(detection_tasks, completed_tasks):
                task_name = task.get_name()
                if isinstance(result, Exception):
                    logger.warning(f"{task_name} failed: {result}")
                    specialized_results[task_name] = {'success': False, 'error': str(result)}
                else:
                    specialized_results[task_name] = result

        return specialized_results

    async def _detect_tables(self, image: np.ndarray) -> Dict[str, Any]:
        """Detect tables in the image"""
        try:
            result = await asyncio.to_thread(
                self.table_detector.detect_tables, image
            )
            return {
                'success': result.success,
                'tables': result.detected_tables if result.success else [],
                'table_count': len(result.detected_tables) if result.success else 0
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}

    async def _detect_forms(self, image: np.ndarray) -> Dict[str, Any]:
        """Detect form fields in the image"""
        try:
            result = await asyncio.to_thread(
                self.form_detector.detect_form_fields, image
            )
            return {
                'success': result.success,
                'form_fields': result.form_fields if result.success else [],
                'field_count': len(result.form_fields) if result.success else 0
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}

    async def _detect_handwriting(self, image: np.ndarray) -> Dict[str, Any]:
        """Detect handwritten regions in the image"""
        try:
            result = await asyncio.to_thread(
                self.handwriting_detector.detect_handwriting, image
            )
            return {
                'success': result.success,
                'handwriting_regions': result.handwriting_regions if result.success else [],
                'region_count': len(result.handwriting_regions) if result.success else 0
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}

    async def _detect_checkboxes(self, image: np.ndarray) -> Dict[str, Any]:
        """Detect checkboxes in the image"""
        try:
            result = await asyncio.to_thread(
                self.checkbox_detector.detect_checkboxes, image
            )
            return {
                'success': result.success,
                'checkboxes': result.checkboxes if result.success else [],
                'checkbox_count': len(result.checkboxes) if result.success else 0
            }
        except Exception as e:
            return {'success': False, 'error': str(e)}

    def _analyze_layout_pattern(self, regions: List[DetectedRegion], image_shape: Tuple[int, int]) -> LayoutPattern:
        """Analyze the overall layout pattern of the document"""
        if not regions:
            return LayoutPattern.SINGLE_COLUMN

        # Analyze region distribution
        height, width = image_shape

        # Count regions in different vertical zones
        left_third = sum(1 for r in regions if r.bounding_box[0] < width // 3)
        middle_third = sum(1 for r in regions if width // 3 <= r.bounding_box[0] < 2 * width // 3)
        right_third = sum(1 for r in regions if r.bounding_box[0] >= 2 * width // 3)

        # Check for multi-column layout
        if left_third > 0 and right_third > 0 and middle_third < max(left_third, right_third):
            return LayoutPattern.MULTI_COLUMN

        # Check for form-based layout
        form_regions = [r for r in regions if r.region_type == RegionType.FORM_FIELD]
        if len(form_regions) > len(regions) * 0.4:  # More than 40% form fields
            return LayoutPattern.FORM_BASED

        # Check for table-heavy layout
        table_regions = [r for r in regions if r.region_type == RegionType.TABLE]
        if len(table_regions) > len(regions) * 0.3:  # More than 30% tables
            return LayoutPattern.TABLE_HEAVY

        # Check for header/footer pattern
        header_regions = [r for r in regions if r.region_type in [RegionType.HEADER, RegionType.TITLE]]
        footer_regions = [r for r in regions if r.region_type == RegionType.FOOTER]
        if header_regions and footer_regions:
            return LayoutPattern.HEADER_FOOTER

        # Check for mixed layout
        region_types = set(r.region_type for r in regions)
        if len(region_types) > 4:
            return LayoutPattern.MIXED_LAYOUT

        return LayoutPattern.SINGLE_COLUMN

    def _classify_document_type(self,
                               regions: List[DetectedRegion],
                               specialized_results: Dict[str, Any]) -> DocumentType:
        """Classify the overall document type based on detected regions"""

        # Extract key indicators
        region_types = [r.region_type for r in regions]
        has_tables = specialized_results.get('table_detection', {}).get('table_count', 0) > 0
        has_forms = specialized_results.get('form_detection', {}).get('field_count', 0) > 0
        has_checkboxes = specialized_results.get('checkbox_detection', {}).get('checkbox_count', 0) > 0

        # Classification logic based on content patterns
        table_count = specialized_results.get('table_detection', {}).get('table_count', 0)
        form_count = specialized_results.get('form_detection', {}).get('field_count', 0)

        # Lab report indicators
        if table_count > 2 and any('lab' in str(r).lower() for r in regions):
            return DocumentType.LAB_REPORT

        # Prescription indicators
        if form_count > 0 and any(keyword in str(r).lower()
                                 for r in regions
                                 for keyword in ['prescription', 'rx', 'medication']):
            return DocumentType.PRESCRIPTION

        # Medical form indicators
        if form_count > 3 or has_checkboxes:
            return DocumentType.MEDICAL_FORM

        # Insurance form indicators
        if has_forms and any('insurance' in str(r).lower() for r in regions):
            return DocumentType.INSURANCE_FORM

        # Mixed medical document
        if has_tables and has_forms:
            return DocumentType.MIXED_MEDICAL

        return DocumentType.UNKNOWN

    async def _generate_page_segments(self,
                                    regions: List[DetectedRegion],
                                    specialized_results: Dict[str, Any],
                                    image_shape: Tuple[int, int]) -> List[PageSegment]:
        """Generate unified page segments from all detection results"""
        segments = []
        segment_counter = 1

        # Convert basic regions to segments
        for region in regions:
            segment_id = f"seg_{segment_counter:03d}"

            segment = PageSegment(
                segment_id=segment_id,
                region_type=region.region_type,
                bounding_box=region.bounding_box,
                confidence=region.confidence,
                content_preview=getattr(region, 'content_preview', ''),
                metadata={
                    'source': 'region_detector',
                    'original_region_id': getattr(region, 'region_id', None)
                }
            )

            segments.append(segment)
            segment_counter += 1

        # Add specialized detection results
        # Tables
        if 'table_detection' in specialized_results:
            tables = specialized_results['table_detection'].get('tables', [])
            for table in tables:
                segment_id = f"seg_{segment_counter:03d}"

                segment = PageSegment(
                    segment_id=segment_id,
                    region_type=RegionType.TABLE,
                    bounding_box=getattr(table, 'bounding_box', (0, 0, 100, 100)),
                    confidence=getattr(table, 'confidence', 0.8),
                    metadata={
                        'source': 'table_detector',
                        'table_type': getattr(table, 'table_type', TableType.DATA_TABLE).value,
                        'cell_count': getattr(table, 'cell_count', 0)
                    }
                )

                segments.append(segment)
                segment_counter += 1

        # Form fields
        if 'form_detection' in specialized_results:
            form_fields = specialized_results['form_detection'].get('form_fields', [])
            for field in form_fields:
                segment_id = f"seg_{segment_counter:03d}"

                segment = PageSegment(
                    segment_id=segment_id,
                    region_type=RegionType.FORM_FIELD,
                    bounding_box=getattr(field, 'bounding_box', (0, 0, 100, 100)),
                    confidence=getattr(field, 'confidence', 0.7),
                    metadata={
                        'source': 'form_detector',
                        'field_type': getattr(field, 'field_type', 'text'),
                        'is_filled': getattr(field, 'is_filled', False)
                    }
                )

                segments.append(segment)
                segment_counter += 1

        # Remove overlapping segments and merge similar ones
        segments = self._consolidate_segments(segments)

        return segments

    def _consolidate_segments(self, segments: List[PageSegment]) -> List[PageSegment]:
        """Remove overlapping segments and merge similar adjacent ones"""
        if not segments:
            return segments

        # Sort segments by position (top to bottom, left to right)
        segments.sort(key=lambda s: (s.bounding_box[1], s.bounding_box[0]))

        consolidated = []

        for segment in segments:
            # Check for significant overlap with existing segments
            overlaps = False
            for existing in consolidated:
                if self._calculate_overlap(segment.bounding_box, existing.bounding_box) > 0.7:
                    # High overlap - merge or skip
                    if segment.confidence > existing.confidence:
                        # Replace with higher confidence segment
                        consolidated.remove(existing)
                        consolidated.append(segment)
                    overlaps = True
                    break

            if not overlaps:
                consolidated.append(segment)

        return consolidated

    def _calculate_overlap(self, box1: Tuple[int, int, int, int], box2: Tuple[int, int, int, int]) -> float:
        """Calculate overlap ratio between two bounding boxes"""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        # Calculate intersection
        left = max(x1, x2)
        top = max(y1, y2)
        right = min(x1 + w1, x2 + w2)
        bottom = min(y1 + h1, y2 + h2)

        if right <= left or bottom <= top:
            return 0.0

        intersection = (right - left) * (bottom - top)
        area1 = w1 * h1
        area2 = w2 * h2
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def _determine_reading_order(self, segments: List[PageSegment], layout_pattern: LayoutPattern) -> List[str]:
        """Determine the logical reading order of segments"""
        if not segments:
            return []

        if layout_pattern == LayoutPattern.MULTI_COLUMN:
            return self._multi_column_reading_order(segments)
        elif layout_pattern in [LayoutPattern.FORM_BASED, LayoutPattern.TABLE_HEAVY]:
            return self._structured_reading_order(segments)
        else:
            return self._single_column_reading_order(segments)

    def _single_column_reading_order(self, segments: List[PageSegment]) -> List[str]:
        """Reading order for single column layout (top to bottom)"""
        sorted_segments = sorted(segments, key=lambda s: (s.bounding_box[1], s.bounding_box[0]))
        return [seg.segment_id for seg in sorted_segments]

    def _multi_column_reading_order(self, segments: List[PageSegment]) -> List[str]:
        """Reading order for multi-column layout"""
        # Group segments by approximate column position
        if not segments:
            return []

        # Determine column boundaries
        x_positions = [seg.bounding_box[0] for seg in segments]
        avg_x = sum(x_positions) / len(x_positions)

        left_column = [seg for seg in segments if seg.bounding_box[0] < avg_x]
        right_column = [seg for seg in segments if seg.bounding_box[0] >= avg_x]

        # Sort each column by vertical position
        left_column.sort(key=lambda s: s.bounding_box[1])
        right_column.sort(key=lambda s: s.bounding_box[1])

        # Interleave columns based on vertical alignment
        reading_order = []
        i = j = 0

        while i < len(left_column) and j < len(right_column):
            if left_column[i].bounding_box[1] <= right_column[j].bounding_box[1]:
                reading_order.append(left_column[i].segment_id)
                i += 1
            else:
                reading_order.append(right_column[j].segment_id)
                j += 1

        # Add remaining segments
        reading_order.extend([seg.segment_id for seg in left_column[i:]])
        reading_order.extend([seg.segment_id for seg in right_column[j:]])

        return reading_order

    def _structured_reading_order(self, segments: List[PageSegment]) -> List[str]:
        """Reading order for structured documents (forms, tables)"""
        # Prioritize certain region types
        priority_order = {
            RegionType.HEADER: 1,
            RegionType.TITLE: 2,
            RegionType.TABLE: 3,
            RegionType.FORM_FIELD: 4,
            RegionType.PARAGRAPH: 5,
            RegionType.SIGNATURE: 6,
            RegionType.FOOTER: 7
        }

        def sort_key(segment):
            priority = priority_order.get(segment.region_type, 8)
            return (priority, segment.bounding_box[1], segment.bounding_box[0])

        sorted_segments = sorted(segments, key=sort_key)
        return [seg.segment_id for seg in sorted_segments]

    def _assess_segmentation_quality(self, segments: List[PageSegment], image_shape: Tuple[int, int]) -> float:
        """Assess the quality of segmentation results"""
        if not segments:
            return 0.0

        # Quality factors
        factors = []

        # 1. Coverage factor - how much of the page is covered
        total_area = image_shape[0] * image_shape[1]
        covered_area = sum(seg.bounding_box[2] * seg.bounding_box[3] for seg in segments)
        coverage_factor = min(covered_area / total_area, 1.0)
        factors.append(coverage_factor * 0.3)

        # 2. Confidence factor - average confidence of segments
        avg_confidence = sum(seg.confidence for seg in segments) / len(segments)
        factors.append(avg_confidence * 0.4)

        # 3. Diversity factor - variety of detected region types
        unique_types = len(set(seg.region_type for seg in segments))
        diversity_factor = min(unique_types / 6, 1.0)  # Normalize to max 6 types
        factors.append(diversity_factor * 0.2)

        # 4. Structure factor - presence of logical document structure
        has_header = any(seg.region_type == RegionType.HEADER for seg in segments)
        has_content = any(seg.region_type in [RegionType.PARAGRAPH, RegionType.TABLE] for seg in segments)
        structure_factor = 1.0 if has_header and has_content else 0.5
        factors.append(structure_factor * 0.1)

        return sum(factors)

    def _get_enabled_components(self) -> List[str]:
        """Get list of enabled detection components"""
        components = ['region_detector']

        if self.enable_table_detection:
            components.append('table_detector')
        if self.enable_form_detection:
            components.append('form_detector')
        if self.enable_handwriting_detection:
            components.append('handwriting_detector')
        if self.enable_checkbox_detection:
            components.append('checkbox_detector')

        return components