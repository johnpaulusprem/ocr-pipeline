"""DocumentRouter — main pipeline orchestrator for OCR routing.

Flow: PyMuPDF (classify) → Surya (scanned pages) → VLM (handwriting regions) → Stitch
"""
import asyncio
import logging
import time
from typing import Any, Optional

import numpy as np

from ..config.pipeline_config import PipelineConfig
from ..engines.pymupdf_engine import PyMuPDFEngine
from ..engines.surya_engine import SuryaEngine
from ..engines.vlm_engine import VLMEngine
from ..engines.handwriting_detector import HandwritingDetector, HandwritingResult
from .data_types import PageClassification, RegionResult, PageResult, DocumentResult
from .region_stitcher import RegionStitcher

logger = logging.getLogger(__name__)


class DocumentRouter:
    """Orchestrate the full OCR pipeline with routing decisions."""

    def __init__(self, config: PipelineConfig):
        self._config = config
        self._pymupdf: Optional[PyMuPDFEngine] = None
        self._surya: Optional[SuryaEngine] = None
        self._vlm: Optional[VLMEngine] = None
        self._hw_detector: Optional[HandwritingDetector] = None
        self._stitcher = RegionStitcher()
        self._initialized = False

    def initialize(self) -> bool:
        """Initialize all enabled engines."""
        cfg = self._config

        # PyMuPDF
        if cfg.engines.pymupdf.enabled:
            self._pymupdf = PyMuPDFEngine(config={
                "digital_text_min_length": cfg.engines.pymupdf.digital_text_min_length,
                "image_coverage_max": cfg.engines.pymupdf.image_coverage_max,
                "render_dpi": cfg.engines.pymupdf.render_dpi,
            })
            if not self._pymupdf.initialize():
                logger.warning("PyMuPDF engine failed to initialize")
                self._pymupdf = None

        # Surya
        if cfg.engines.surya.enabled:
            self._surya = SuryaEngine()
            if not self._surya.initialize():
                logger.warning("Surya engine failed to initialize")
                self._surya = None

        # VLM
        if cfg.engines.vlm.enabled:
            self._vlm = VLMEngine(vlm_config=cfg.engines.vlm)
            if not self._vlm.initialize():
                logger.warning("VLM engine failed to initialize")
                self._vlm = None

        # Handwriting detector
        self._hw_detector = HandwritingDetector(
            line_confidence_floor=cfg.pipeline.line_confidence_floor,
            handwriting_labels=cfg.pipeline.handwriting_labels,
            min_region_area=cfg.pipeline.min_region_area,
        )

        self._initialized = True
        logger.info(f"DocumentRouter initialized. Engines: pymupdf={self._pymupdf is not None}, "
                     f"surya={self._surya is not None}, vlm={self._vlm is not None}")
        return True

    def process_document(self, pdf_path: str, document_type: str = "default") -> DocumentResult:
        """Process a document through the full pipeline.

        Args:
            pdf_path: Path to the PDF file.
            document_type: Document type for VLM routing rules.

        Returns:
            DocumentResult with all pages processed.
        """
        if not self._initialized:
            raise RuntimeError("DocumentRouter not initialized")

        start_time = time.time()

        # Stage 1: PyMuPDF classification
        page_classifications = self._classify_pages(pdf_path)

        # Process each page
        page_results: list[PageResult] = []
        for page_cls in page_classifications:
            if page_cls.is_digital:
                # Digital page — text already extracted by PyMuPDF
                page_result = PageResult(
                    page_number=page_cls.page_number,
                    regions=[RegionResult(
                        bbox=(0, 0, 0, 0), text=page_cls.text or "",
                        source="pymupdf", confidence=1.0,
                        region_type="digital", low_confidence_warning=False,
                    )],
                    full_text=page_cls.text or "",
                    handwriting_percentage=0.0,
                    processing_sources=["pymupdf"],
                )
            else:
                # Scanned page — run through Surya + handwriting detection + VLM
                page_result = self._process_scanned_page(
                    page_cls, document_type=document_type,
                )
            page_results.append(page_result)

        # Merge into document result
        full_text = "\n\n".join(p.full_text for p in page_results if p.full_text)
        total_conf = (
            sum(r.confidence for p in page_results for r in p.regions)
            / max(sum(len(p.regions) for p in page_results), 1)
        )

        return DocumentResult(
            pages=page_results,
            full_text=full_text,
            total_confidence=total_conf,
            engine_stats={"total_time": time.time() - start_time},
        )

    def _classify_pages(self, pdf_path: str) -> list[PageClassification]:
        """Stage 1: Classify pages using PyMuPDF."""
        if self._pymupdf:
            try:
                return self._pymupdf.classify_document(pdf_path)
            except Exception as e:
                logger.error(f"PyMuPDF classification failed: {e}. Treating all pages as scanned.")

        # Fallback: treat entire file as single scanned image
        return [PageClassification(page_number=0, is_digital=False, text=None, image=None)]

    def _process_scanned_page(
        self,
        page_cls: PageClassification,
        document_type: str = "default",
    ) -> PageResult:
        """Process a scanned page through Surya + handwriting detection + VLM."""
        sources: list[str] = []
        regions: list[RegionResult] = []
        hw_pct = 0.0

        if page_cls.image is None:
            return PageResult(
                page_number=page_cls.page_number, regions=[], full_text="",
                handwriting_percentage=0.0, processing_sources=[],
            )

        # Stage 2: Surya OCR
        if not self._surya:
            logger.warning("Surya not available for scanned page")
            return PageResult(
                page_number=page_cls.page_number, regions=[], full_text="",
                handwriting_percentage=0.0, processing_sources=[],
            )

        surya_result = self._surya.recognize_text(
            page_cls.image, detect_layout=True,
        )
        sources.append("surya")

        # Build line info for handwriting detection (uses per-line data)
        lines = []
        for i, bbox in enumerate(surya_result.line_bboxes):
            lines.append({
                "confidence": surya_result.line_confidences[i] if i < len(surya_result.line_confidences) else surya_result.confidence,
                "bbox": bbox,
            })

        layout_regions = []
        if surya_result.layout_info and "regions" in surya_result.layout_info:
            layout_regions = surya_result.layout_info["regions"]

        # Stage 2b: Handwriting detection
        hw_result = self._hw_detector.detect(lines, layout_regions)
        hw_pct = hw_result.handwriting_percentage

        cfg = self._config.pipeline

        # Decide routing
        should_route_vlm = (
            hw_pct >= cfg.handwriting_threshold
            and surya_result.confidence < cfg.confidence_threshold
            and self._vlm is not None
            and not cfg.vlm_dry_run
        )

        if cfg.vlm_dry_run and hw_pct >= cfg.handwriting_threshold:
            logger.info(
                f"[DRY RUN] Page {page_cls.page_number}: would route {len(hw_result.handwriting_regions)} "
                f"regions to VLM (hw={hw_pct:.1%}, conf={surya_result.confidence:.2f})"
            )

        if should_route_vlm and hw_result.handwriting_regions:
            # Stage 3: Route handwriting regions to VLM
            vlm_regions = self._route_to_vlm(
                page_cls.image, hw_result, document_type, surya_result,
            )
            regions.extend(vlm_regions)
            sources.append("vlm")

            # Add non-handwriting regions from Surya (with per-line text)
            for i, bbox in enumerate(surya_result.line_bboxes):
                bbox_tuple = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                is_hw_region = any(
                    self._bbox_in_region(bbox_tuple, hr.bbox)
                    for hr in hw_result.handwriting_regions
                )
                if not is_hw_region:
                    line_text = surya_result.line_texts[i] if i < len(surya_result.line_texts) else ""
                    line_conf = surya_result.line_confidences[i] if i < len(surya_result.line_confidences) else surya_result.confidence
                    regions.append(RegionResult(
                        bbox=bbox_tuple,
                        text=line_text,
                        source="surya",
                        confidence=line_conf,
                        region_type="printed",
                        low_confidence_warning=False,
                    ))
        else:
            # All from Surya — no VLM routing (with per-line text)
            for i, bbox in enumerate(surya_result.line_bboxes):
                bbox_tuple = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
                line_text = surya_result.line_texts[i] if i < len(surya_result.line_texts) else ""
                line_conf = surya_result.line_confidences[i] if i < len(surya_result.line_confidences) else surya_result.confidence
                regions.append(RegionResult(
                    bbox=bbox_tuple,
                    text=line_text,
                    source="surya",
                    confidence=line_conf,
                    region_type="printed",
                    low_confidence_warning=False,
                ))

        # Stitch regions into reading order
        full_text = self._stitcher.stitch(regions)

        return PageResult(
            page_number=page_cls.page_number,
            regions=regions,
            full_text=full_text,
            handwriting_percentage=hw_pct,
            processing_sources=sources,
        )

    def _route_to_vlm(
        self,
        page_image: np.ndarray,
        hw_result: HandwritingResult,
        document_type: str,
        surya_result: Any,
    ) -> list[RegionResult]:
        """Crop handwriting regions and send to VLM."""
        cfg = self._config.pipeline
        vlm_regions: list[RegionResult] = []

        # Sort by area (largest first), cap at max_vlm_regions
        sorted_hw = sorted(
            hw_result.handwriting_regions, key=lambda r: r.area, reverse=True,
        )
        regions_to_process = sorted_hw[:cfg.max_vlm_regions]
        capped_regions = sorted_hw[cfg.max_vlm_regions:]

        # Process VLM regions
        for hw_region in regions_to_process:
            x1, y1, x2, y2 = hw_region.bbox
            # Clamp to image bounds
            h, w = page_image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                continue

            cropped = page_image[y1:y2, x1:x2]

            try:
                vlm_result = asyncio.run(
                    self._vlm.recognize_region(
                        cropped,
                        prompt="Extract all handwritten text from this image accurately.",
                        document_type=document_type,
                        retry_count=cfg.vlm_retry_count,
                    )
                )

                vlm_regions.append(RegionResult(
                    bbox=hw_region.bbox,
                    text=vlm_result.text,
                    source="vlm",
                    confidence=vlm_result.confidence,
                    region_type="handwriting",
                    low_confidence_warning=False,
                ))
            except Exception as e:
                logger.error(f"VLM failed for region {hw_region.bbox}: {e}. Using Surya fallback.")
                vlm_regions.append(RegionResult(
                    bbox=hw_region.bbox,
                    text="",
                    source="surya",
                    confidence=surya_result.confidence,
                    region_type="handwriting",
                    low_confidence_warning=True,
                ))

        # Capped regions get Surya result with warning
        for hw_region in capped_regions:
            vlm_regions.append(RegionResult(
                bbox=hw_region.bbox,
                text="",
                source="surya",
                confidence=surya_result.confidence,
                region_type="handwriting",
                low_confidence_warning=True,
            ))

        return vlm_regions

    def _bbox_in_region(self, line_bbox: tuple, region_bbox: tuple, threshold: float = 0.5) -> bool:
        """Check if a line bbox is within a handwriting region."""
        x1 = max(line_bbox[0], region_bbox[0])
        y1 = max(line_bbox[1], region_bbox[1])
        x2 = min(line_bbox[2], region_bbox[2])
        y2 = min(line_bbox[3], region_bbox[3])

        if x2 <= x1 or y2 <= y1:
            return False

        intersection = (x2 - x1) * (y2 - y1)
        line_area = (line_bbox[2] - line_bbox[0]) * (line_bbox[3] - line_bbox[1])
        return (intersection / max(line_area, 1)) >= threshold

    def cleanup(self):
        """Clean up all engines."""
        if self._pymupdf:
            self._pymupdf.cleanup()
        if self._surya:
            self._surya.cleanup()
        if self._vlm:
            self._vlm.cleanup()
        self._initialized = False
        logger.info("DocumentRouter cleaned up")
