"""
Consolidated PDF Processor

Provides methodical 4-step PDF processing:
1. detect_type() - Determine if PDF is digital or scanned
2. count_pages() - Get total number of pages
3. split_to_pages() - Split PDF into individual page images
4. detect_regions() - Break pages into layout regions (via layout_detection module)

Consolidated from input_detector.py (516 lines) + pdf_page_splitter.py (279 lines)
Reduced to ~400 lines total.
"""

import logging
import time
from pathlib import Path
from typing import Union, Optional, List
import fitz  # PyMuPDF
import magic

from .models import (
    PDFInfo, PDFType, PageImage, PageSplitResult,
    LayoutDetectionResult, LayoutRegion, RegionType
)
from ...core.exceptions import (
    DocumentInvalidException, HealthcareOCRException
)

logger = logging.getLogger(__name__)


class PDFProcessor:
    """
    Unified PDF processing with methodical 4-step workflow.
    CPU-only, no GPU required.
    """

    def __init__(self, output_base_dir: Union[str, Path] = "output", image_dpi: int = 300):
        """
        Initialize PDF processor

        Args:
            output_base_dir: Base directory for output files
            image_dpi: Resolution for page images (300 DPI recommended for OCR)
        """
        self.output_base_dir = Path(output_base_dir)
        self.image_dpi = image_dpi

        # Classification thresholds
        self.born_digital_text_ratio = 0.8  # Min text coverage for born-digital
        self.fax_dpi_threshold = 204  # Typical fax DPI

        # Ensure output directory exists
        self.output_base_dir.mkdir(parents=True, exist_ok=True)

        # Layout detector will be loaded on-demand
        self._layout_detector = None

        logger.info(f"PDF Processor initialized - Output: {self.output_base_dir}, DPI: {self.image_dpi}")

    # ========================================
    # STEP 1: Detect PDF Type
    # ========================================

    def detect_type(self, pdf_path: Union[str, Path]) -> PDFInfo:
        """
        Step 1: Detect if PDF is born-digital (computer-generated) or scanned.

        Analyzes:
        - Text layer presence
        - Text-to-image ratio
        - Page content characteristics

        Args:
            pdf_path: Path to PDF file

        Returns:
            PDFInfo with classification and metadata

        Raises:
            DocumentInvalidException: If PDF is invalid
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise DocumentInvalidException(
                f"PDF file not found: {pdf_path}",
                context={"file_path": str(pdf_path)}
            )

        logger.info(f"Step 1: Detecting PDF type for {pdf_path.name}")

        try:
            doc = fitz.open(str(pdf_path))
            page_count = doc.page_count
            file_size_kb = pdf_path.stat().st_size // 1024

            # Analyze first 3 pages for classification
            analysis_pages = min(3, page_count)
            text_ratios = []
            image_counts = []
            has_text_layer = False
            total_text_length = 0

            for page_num in range(analysis_pages):
                page = doc[page_num]

                # Text analysis
                text = page.get_text()
                text_length = len(text.strip())
                total_text_length += text_length

                if text_length > 50:  # Meaningful text threshold
                    has_text_layer = True

                # Image analysis
                image_list = page.get_images()
                image_counts.append(len(image_list))

                # Calculate text-to-page coverage ratio
                page_area = page.rect.width * page.rect.height
                text_blocks = page.get_text("dict")["blocks"]
                text_area = sum(
                    (block.get("bbox", [0, 0, 0, 0])[2] - block.get("bbox", [0, 0, 0, 0])[0]) *
                    (block.get("bbox", [0, 0, 0, 0])[3] - block.get("bbox", [0, 0, 0, 0])[1])
                    for block in text_blocks if block.get("type") == 0
                )

                text_ratio = text_area / page_area if page_area > 0 else 0
                text_ratios.append(text_ratio)

            doc.close()

            # Classification logic
            avg_text_ratio = sum(text_ratios) / len(text_ratios) if text_ratios else 0
            avg_images_per_page = sum(image_counts) / len(image_counts) if image_counts else 0

            analysis_notes = []

            # Born-digital: High text ratio, few images
            if (avg_text_ratio > self.born_digital_text_ratio and
                    has_text_layer and avg_images_per_page < 2):
                pdf_type = PDFType.BORN_DIGITAL
                confidence = 0.9
                analysis_notes.append(f"High text coverage ({avg_text_ratio:.1%}) indicates born-digital")

            # Fax: Metadata or low DPI indicators
            elif self._is_fax_pdf(pdf_path):
                pdf_type = PDFType.FAX
                confidence = 0.8
                analysis_notes.append("Fax characteristics detected in metadata")

            # Scanned: Image-heavy content
            else:
                pdf_type = PDFType.SCANNED
                confidence = 0.75
                analysis_notes.append(f"Image-heavy ({avg_images_per_page:.1f} imgs/page) suggests scanned")

            result = PDFInfo(
                file_path=pdf_path,
                pdf_type=pdf_type,
                page_count=page_count,
                file_size_kb=file_size_kb,
                has_text_layer=has_text_layer,
                is_searchable=(has_text_layer and total_text_length > 100),
                confidence=confidence,
                dpi=self._extract_pdf_dpi(pdf_path),
                color_mode="RGB",
                metadata={},
                analysis_notes=analysis_notes
            )

            logger.info(f"✓ PDF Type: {pdf_type.value}, Pages: {page_count}, Confidence: {confidence:.2f}")
            return result

        except Exception as e:
            raise DocumentInvalidException(
                f"PDF type detection failed: {str(e)}",
                context={"file_path": str(pdf_path), "error": str(e)}
            )

    # ========================================
    # STEP 2: Count Pages
    # ========================================

    def count_pages(self, pdf_path: Union[str, Path]) -> int:
        """
        Step 2: Get total number of pages in PDF.

        Simple and fast metadata extraction.

        Args:
            pdf_path: Path to PDF file

        Returns:
            Number of pages

        Raises:
            DocumentInvalidException: If PDF is invalid
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise DocumentInvalidException(
                f"PDF file not found: {pdf_path}",
                context={"file_path": str(pdf_path)}
            )

        try:
            doc = fitz.open(str(pdf_path))
            page_count = doc.page_count
            doc.close()

            logger.info(f"Step 2: PDF has {page_count} pages")
            return page_count

        except Exception as e:
            raise DocumentInvalidException(
                f"Failed to count pages: {str(e)}",
                context={"file_path": str(pdf_path)}
            )

    # ========================================
    # STEP 3: Split to Pages
    # ========================================

    def split_to_pages(self, pdf_path: Union[str, Path],
                       output_dir: Optional[Path] = None,
                       dpi: Optional[int] = None) -> PageSplitResult:
        """
        Step 3: Split PDF into individual page images.

        Converts each page to high-resolution PNG for OCR processing.

        Args:
            pdf_path: Path to PDF file
            output_dir: Output directory (uses default if None)
            dpi: Override default DPI (uses self.image_dpi if None)

        Returns:
            PageSplitResult with list of PageImage objects

        Raises:
            DocumentInvalidException: If PDF is invalid
        """
        start_time = time.time()
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            return PageSplitResult(
                success=False,
                total_pages=0,
                pages_converted=0,
                output_directory=None,
                page_images=[],
                processing_time=0.0,
                errors=[f"PDF file not found: {pdf_path}"]
            )

        # Set DPI
        target_dpi = dpi if dpi is not None else self.image_dpi

        # Create output folder
        if output_dir is None:
            pdf_name = pdf_path.stem
            output_dir = self.output_base_dir / f"{pdf_name}_pages"
        output_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Step 3: Splitting {pdf_path.name} → {output_dir} @ {target_dpi} DPI")

        try:
            doc = fitz.open(str(pdf_path))
            total_pages = len(doc)

            if total_pages == 0:
                doc.close()
                return PageSplitResult(
                    success=False,
                    total_pages=0,
                    pages_converted=0,
                    output_directory=output_dir,
                    page_images=[],
                    processing_time=time.time() - start_time,
                    errors=["PDF contains no pages"]
                )

            page_images = []
            conversion_errors = []

            # Convert each page to image
            for page_num in range(total_pages):
                try:
                    page = doc.load_page(page_num)

                    # Create transformation matrix for desired DPI
                    mat = fitz.Matrix(target_dpi / 72, target_dpi / 72)

                    # Render page to pixmap
                    pix = page.get_pixmap(matrix=mat)

                    # Generate output filename
                    page_filename = f"page_{page_num + 1:04d}.png"
                    page_path = output_dir / page_filename

                    # Save image
                    pix.save(str(page_path))

                    # Create PageImage object
                    file_size_kb = page_path.stat().st_size // 1024
                    page_images.append(PageImage(
                        page_number=page_num + 1,
                        image_path=page_path,
                        width=pix.width,
                        height=pix.height,
                        dpi=target_dpi,
                        format="PNG",
                        file_size_kb=file_size_kb
                    ))

                    logger.debug(f"✓ Page {page_num + 1}/{total_pages}: {pix.width}x{pix.height}")

                except Exception as e:
                    error_msg = f"Failed to convert page {page_num + 1}: {str(e)}"
                    conversion_errors.append(error_msg)
                    logger.error(error_msg)

            doc.close()

            # Calculate results
            processing_time = time.time() - start_time
            success = len(page_images) > 0

            result = PageSplitResult(
                success=success,
                total_pages=total_pages,
                pages_converted=len(page_images),
                output_directory=output_dir,
                page_images=page_images,
                processing_time=processing_time,
                errors=conversion_errors,
                metadata={
                    'target_dpi': target_dpi,
                    'output_format': 'PNG'
                }
            )

            logger.info(f"✓ Split complete: {len(page_images)}/{total_pages} pages in {processing_time:.2f}s")
            return result

        except Exception as e:
            return PageSplitResult(
                success=False,
                total_pages=0,
                pages_converted=0,
                output_directory=output_dir,
                page_images=[],
                processing_time=time.time() - start_time,
                errors=[f"PDF splitting failed: {str(e)}"]
            )

    # ========================================
    # STEP 4: Detect Regions (Layout Chunking)
    # ========================================

    def detect_regions(self, page_image: Union[PageImage, Path, str],
                       method: str = "xycut",
                       min_region_size: int = 100) -> LayoutDetectionResult:
        """
        Step 4: Break page into layout regions/chunks.

        Detects document structure: header, body, footer, tables, etc.

        Args:
            page_image: PageImage object or path to page image file
            method: Detection method - 'xycut' (fast), 'docstrum' (complex), 'auto'
            min_region_size: Minimum region size in pixels

        Returns:
            LayoutDetectionResult with detected regions

        Supported methods:
        - 'xycut': Fast rule-based (80ms/page, CPU-only, good for structured docs)
        - 'docstrum': Bottom-up clustering (300ms/page, CPU-only, good for complex layouts)
        - 'auto': Intelligent selection based on document characteristics

        Raises:
            ValueError: If image not found or method unknown
        """
        # Load layout detector on-demand
        if self._layout_detector is None:
            from .layout_detection import create_layout_detector
            self._layout_detector = create_layout_detector()

        # Convert input to image path
        if isinstance(page_image, PageImage):
            image_path = page_image.image_path
            page_number = page_image.page_number
        else:
            image_path = Path(page_image)
            page_number = 1  # Default if not from PageImage

        if not image_path.exists():
            raise ValueError(f"Image file not found: {image_path}")

        logger.info(f"Step 4: Detecting regions in page {page_number} using method='{method}'")

        # Delegate to layout detector
        result = self._layout_detector.detect_layout(
            image_path=image_path,
            method=method,
            min_region_size=min_region_size
        )

        # Update page number
        result.page_number = page_number

        logger.info(f"✓ Detected {result.total_regions} regions in {result.processing_time:.2f}s")
        return result

    # ========================================
    # Helper Methods
    # ========================================

    def _is_fax_pdf(self, pdf_path: Path) -> bool:
        """Check if PDF has fax characteristics"""
        try:
            doc = fitz.open(str(pdf_path))
            metadata = doc.metadata
            doc.close()

            if metadata:
                producer = metadata.get('producer', '').lower()
                creator = metadata.get('creator', '').lower()
                title = metadata.get('title', '').lower()

                fax_keywords = ['fax', 'facsimile', 'transmission', 'hylafax', 'efax']
                if any(keyword in producer or keyword in creator or keyword in title
                       for keyword in fax_keywords):
                    return True

            return False

        except Exception:
            return False

    def _extract_pdf_dpi(self, pdf_path: Path) -> Optional[int]:
        """Extract DPI from PDF images"""
        try:
            doc = fitz.open(str(pdf_path))
            if doc.page_count > 0:
                page = doc[0]
                image_list = page.get_images()
                if image_list:
                    # Get first image dimensions
                    xref = image_list[0][0]
                    img_dict = doc.extract_image(xref)
                    width = img_dict.get("width", 0)
                    height = img_dict.get("height", 0)

                    # Estimate DPI from dimensions
                    if width > 0 and height > 0:
                        page_width_inches = page.rect.width / 72
                        estimated_dpi = int(width / page_width_inches) if page_width_inches > 0 else None
                        doc.close()
                        return estimated_dpi

            doc.close()
            return None

        except Exception:
            return None


def create_pdf_processor(output_dir: Union[str, Path] = "output", dpi: int = 300) -> PDFProcessor:
    """
    Factory function to create PDF processor.

    Args:
        output_dir: Base output directory
        dpi: Target DPI for page images

    Returns:
        Configured PDFProcessor instance
    """
    return PDFProcessor(output_base_dir=output_dir, image_dpi=dpi)
