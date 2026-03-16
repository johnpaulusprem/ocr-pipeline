"""
Consolidated PDF processing module for Healthcare OCR System.

Contains three classes:
- PDFHandler: High-level PDF processing for scanned and digital PDFs
- PDFPageExtractor: Professional PDF page extraction with multiple backend support
- PDFPageSplitter: Splits multi-page PDFs into individual page images for OCR processing

Also includes dataclasses for structured results and convenience factory functions.
"""

import io
import logging
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pdfplumber
import pdf2image
import PyPDF2
from PIL import Image

try:
    import pypdfium2 as pdfium
    PDFIUM_AVAILABLE = True
except ImportError:
    PDFIUM_AVAILABLE = False
    logging.warning("pypdfium2 not available - falling back to pdfimages only")

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

from ...core.models import OCRResult
from ...core.exceptions import (
    PDFException, ConfigurationException, DocumentInvalidException,
    EngineFailureException, HealthcareOCRException
)
from ...core.config import config
from ...core.io_utils import temp_directory, ensure_directory, atomic_write_bytes
from ...core.image_preprocessor_advanced import AdvancedImagePreprocessor
from .text_extractor import TextExtractor

logger = logging.getLogger(__name__)

__all__ = [
    "PDFHandler",
    "PDFPageExtractor",
    "PDFPageSplitter",
    "PDFPageInfo",
    "ExtractedPage",
    "PDFExtraction",
    "PageSplitResult",
    "create_pdf_extractor",
    "split_pdf_pages",
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PDFPageInfo:
    """Information about a PDF page"""
    page_number: int
    width: float
    height: float
    rotation: int
    dpi_x: Optional[float] = None
    dpi_y: Optional[float] = None
    has_images: bool = False
    has_text: bool = False
    image_count: int = 0


@dataclass
class ExtractedPage:
    """Result of page extraction"""
    page_number: int
    image_path: Path
    original_width: int
    original_height: int
    extracted_width: int
    extracted_height: int
    dpi: int
    format: str  # PNG, JPEG, TIFF
    extraction_method: str  # 'pdfium', 'pdfimages', 'pymupdf'
    file_size_kb: int
    has_transparency: bool = False


@dataclass
class PDFExtraction:
    """Complete PDF extraction result"""
    source_file: Path
    total_pages: int
    extracted_pages: List[ExtractedPage]
    extraction_method: str
    total_extraction_time: float
    average_dpi: int
    success_rate: float
    metadata: Dict
    temp_directory: Optional[Path] = None


@dataclass
class PageSplitResult:
    """Result of PDF page splitting operation"""
    success: bool
    total_pages: int = 0
    pages_converted: int = 0
    output_directory: Optional[Path] = None
    page_files: List[Path] = field(default_factory=list)
    processing_time: float = 0.0
    errors: List[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PDFHandler
# ---------------------------------------------------------------------------

class PDFHandler:
    """Handles PDF processing for both scanned and digital PDFs"""

    def __init__(self):
        self.config = config.ocr
        self.preprocessor = AdvancedImagePreprocessor()
        self.text_extractor = TextExtractor()

    def process_pdf(self, pdf_path: str) -> OCRResult:
        """
        Process PDF file with intelligent routing

        Args:
            pdf_path: Path to PDF file

        Returns:
            OCRResult object containing extracted text and metadata
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise PDFException(f"PDF file not found: {pdf_path}")

        # Check if PDF has embedded text
        if self.has_embedded_text(pdf_path):
            logger.info(f"Processing {pdf_path.name} as digital PDF")
            return self.extract_digital_text(pdf_path)
        else:
            logger.info(f"Processing {pdf_path.name} as scanned PDF")
            return self.ocr_scanned_pdf(pdf_path)

    def has_embedded_text(self, pdf_path: Path) -> bool:
        """
        Check if PDF contains extractable text

        Args:
            pdf_path: Path to PDF file

        Returns:
            True if PDF has embedded text, False otherwise
        """
        try:
            with pdfplumber.open(pdf_path) as pdf:
                # Check first few pages
                pages_to_check = min(3, len(pdf.pages))

                for i in range(pages_to_check):
                    page = pdf.pages[i]
                    text = page.extract_text()

                    if text and len(text.strip()) > 50:
                        return True

                return False

        except Exception as e:
            logger.warning(f"Error checking PDF text: {str(e)}")
            return False

    def extract_digital_text(self, pdf_path: Path) -> OCRResult:
        """
        Extract text from digital PDF with embedded text

        Args:
            pdf_path: Path to PDF file

        Returns:
            OCRResult with extracted text
        """
        pages_data = []
        all_text = []
        tables = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                metadata = {
                    'num_pages': len(pdf.pages),
                    'pdf_version': pdf.metadata.get('Producer', ''),
                    'creation_date': str(pdf.metadata.get('CreationDate', '')),
                    'modification_date': str(pdf.metadata.get('ModDate', ''))
                }

                for i, page in enumerate(pdf.pages):
                    # Extract text
                    page_text = page.extract_text() or ''

                    # Extract tables
                    page_tables = page.extract_tables()
                    if page_tables:
                        tables.extend(page_tables)

                    # Extract text with layout
                    layout_text = self._extract_with_layout(page)

                    pages_data.append({
                        'page_num': i + 1,
                        'text': page_text,
                        'layout_text': layout_text,
                        'bbox': page.bbox,
                        'tables': page_tables
                    })

                    all_text.append(page_text)

            return OCRResult(
                raw_text='\n\n'.join(all_text),
                pages=pages_data,
                confidence=100.0,  # Digital extraction is perfect
                processing_time=0.0,
                method='digital_extraction',
                metadata=metadata,
                tables=tables
            )

        except Exception as e:
            logger.error(f"Failed to extract digital text: {str(e)}")
            raise PDFException(f"Digital text extraction failed: {str(e)}")

    def ocr_scanned_pdf(self, pdf_path: Path) -> OCRResult:
        """
        OCR scanned PDF pages

        Args:
            pdf_path: Path to PDF file

        Returns:
            OCRResult with OCR extracted text
        """
        # Convert PDF to images
        images = self.pdf_to_images(pdf_path)

        pages_data = []
        all_text = []
        total_confidence = 0

        for i, image in enumerate(images):
            # Convert PIL Image to numpy array
            img_array = np.array(image)

            # Preprocess image
            preprocessed = self.preprocessor.preprocess(img_array)

            # Extract text
            text = self.text_extractor.extract_text(preprocessed)

            # Get detailed OCR data
            ocr_data = self.text_extractor.extract_data(preprocessed)

            # Calculate confidence
            confidence = self.text_extractor.calculate_confidence(preprocessed)

            pages_data.append({
                'page_num': i + 1,
                'text': text,
                'confidence': confidence,
                'ocr_data': ocr_data
            })

            all_text.append(text)
            total_confidence += confidence

        avg_confidence = total_confidence / len(images) if images else 0

        return OCRResult(
            raw_text='\n\n'.join(all_text),
            pages=pages_data,
            confidence=avg_confidence,
            processing_time=0.0,
            method='OCR',
            metadata={'num_pages': len(images)}
        )

    def pdf_to_images(self, pdf_path: Path, dpi: Optional[int] = None) -> List[Image.Image]:
        """
        Convert PDF pages to images

        Args:
            pdf_path: Path to PDF file
            dpi: DPI for conversion (uses config default if None)

        Returns:
            List of PIL Image objects
        """
        if dpi is None:
            dpi = self.config.target_dpi

        try:
            images = pdf2image.convert_from_path(
                pdf_path,
                dpi=dpi,
                thread_count=4,
                fmt='PNG'
            )

            return images

        except Exception as e:
            logger.error(f"Failed to convert PDF to images: {str(e)}")
            raise PDFException(f"PDF to image conversion failed: {str(e)}")

    def extract_metadata(self, pdf_path: Path) -> Dict[str, Any]:
        """
        Extract PDF metadata

        Args:
            pdf_path: Path to PDF file

        Returns:
            Dictionary containing PDF metadata
        """
        metadata = {}

        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)

                metadata = {
                    'num_pages': len(pdf_reader.pages),
                    'encrypted': pdf_reader.is_encrypted
                }

                if pdf_reader.metadata:
                    metadata.update({
                        'title': pdf_reader.metadata.get('/Title', ''),
                        'author': pdf_reader.metadata.get('/Author', ''),
                        'subject': pdf_reader.metadata.get('/Subject', ''),
                        'creator': pdf_reader.metadata.get('/Creator', ''),
                        'producer': pdf_reader.metadata.get('/Producer', ''),
                        'creation_date': str(pdf_reader.metadata.get('/CreationDate', '')),
                        'modification_date': str(pdf_reader.metadata.get('/ModDate', ''))
                    })

        except Exception as e:
            logger.warning(f"Failed to extract metadata: {str(e)}")

        return metadata

    def extract_images_from_pdf(self, pdf_path: Path) -> List[Tuple[int, Image.Image]]:
        """
        Extract embedded images from PDF

        Args:
            pdf_path: Path to PDF file

        Returns:
            List of tuples (page_number, image)
        """
        images = []

        try:
            with pdfplumber.open(pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    page_images = page.images

                    for img in page_images:
                        # Extract image data
                        if 'stream' in img:
                            image_data = img['stream'].get_data()
                            image = Image.open(io.BytesIO(image_data))
                            images.append((i + 1, image))

        except Exception as e:
            logger.warning(f"Failed to extract images: {str(e)}")

        return images

    def _extract_with_layout(self, page) -> str:
        """
        Extract text while preserving layout

        Args:
            page: pdfplumber page object

        Returns:
            Text with preserved layout
        """
        try:
            # Extract words with positions
            words = page.extract_words(
                x_tolerance=3,
                y_tolerance=3,
                keep_blank_chars=True
            )

            if not words:
                return ''

            # Sort by y position (top to bottom), then x position (left to right)
            words.sort(key=lambda w: (w['top'], w['x0']))

            # Group words into lines
            lines = []
            current_line = []
            last_top = None

            for word in words:
                if last_top is None or abs(word['top'] - last_top) < 5:
                    current_line.append(word)
                else:
                    if current_line:
                        lines.append(current_line)
                    current_line = [word]

                last_top = word['top']

            if current_line:
                lines.append(current_line)

            # Convert lines to text with spacing
            text_lines = []
            for line in lines:
                line.sort(key=lambda w: w['x0'])

                line_text = ''
                last_x1 = None

                for word in line:
                    if last_x1 is not None:
                        # Add spaces based on gap between words
                        gap = word['x0'] - last_x1
                        if gap > 5:
                            line_text += ' ' * max(1, int(gap / 5))

                    line_text += word['text']
                    last_x1 = word['x1']

                text_lines.append(line_text)

            return '\n'.join(text_lines)

        except Exception as e:
            logger.warning(f"Layout extraction failed: {str(e)}")
            return page.extract_text() or ''

    def split_pdf(self, pdf_path: Path, output_dir: Path) -> List[Path]:
        """
        Split PDF into individual page files using temporary directory for safety

        Args:
            pdf_path: Path to PDF file
            output_dir: Directory to save split pages

        Returns:
            List of paths to split PDF files
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        output_files = []

        try:
            with temp_directory(prefix="pdf_split_") as temp_dir:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)

                    for i in range(len(pdf_reader.pages)):
                        pdf_writer = PyPDF2.PdfWriter()
                        pdf_writer.add_page(pdf_reader.pages[i])

                        # Write to temporary location first
                        temp_file = temp_dir / f"{pdf_path.stem}_page_{i+1}.pdf"
                        final_file = output_dir / f"{pdf_path.stem}_page_{i+1}.pdf"

                        # Write PDF content to bytes buffer
                        buffer = io.BytesIO()
                        pdf_writer.write(buffer)

                        # Use atomic write to ensure file integrity
                        atomic_write_bytes(buffer.getvalue(), final_file)
                        output_files.append(final_file)

                return output_files

        except Exception as e:
            logger.error(f"Failed to split PDF: {str(e)}")
            raise PDFException(f"PDF splitting failed: {str(e)}")


# ---------------------------------------------------------------------------
# PDFPageExtractor
# ---------------------------------------------------------------------------

class PDFPageExtractor:
    """
    Professional PDF page extraction with multiple backend support.
    Prioritizes quality and handles various PDF types optimally.
    """

    def __init__(self,
                 target_dpi: int = 300,
                 max_dpi: int = 600,
                 prefer_pdfium: bool = True,
                 use_pdfimages_fallback: bool = True):
        """
        Initialize PDF page extractor

        Args:
            target_dpi: Target DPI for extraction
            max_dpi: Maximum DPI to prevent excessive memory usage
            prefer_pdfium: Prefer pypdfium2 over other methods
            use_pdfimages_fallback: Use pdfimages as fallback method
        """
        self.target_dpi = target_dpi
        self.max_dpi = max_dpi
        self.prefer_pdfium = prefer_pdfium
        self.use_pdfimages_fallback = use_pdfimages_fallback

        # Check available extraction methods
        self.available_methods = self._check_available_methods()

        if not self.available_methods:
            raise ConfigurationException(
                "No PDF extraction methods available. Please install pypdfium2, pdfimages, or PyMuPDF."
            )

        logger.info(f"PDF extractor initialized with methods: {self.available_methods}")

    def _check_available_methods(self) -> List[str]:
        """Check which extraction methods are available"""
        methods = []

        # Check pypdfium2
        if PDFIUM_AVAILABLE:
            methods.append('pdfium')

        # Check pdfimages (poppler-utils)
        try:
            result = subprocess.run(['pdfimages', '--help'],
                                    capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                methods.append('pdfimages')
        except (subprocess.SubprocessError, FileNotFoundError):
            logger.debug("pdfimages not available")

        # Check PyMuPDF
        if PYMUPDF_AVAILABLE:
            methods.append('pymupdf')

        return methods

    def extract_pages(self, pdf_path: Union[str, Path],
                      output_dir: Optional[Path] = None,
                      page_range: Optional[Tuple[int, int]] = None) -> PDFExtraction:
        """
        Extract pages from PDF with optimal method selection

        Args:
            pdf_path: Path to PDF file
            output_dir: Output directory (temp dir used if None)
            page_range: Tuple of (start_page, end_page) 1-indexed, None for all

        Returns:
            PDFExtraction result with extracted pages

        Raises:
            DocumentInvalidException: If PDF is invalid
            EngineFailureException: If extraction fails
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise DocumentInvalidException(
                f"PDF file not found: {pdf_path}",
                context={"pdf_path": str(pdf_path)}
            )

        start_time = time.time()

        try:
            # Analyze PDF first
            pdf_info = self._analyze_pdf(pdf_path)
            logger.info(f"PDF analysis: {len(pdf_info)} pages, method selection...")

            # Select optimal extraction method
            method = self._select_extraction_method(pdf_path, pdf_info)
            logger.info(f"Selected extraction method: {method}")

            # Set up output directory
            if output_dir is None:
                temp_dir = tempfile.mkdtemp(prefix="pdf_extract_")
                output_dir = Path(temp_dir)
                use_temp = True
            else:
                ensure_directory(output_dir)
                use_temp = False

            # Extract pages using selected method
            extracted_pages = self._extract_with_method(
                pdf_path, output_dir, method, pdf_info, page_range
            )

            # Calculate metrics
            total_time = time.time() - start_time
            success_rate = len(extracted_pages) / len(pdf_info) * 100

            avg_dpi = int(np.mean([page.dpi for page in extracted_pages])) if extracted_pages else self.target_dpi

            return PDFExtraction(
                source_file=pdf_path,
                total_pages=len(pdf_info),
                extracted_pages=extracted_pages,
                extraction_method=method,
                total_extraction_time=total_time,
                average_dpi=avg_dpi,
                success_rate=success_rate,
                metadata=self._extract_pdf_metadata(pdf_path),
                temp_directory=output_dir if use_temp else None
            )

        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise EngineFailureException(
                engine_name="pdf_extractor",
                message=f"PDF extraction failed: {str(e)}",
                context={"pdf_path": str(pdf_path), "error": str(e)}
            )

    def _analyze_pdf(self, pdf_path: Path) -> List[PDFPageInfo]:
        """Analyze PDF structure and characteristics"""
        pages = []

        if 'pdfium' in self.available_methods:
            pages = self._analyze_with_pdfium(pdf_path)
        elif 'pymupdf' in self.available_methods:
            pages = self._analyze_with_pymupdf(pdf_path)
        else:
            # Fallback: basic analysis with pdfimages
            pages = self._analyze_with_pdfimages(pdf_path)

        return pages

    def _analyze_with_pdfium(self, pdf_path: Path) -> List[PDFPageInfo]:
        """Analyze PDF using pypdfium2"""
        try:
            pdf = pdfium.PdfDocument(str(pdf_path))
            pages = []

            for i in range(len(pdf)):
                page = pdf[i]

                # Get page dimensions
                width, height = page.get_size()
                rotation = page.get_rotation()

                # Check for images and text (simplified)
                has_images = len(page.get_objects()) > 0
                has_text = len(page.get_textpage().get_text_range()) > 0

                pages.append(PDFPageInfo(
                    page_number=i + 1,
                    width=width,
                    height=height,
                    rotation=rotation,
                    has_images=has_images,
                    has_text=has_text,
                    image_count=len([obj for obj in page.get_objects()
                                     if obj.get_type() == pdfium.FPDF_PAGEOBJ_IMAGE])
                ))

            pdf.close()
            return pages

        except Exception as e:
            logger.warning(f"Pdfium analysis failed: {e}")
            return []

    def _analyze_with_pymupdf(self, pdf_path: Path) -> List[PDFPageInfo]:
        """Analyze PDF using PyMuPDF"""
        try:
            doc = fitz.open(str(pdf_path))
            pages = []

            for page_num in range(doc.page_count):
                page = doc[page_num]
                rect = page.rect

                # Check for images and text
                images = page.get_images()
                text = page.get_text().strip()

                pages.append(PDFPageInfo(
                    page_number=page_num + 1,
                    width=rect.width,
                    height=rect.height,
                    rotation=page.rotation,
                    has_images=len(images) > 0,
                    has_text=len(text) > 0,
                    image_count=len(images)
                ))

            doc.close()
            return pages

        except Exception as e:
            logger.warning(f"PyMuPDF analysis failed: {e}")
            return []

    def _analyze_with_pdfimages(self, pdf_path: Path) -> List[PDFPageInfo]:
        """Basic analysis using pdfimages output"""
        try:
            with temp_directory() as temp_dir:
                # Run pdfimages to get info
                cmd = ['pdfimages', '-list', str(pdf_path)]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

                if result.returncode != 0:
                    logger.warning(f"pdfimages list failed: {result.stderr}")
                    return []

                # Parse output (simplified - assumes 1 page for now)
                return [PDFPageInfo(
                    page_number=1,
                    width=800,  # Default values
                    height=1100,
                    rotation=0,
                    has_images=True,
                    has_text=False,  # pdfimages can't detect text
                    image_count=1
                )]

        except Exception as e:
            logger.warning(f"pdfimages analysis failed: {e}")
            return [PDFPageInfo(1, 800, 1100, 0)]  # Minimal fallback

    def _select_extraction_method(self, pdf_path: Path,
                                  pdf_info: List[PDFPageInfo]) -> str:
        """Select optimal extraction method based on PDF characteristics"""

        # Calculate characteristics
        avg_images_per_page = np.mean([p.image_count for p in pdf_info]) if pdf_info else 0
        has_text_pages = sum(1 for p in pdf_info if p.has_text)
        total_pages = len(pdf_info)

        logger.debug(f"PDF characteristics: {avg_images_per_page:.1f} imgs/page, "
                     f"{has_text_pages}/{total_pages} pages with text")

        # Decision logic
        if self.prefer_pdfium and 'pdfium' in self.available_methods:
            # pypdfium2 is generally best for quality and consistency
            return 'pdfium'

        elif avg_images_per_page >= 1 and 'pdfimages' in self.available_methods:
            # pdfimages excels at image-heavy documents (scanned PDFs)
            return 'pdfimages'

        elif 'pymupdf' in self.available_methods:
            # PyMuPDF as reliable fallback
            return 'pymupdf'

        elif 'pdfium' in self.available_methods:
            return 'pdfium'

        else:
            # Last resort
            return self.available_methods[0]

    def _extract_with_method(self, pdf_path: Path, output_dir: Path,
                             method: str, pdf_info: List[PDFPageInfo],
                             page_range: Optional[Tuple[int, int]]) -> List[ExtractedPage]:
        """Extract pages using the specified method"""

        if method == 'pdfium':
            return self._extract_with_pdfium(pdf_path, output_dir, page_range)
        elif method == 'pdfimages':
            return self._extract_with_pdfimages(pdf_path, output_dir, page_range)
        elif method == 'pymupdf':
            return self._extract_with_pymupdf(pdf_path, output_dir, page_range)
        else:
            raise EngineFailureException(
                engine_name="pdf_extractor",
                message=f"Unknown extraction method: {method}"
            )

    def _extract_with_pdfium(self, pdf_path: Path, output_dir: Path,
                             page_range: Optional[Tuple[int, int]]) -> List[ExtractedPage]:
        """Extract using pypdfium2"""
        extracted_pages = []

        try:
            pdf = pdfium.PdfDocument(str(pdf_path))
            total_pages = len(pdf)

            start_page = page_range[0] - 1 if page_range else 0
            end_page = page_range[1] if page_range else total_pages

            for page_idx in range(start_page, min(end_page, total_pages)):
                page = pdf[page_idx]
                page_num = page_idx + 1

                # Calculate render dimensions
                width, height = page.get_size()
                scale = self.target_dpi / 72.0  # PDF units are 72 DPI

                render_width = int(width * scale)
                render_height = int(height * scale)

                # Render page
                bitmap = page.render(
                    scale=scale,
                    rotation=0,
                    crop=None,
                    colour=(255, 255, 255, 255)
                )

                # Convert to PIL Image
                pil_image = bitmap.to_pil()

                # Save as PNG for lossless quality
                output_path = output_dir / f"page_{page_num:04d}.png"
                pil_image.save(output_path, 'PNG', optimize=True)

                file_size_kb = output_path.stat().st_size // 1024

                extracted_pages.append(ExtractedPage(
                    page_number=page_num,
                    image_path=output_path,
                    original_width=int(width),
                    original_height=int(height),
                    extracted_width=render_width,
                    extracted_height=render_height,
                    dpi=self.target_dpi,
                    format='PNG',
                    extraction_method='pdfium',
                    file_size_kb=file_size_kb,
                    has_transparency=pil_image.mode in ['RGBA', 'LA']
                ))

                logger.debug(f"Extracted page {page_num} with pdfium: {render_width}x{render_height}")

            pdf.close()
            return extracted_pages

        except Exception as e:
            raise EngineFailureException(
                engine_name="pdfium_extractor",
                message=f"Pdfium extraction failed: {str(e)}",
                context={"pdf_path": str(pdf_path)}
            )

    def _extract_with_pdfimages(self, pdf_path: Path, output_dir: Path,
                                page_range: Optional[Tuple[int, int]]) -> List[ExtractedPage]:
        """Extract using pdfimages (poppler-utils)"""
        extracted_pages = []

        try:
            # Build pdfimages command
            cmd = ['pdfimages', '-png', '-j', str(pdf_path), str(output_dir / 'page')]

            if page_range:
                cmd.extend(['-f', str(page_range[0]), '-l', str(page_range[1])])

            # Execute pdfimages
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

            if result.returncode != 0:
                logger.warning(f"pdfimages stderr: {result.stderr}")
                # Continue anyway, may have partial success

            # Find extracted images
            image_files = sorted(output_dir.glob('page-*.png')) + sorted(output_dir.glob('page-*.jpg'))

            for idx, image_path in enumerate(image_files):
                try:
                    with Image.open(image_path) as img:
                        width, height = img.size

                        # Extract DPI from image if available
                        dpi = img.info.get('dpi', (self.target_dpi, self.target_dpi))
                        if isinstance(dpi, tuple):
                            dpi = int(dpi[0])
                        else:
                            dpi = int(dpi)

                        file_size_kb = image_path.stat().st_size // 1024

                        extracted_pages.append(ExtractedPage(
                            page_number=idx + 1,
                            image_path=image_path,
                            original_width=width,
                            original_height=height,
                            extracted_width=width,
                            extracted_height=height,
                            dpi=dpi,
                            format=img.format,
                            extraction_method='pdfimages',
                            file_size_kb=file_size_kb,
                            has_transparency=img.mode in ['RGBA', 'LA']
                        ))

                except Exception as e:
                    logger.warning(f"Failed to process extracted image {image_path}: {e}")
                    continue

            logger.info(f"pdfimages extracted {len(extracted_pages)} pages")
            return extracted_pages

        except subprocess.TimeoutExpired:
            raise EngineFailureException(
                engine_name="pdfimages_extractor",
                message="pdfimages extraction timed out",
                context={"pdf_path": str(pdf_path)}
            )
        except Exception as e:
            raise EngineFailureException(
                engine_name="pdfimages_extractor",
                message=f"pdfimages extraction failed: {str(e)}",
                context={"pdf_path": str(pdf_path)}
            )

    def _extract_with_pymupdf(self, pdf_path: Path, output_dir: Path,
                              page_range: Optional[Tuple[int, int]]) -> List[ExtractedPage]:
        """Extract using PyMuPDF"""
        extracted_pages = []

        try:
            doc = fitz.open(str(pdf_path))

            start_page = (page_range[0] - 1) if page_range else 0
            end_page = page_range[1] if page_range else doc.page_count

            for page_num in range(start_page, min(end_page, doc.page_count)):
                page = doc[page_num]

                # Calculate zoom for target DPI
                mat = fitz.Matrix(self.target_dpi / 72.0, self.target_dpi / 72.0)

                # Render page
                pix = page.get_pixmap(matrix=mat, alpha=False)

                # Save as PNG
                output_path = output_dir / f"page_{page_num + 1:04d}.png"
                pix.save(str(output_path))

                file_size_kb = output_path.stat().st_size // 1024

                extracted_pages.append(ExtractedPage(
                    page_number=page_num + 1,
                    image_path=output_path,
                    original_width=int(page.rect.width),
                    original_height=int(page.rect.height),
                    extracted_width=pix.width,
                    extracted_height=pix.height,
                    dpi=self.target_dpi,
                    format='PNG',
                    extraction_method='pymupdf',
                    file_size_kb=file_size_kb,
                    has_transparency=False
                ))

                pix = None  # Free memory

            doc.close()
            logger.info(f"PyMuPDF extracted {len(extracted_pages)} pages")
            return extracted_pages

        except Exception as e:
            raise EngineFailureException(
                engine_name="pymupdf_extractor",
                message=f"PyMuPDF extraction failed: {str(e)}",
                context={"pdf_path": str(pdf_path)}
            )

    def _extract_pdf_metadata(self, pdf_path: Path) -> Dict:
        """Extract PDF metadata"""
        metadata = {}

        try:
            if 'pymupdf' in self.available_methods:
                doc = fitz.open(str(pdf_path))
                metadata = doc.metadata or {}
                doc.close()
            elif PDFIUM_AVAILABLE:
                # pypdfium2 metadata extraction would go here
                pass

        except Exception as e:
            logger.debug(f"Metadata extraction failed: {e}")

        return metadata

    def cleanup_extraction(self, extraction: PDFExtraction):
        """Clean up temporary files from extraction"""
        if extraction.temp_directory and extraction.temp_directory.exists():
            try:
                shutil.rmtree(extraction.temp_directory)
                logger.debug(f"Cleaned up temp directory: {extraction.temp_directory}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp directory: {e}")


# ---------------------------------------------------------------------------
# PDFPageSplitter
# ---------------------------------------------------------------------------

class PDFPageSplitter:
    """
    Splits multi-page PDFs into individual page images for OCR processing.
    Creates organized folder structure with PDF name as folder.
    """

    def __init__(self,
                 output_base_dir: Union[str, Path] = "output",
                 image_dpi: int = 300,
                 image_format: str = "png"):
        """
        Initialize PDF Page Splitter

        Args:
            output_base_dir: Base directory for output folders
            image_dpi: Resolution for page images (300 DPI recommended for OCR)
            image_format: Output image format (png, jpg)
        """
        self.output_base_dir = Path(output_base_dir)
        self.image_dpi = image_dpi
        self.image_format = image_format.lower()

        # Ensure output directory exists
        self.output_base_dir.mkdir(parents=True, exist_ok=True)

        # Setup logging
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")

        self.logger.info(f"PDF Page Splitter initialized - Output: {self.output_base_dir}, DPI: {self.image_dpi}")

    def split_pdf_to_pages(self, pdf_path: Union[str, Path]) -> PageSplitResult:
        """
        Split PDF into individual page images

        Args:
            pdf_path: Path to the PDF file

        Returns:
            PageSplitResult with details of the splitting operation
        """
        start_time = time.time()
        pdf_path = Path(pdf_path)

        # Validate input
        if not pdf_path.exists():
            return PageSplitResult(
                success=False,
                errors=[f"PDF file not found: {pdf_path}"]
            )

        if pdf_path.suffix.lower() != '.pdf':
            return PageSplitResult(
                success=False,
                errors=[f"File is not a PDF: {pdf_path}"]
            )

        # Create output folder named after PDF
        pdf_name = pdf_path.stem  # Get filename without extension
        output_folder = self.output_base_dir / f"{pdf_name}_pages"
        output_folder.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Splitting PDF: {pdf_path.name} -> {output_folder}")

        try:
            # Open PDF document
            doc = fitz.open(str(pdf_path))
            total_pages = len(doc)

            if total_pages == 0:
                doc.close()
                return PageSplitResult(
                    success=False,
                    errors=["PDF contains no pages"]
                )

            self.logger.info(f"PDF has {total_pages} pages")

            # Convert each page to image
            page_files = []
            conversion_errors = []

            for page_num in range(total_pages):
                try:
                    page = doc.load_page(page_num)

                    # Create transformation matrix for desired DPI
                    mat = fitz.Matrix(self.image_dpi / 72, self.image_dpi / 72)

                    # Render page to image
                    pix = page.get_pixmap(matrix=mat)

                    # Generate output filename
                    page_filename = f"page_{page_num + 1:04d}.{self.image_format}"
                    page_path = output_folder / page_filename

                    # Save image
                    pix.save(str(page_path))
                    page_files.append(page_path)

                    self.logger.debug(f"Converted page {page_num + 1}/{total_pages} -> {page_filename}")

                except Exception as e:
                    error_msg = f"Failed to convert page {page_num + 1}: {str(e)}"
                    conversion_errors.append(error_msg)
                    self.logger.error(error_msg)

            # Close PDF document
            doc.close()

            # Calculate results
            pages_converted = len(page_files)
            processing_time = time.time() - start_time

            # Determine success
            success = pages_converted > 0
            if conversion_errors:
                self.logger.warning(f"Completed with {len(conversion_errors)} errors")

            result = PageSplitResult(
                success=success,
                total_pages=total_pages,
                pages_converted=pages_converted,
                output_directory=output_folder,
                page_files=page_files,
                processing_time=processing_time,
                errors=conversion_errors,
                metadata={
                    'pdf_name': pdf_name,
                    'image_dpi': self.image_dpi,
                    'image_format': self.image_format,
                    'output_folder': str(output_folder)
                }
            )

            self.logger.info(
                f"PDF splitting completed: {pages_converted}/{total_pages} pages "
                f"in {processing_time:.2f}s -> {output_folder}"
            )

            return result

        except Exception as e:
            error_msg = f"PDF splitting failed: {str(e)}"
            self.logger.error(error_msg)

            return PageSplitResult(
                success=False,
                processing_time=time.time() - start_time,
                errors=[error_msg]
            )

    def get_pdf_info(self, pdf_path: Union[str, Path]) -> dict:
        """
        Get basic information about a PDF without splitting

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Dictionary with PDF information
        """
        pdf_path = Path(pdf_path)

        try:
            doc = fitz.open(str(pdf_path))
            info = {
                'filename': pdf_path.name,
                'total_pages': len(doc),
                'is_encrypted': doc.is_encrypted,
                'metadata': doc.metadata,
                'file_size': pdf_path.stat().st_size
            }
            doc.close()
            return info

        except Exception as e:
            return {
                'filename': pdf_path.name,
                'error': str(e),
                'total_pages': 0
            }

    def cleanup_old_page_folders(self, days_old: int = 7) -> int:
        """
        Clean up old page folders to save disk space

        Args:
            days_old: Remove folders older than this many days

        Returns:
            Number of folders removed
        """
        removed_count = 0
        cutoff_time = time.time() - (days_old * 24 * 3600)

        try:
            for folder in self.output_base_dir.iterdir():
                if folder.is_dir() and folder.name.endswith('_pages'):
                    folder_time = folder.stat().st_mtime
                    if folder_time < cutoff_time:
                        shutil.rmtree(folder)
                        removed_count += 1
                        self.logger.info(f"Removed old page folder: {folder.name}")

        except Exception as e:
            self.logger.error(f"Cleanup failed: {str(e)}")

        return removed_count


# ---------------------------------------------------------------------------
# Factory / convenience functions
# ---------------------------------------------------------------------------

def create_pdf_extractor(target_dpi: int = 300) -> PDFPageExtractor:
    """Factory function to create PDF page extractor"""
    return PDFPageExtractor(target_dpi=target_dpi)


def split_pdf_pages(pdf_path: Union[str, Path],
                    output_dir: Union[str, Path] = "output",
                    dpi: int = 300) -> PageSplitResult:
    """
    Convenience function to split a PDF into page images

    Args:
        pdf_path: Path to the PDF file
        output_dir: Output directory for page folders
        dpi: Image resolution

    Returns:
        PageSplitResult with operation details
    """
    splitter = PDFPageSplitter(output_base_dir=output_dir, image_dpi=dpi)
    return splitter.split_pdf_to_pages(pdf_path)
