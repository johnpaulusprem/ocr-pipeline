"""
Input type detection for healthcare documents.
Detects born-digital PDFs vs scanned PDFs, images, TIFF, fax formats.
"""

import logging
import fitz  # PyMuPDF
import magic
import numpy as np
from pathlib import Path
from enum import Enum
from typing import Union, Dict, List, Optional, Tuple
from dataclasses import dataclass
from PIL import Image, ExifTags
import io
import cv2

from ...core.exceptions import (
    DocumentInvalidException, HealthcareOCRException, ErrorSeverity
)

logger = logging.getLogger(__name__)


class InputFormat(Enum):
    """Enumeration of input document formats"""
    BORN_DIGITAL_PDF = "born_digital_pdf"
    SCANNED_PDF = "scanned_pdf"
    IMAGE_PNG = "image_png"
    IMAGE_JPG = "image_jpg"
    IMAGE_TIFF = "image_tiff"
    MULTIPAGE_TIFF = "multipage_tiff"
    FAX_TIFF = "fax_tiff"
    FAX_PDF = "fax_pdf"
    CAMERA_PHONE = "camera_phone"
    UNKNOWN = "unknown"


class DocumentOrigin(Enum):
    """Document origin classification"""
    DIGITAL_NATIVE = "digital_native"
    SCANNED_DOCUMENT = "scanned_document"
    PHOTOGRAPHED = "photographed"
    FAX_TRANSMISSION = "fax_transmission"
    UNKNOWN = "unknown"


@dataclass
class InputDetectionResult:
    """Result of input type detection analysis"""
    format: InputFormat
    origin: DocumentOrigin
    dpi: Optional[int]
    color_mode: str  # RGB, RGBA, L, CMYK
    page_count: int
    file_size_kb: int
    has_text_layer: bool
    is_searchable: bool
    compression: Optional[str]
    metadata: Dict[str, any]
    confidence: float
    analysis_notes: List[str]


class InputTypeDetector:
    """
    Advanced input type detection for healthcare documents.
    Classifies document type, origin, and characteristics for optimal processing.
    """
    
    def __init__(self):
        """Initialize the input type detector"""
        self.logger = logging.getLogger(__name__)
        
        # Quality thresholds for classification
        self.born_digital_text_ratio = 0.8  # Min text-to-image ratio for born digital
        self.fax_dpi_threshold = 204  # Typical fax DPI
        self.photo_exif_indicators = ['camera', 'phone', 'mobile']
        
        # File signature patterns
        self.magic_patterns = {
            'pdf': b'%PDF',
            'tiff': [b'II*\x00', b'MM\x00*'],  # Little/Big endian TIFF
            'jpeg': b'\xff\xd8\xff',
            'png': b'\x89PNG\r\n\x1a\n'
        }
    
    def detect_input_type(self, file_path: Union[str, Path]) -> InputDetectionResult:
        """
        Comprehensive input type detection
        
        Args:
            file_path: Path to document file
            
        Returns:
            InputDetectionResult with detailed analysis
            
        Raises:
            DocumentInvalidException: If file is invalid or unsupported
        """
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                raise DocumentInvalidException(
                    f"File not found: {file_path}",
                    context={"file_path": str(file_path)}
                )
            
            self.logger.info(f"Detecting input type for: {file_path.name}")
            
            # Basic file analysis
            file_size_kb = file_path.stat().st_size // 1024
            file_ext = file_path.suffix.lower()
            
            # MIME type detection
            mime_type = self._detect_mime_type(file_path)
            self.logger.debug(f"MIME type: {mime_type}")
            
            # Route to specific detector
            if mime_type.startswith('application/pdf') or file_ext == '.pdf':
                return self._detect_pdf_type(file_path, file_size_kb)
            elif mime_type.startswith('image/'):
                return self._detect_image_type(file_path, file_size_kb, mime_type)
            else:
                # Try to detect by file signature
                return self._detect_by_signature(file_path, file_size_kb)
                
        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise DocumentInvalidException(
                f"Input type detection failed: {str(e)}",
                context={"file_path": str(file_path), "error": str(e)}
            )
    
    def _detect_mime_type(self, file_path: Path) -> str:
        """Detect MIME type using python-magic"""
        try:
            return magic.from_file(str(file_path), mime=True)
        except Exception as e:
            self.logger.warning(f"MIME detection failed: {e}")
            # Fallback to extension-based detection
            ext_mime_map = {
                '.pdf': 'application/pdf',
                '.png': 'image/png', 
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.tiff': 'image/tiff',
                '.tif': 'image/tiff'
            }
            return ext_mime_map.get(file_path.suffix.lower(), 'application/octet-stream')
    
    def _detect_pdf_type(self, file_path: Path, file_size_kb: int) -> InputDetectionResult:
        """Detect PDF type - born digital vs scanned vs fax"""
        try:
            doc = fitz.open(str(file_path))
            page_count = doc.page_count
            
            # Analyze first few pages for classification
            analysis_pages = min(3, page_count)
            text_ratios = []
            image_counts = []
            
            metadata = doc.metadata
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
                
                # Calculate text-to-page ratio
                page_area = page.rect.width * page.rect.height
                text_blocks = page.get_text("dict")["blocks"]
                text_area = sum(
                    block.get("bbox", [0,0,0,0])[2] * block.get("bbox", [0,0,0,0])[3] 
                    for block in text_blocks if block.get("type") == 0
                )
                
                text_ratio = text_area / page_area if page_area > 0 else 0
                text_ratios.append(text_ratio)
            
            doc.close()
            
            # Classification logic
            avg_text_ratio = sum(text_ratios) / len(text_ratios) if text_ratios else 0
            avg_images_per_page = sum(image_counts) / len(image_counts) if image_counts else 0
            
            analysis_notes = []
            
            # Born digital classification
            if (avg_text_ratio > self.born_digital_text_ratio and 
                has_text_layer and avg_images_per_page < 2):
                format_type = InputFormat.BORN_DIGITAL_PDF
                origin = DocumentOrigin.DIGITAL_NATIVE
                confidence = 0.9
                analysis_notes.append("High text-to-image ratio indicates born digital")
                
            # Fax classification
            elif self._is_fax_pdf(file_path, metadata, avg_images_per_page):
                format_type = InputFormat.FAX_PDF
                origin = DocumentOrigin.FAX_TRANSMISSION
                confidence = 0.8
                analysis_notes.append("Fax characteristics detected")
                
            # Scanned classification  
            else:
                format_type = InputFormat.SCANNED_PDF
                origin = DocumentOrigin.SCANNED_DOCUMENT
                confidence = 0.7
                analysis_notes.append("Image-heavy content suggests scanned document")
            
            return InputDetectionResult(
                format=format_type,
                origin=origin,
                dpi=self._extract_pdf_dpi(file_path),
                color_mode="RGB",  # Default for PDF
                page_count=page_count,
                file_size_kb=file_size_kb,
                has_text_layer=has_text_layer,
                is_searchable=has_text_layer and total_text_length > 100,
                compression=self._detect_pdf_compression(file_path),
                metadata=metadata or {},
                confidence=confidence,
                analysis_notes=analysis_notes
            )
            
        except Exception as e:
            raise DocumentInvalidException(
                f"PDF analysis failed: {str(e)}",
                context={"file_path": str(file_path)}
            )
    
    def _detect_image_type(self, file_path: Path, file_size_kb: int, 
                          mime_type: str) -> InputDetectionResult:
        """Detect image type and characteristics"""
        try:
            with Image.open(file_path) as img:
                # Basic image properties
                width, height = img.size
                color_mode = img.mode
                
                # DPI detection
                dpi = self._extract_image_dpi(img)
                
                # EXIF analysis for origin detection
                exif_data = self._extract_exif_data(img)
                
                # Multi-page TIFF detection
                page_count = 1
                if hasattr(img, 'n_frames'):
                    page_count = img.n_frames
                
                # Format classification
                format_type = self._classify_image_format(
                    file_path, mime_type, dpi, exif_data, page_count
                )
                
                # Origin classification
                origin = self._classify_image_origin(exif_data, dpi, width, height)
                
                analysis_notes = []
                confidence = 0.8
                
                # Add analysis insights
                if dpi and dpi <= self.fax_dpi_threshold:
                    analysis_notes.append(f"Low DPI ({dpi}) suggests fax transmission")
                
                if exif_data and any(
                    indicator in str(exif_data).lower() 
                    for indicator in self.photo_exif_indicators
                ):
                    analysis_notes.append("EXIF data indicates camera/phone capture")
                
                if page_count > 1:
                    analysis_notes.append(f"Multi-page document ({page_count} pages)")
                
                return InputDetectionResult(
                    format=format_type,
                    origin=origin,
                    dpi=dpi,
                    color_mode=color_mode,
                    page_count=page_count,
                    file_size_kb=file_size_kb,
                    has_text_layer=False,
                    is_searchable=False,
                    compression=self._detect_image_compression(img),
                    metadata=exif_data or {},
                    confidence=confidence,
                    analysis_notes=analysis_notes
                )
                
        except Exception as e:
            raise DocumentInvalidException(
                f"Image analysis failed: {str(e)}",
                context={"file_path": str(file_path)}
            )
    
    def _detect_by_signature(self, file_path: Path, file_size_kb: int) -> InputDetectionResult:
        """Detect file type by binary signature when MIME detection fails"""
        try:
            with open(file_path, 'rb') as f:
                signature = f.read(32)  # Read first 32 bytes
            
            # Check against known signatures
            if signature.startswith(self.magic_patterns['pdf']):
                return self._detect_pdf_type(file_path, file_size_kb)
                
            elif signature.startswith(self.magic_patterns['jpeg']):
                return self._detect_image_type(file_path, file_size_kb, 'image/jpeg')
                
            elif signature.startswith(self.magic_patterns['png']):
                return self._detect_image_type(file_path, file_size_kb, 'image/png')
                
            elif any(signature.startswith(sig) for sig in self.magic_patterns['tiff']):
                return self._detect_image_type(file_path, file_size_kb, 'image/tiff')
            
            # Unknown format
            return InputDetectionResult(
                format=InputFormat.UNKNOWN,
                origin=DocumentOrigin.UNKNOWN,
                dpi=None,
                color_mode="unknown",
                page_count=1,
                file_size_kb=file_size_kb,
                has_text_layer=False,
                is_searchable=False,
                compression=None,
                metadata={},
                confidence=0.1,
                analysis_notes=["Unknown file format - signature analysis failed"]
            )
            
        except Exception as e:
            raise DocumentInvalidException(
                f"File signature analysis failed: {str(e)}",
                context={"file_path": str(file_path)}
            )
    
    def _is_fax_pdf(self, file_path: Path, metadata: Dict, 
                   avg_images_per_page: float) -> bool:
        """Determine if PDF is from fax transmission"""
        # Check metadata for fax indicators
        if metadata:
            producer = metadata.get('producer', '').lower()
            creator = metadata.get('creator', '').lower()
            title = metadata.get('title', '').lower()
            
            fax_keywords = ['fax', 'facsimile', 'transmission', 'hylafax', 'efax']
            if any(keyword in producer or keyword in creator or keyword in title 
                   for keyword in fax_keywords):
                return True
        
        # Check for typical fax characteristics
        # Fax documents typically have one large image per page
        if avg_images_per_page >= 0.8:  # At least one image per page
            # Additional fax detection could be added here
            # (e.g., DPI analysis, compression patterns)
            return True
            
        return False
    
    def _extract_pdf_dpi(self, file_path: Path) -> Optional[int]:
        """Extract DPI from PDF images"""
        try:
            doc = fitz.open(str(file_path))
            if doc.page_count > 0:
                page = doc[0]
                image_list = page.get_images()
                if image_list:
                    # Get first image DPI
                    xref = image_list[0][0]
                    img_dict = doc.extract_image(xref)
                    img_data = img_dict["image"]
                    
                    # Try to extract DPI from image
                    with Image.open(io.BytesIO(img_data)) as img:
                        dpi = self._extract_image_dpi(img)
                        doc.close()
                        return dpi
            doc.close()
            return None
        except Exception:
            return None
    
    def _extract_image_dpi(self, img: Image.Image) -> Optional[int]:
        """Extract DPI from image object"""
        try:
            # Try info dict first
            if hasattr(img, 'info') and 'dpi' in img.info:
                dpi = img.info['dpi']
                if isinstance(dpi, (tuple, list)):
                    return int(dpi[0])  # Use X DPI
                return int(dpi)
            
            # Try EXIF data
            if hasattr(img, '_getexif'):
                exif = img._getexif()
                if exif:
                    for tag_id, value in exif.items():
                        tag = ExifTags.TAGS.get(tag_id, tag_id)
                        if tag == 'XResolution' and isinstance(value, (tuple, list)):
                            return int(value[0] / value[1])
            
            return None
            
        except Exception:
            return None
    
    def _extract_exif_data(self, img: Image.Image) -> Dict:
        """Extract EXIF metadata from image"""
        try:
            exif_dict = {}
            if hasattr(img, '_getexif'):
                exif = img._getexif()
                if exif:
                    for tag_id, value in exif.items():
                        tag = ExifTags.TAGS.get(tag_id, tag_id)
                        exif_dict[tag] = value
            return exif_dict
        except Exception:
            return {}
    
    def _classify_image_format(self, file_path: Path, mime_type: str, 
                              dpi: Optional[int], exif_data: Dict, 
                              page_count: int) -> InputFormat:
        """Classify specific image format type"""
        file_ext = file_path.suffix.lower()
        
        # TIFF classification
        if 'tiff' in mime_type or file_ext in ['.tiff', '.tif']:
            if page_count > 1:
                return InputFormat.MULTIPAGE_TIFF
            elif dpi and dpi <= self.fax_dpi_threshold:
                return InputFormat.FAX_TIFF
            else:
                return InputFormat.IMAGE_TIFF
        
        # JPEG classification
        elif 'jpeg' in mime_type or file_ext in ['.jpg', '.jpeg']:
            if exif_data and any(
                indicator in str(exif_data).lower() 
                for indicator in self.photo_exif_indicators
            ):
                return InputFormat.CAMERA_PHONE
            else:
                return InputFormat.IMAGE_JPG
        
        # PNG classification
        elif 'png' in mime_type or file_ext == '.png':
            return InputFormat.IMAGE_PNG
            
        return InputFormat.UNKNOWN
    
    def _classify_image_origin(self, exif_data: Dict, dpi: Optional[int], 
                              width: int, height: int) -> DocumentOrigin:
        """Classify document origin from image characteristics"""
        
        # Check EXIF for camera/phone indicators
        if exif_data:
            exif_str = str(exif_data).lower()
            if any(indicator in exif_str for indicator in self.photo_exif_indicators):
                return DocumentOrigin.PHOTOGRAPHED
        
        # Check for fax characteristics
        if dpi and dpi <= self.fax_dpi_threshold:
            return DocumentOrigin.FAX_TRANSMISSION
        
        # Check aspect ratio for typical document vs photo
        aspect_ratio = width / height if height > 0 else 1
        if 0.7 <= aspect_ratio <= 1.4:  # Typical document ratios
            return DocumentOrigin.SCANNED_DOCUMENT
        
        return DocumentOrigin.UNKNOWN
    
    def _detect_pdf_compression(self, file_path: Path) -> Optional[str]:
        """Detect PDF compression type"""
        try:
            doc = fitz.open(str(file_path))
            if doc.page_count > 0:
                page = doc[0]
                image_list = page.get_images()
                if image_list:
                    xref = image_list[0][0]
                    img_dict = doc.extract_image(xref)
                    compression = img_dict.get("ext", "unknown")
                    doc.close()
                    return compression
            doc.close()
            return None
        except Exception:
            return None
    
    def _detect_image_compression(self, img: Image.Image) -> Optional[str]:
        """Detect image compression type"""
        try:
            return img.format
        except Exception:
            return None


def create_input_detector() -> InputTypeDetector:
    """Factory function to create input type detector"""
    return InputTypeDetector()