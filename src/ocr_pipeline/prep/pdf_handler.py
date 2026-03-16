"""PDF type detection, digital text extraction, page rendering."""
import logging
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

try:
    import fitz

    FITZ_AVAILABLE = True
except ImportError:
    fitz = None
    FITZ_AVAILABLE = False

logger = logging.getLogger(__name__)


def detect_pdf_type(
    pdf_bytes: bytes, min_digital_words: int = 50, sample_pages: int = 3,
    born_digital_ratio: float = 0.8, scanned_ratio: float = 0.2
) -> dict:
    """Detect born_digital/scanned/hybrid. Thresholds from config."""
    if not FITZ_AVAILABLE:
        raise RuntimeError("PyMuPDF (fitz) is required but not installed")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        total_pages = len(doc)
        digital_pages = 0
        for i, page in enumerate(doc):
            text = page.get_text().strip()
            if len(text.split()) >= min_digital_words:
                digital_pages += 1
            if i >= sample_pages - 1:
                break
        sampled = min(total_pages, sample_pages)
        ratio = digital_pages / sampled if sampled > 0 else 0
        if ratio > born_digital_ratio:
            pdf_type = "born_digital"
        elif ratio < scanned_ratio:
            pdf_type = "scanned"
        else:
            pdf_type = "hybrid"
    return {"type": pdf_type, "page_count": total_pages, "digital_ratio": ratio}


def extract_digital_text(
    pdf_bytes: bytes, min_words: int = 50
) -> dict[int, str]:
    """Extract text from born-digital pages. min_words from config."""
    if not FITZ_AVAILABLE:
        raise RuntimeError("PyMuPDF (fitz) is required but not installed")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        pages = {}
        for i in range(len(doc)):
            text = doc[i].get_text().strip()
            if len(text.split()) >= min_words:
                pages[i] = text
    return pages


def render_pages(
    pdf_bytes: bytes, dpi: int = 300, page_indices: list[int] = None
) -> list[np.ndarray]:
    """Render PDF pages to images at given DPI. DPI from config."""
    if not FITZ_AVAILABLE:
        raise RuntimeError("PyMuPDF (fitz) is required but not installed")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        images = []
        indices = page_indices if page_indices is not None else range(len(doc))
        for i in indices:
            page = doc[i]
            pix = page.get_pixmap(dpi=dpi)
            img_data = pix.tobytes("ppm")
            pil_image = Image.open(BytesIO(img_data))
            img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            images.append(img)
    return images
