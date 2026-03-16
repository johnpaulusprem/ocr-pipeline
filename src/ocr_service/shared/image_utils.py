"""
Shared Image Utilities for Healthcare OCR System
=================================================

Common image loading, conversion, and preprocessing functions.
Consolidates duplicate image handling code from across the codebase.

Functions:
- load_image(): Universal image loader (from file/path/array/PIL)
- convert_image(): Format conversion utilities
- validate_image(): Image validation
- prepare_image_for_ocr(): Standard OCR preprocessing

Usage:
    from ocr_service.shared.image_utils import load_image

    # Load from any source
    img = load_image("path/to/image.jpg")
    img = load_image(numpy_array)
    img = load_image(pil_image)
"""

import logging
import numpy as np
from pathlib import Path
from typing import Union, Tuple, Optional
from PIL import Image
import cv2

logger = logging.getLogger(__name__)


class ImageLoadError(Exception):
    """Exception raised when image loading fails"""
    pass


class ImageConversionError(Exception):
    """Exception raised when image conversion fails"""
    pass


def load_image(
    image: Union[str, Path, np.ndarray, Image.Image],
    mode: Optional[str] = None
) -> Image.Image:
    """
    Universal image loader - consolidates duplicate _load_image() implementations.

    This function replaces 8+ duplicate implementations scattered across:
    - module/geometry_processor.py
    - module/ingestion/dpi_normalizer.py
    - module/document_profiler/master_profiler.py
    - and 5+ more files

    Args:
        image: Input image in any supported format:
               - str/Path: File path to image
               - np.ndarray: NumPy array (OpenCV format)
               - Image.Image: PIL Image object
        mode: Optional PIL mode to convert to (e.g., 'RGB', 'L', 'RGBA')

    Returns:
        PIL.Image.Image object

    Raises:
        ImageLoadError: If image cannot be loaded or type is unsupported

    Examples:
        >>> # Load from file path
        >>> img = load_image("document.jpg")

        >>> # Load from numpy array
        >>> img = load_image(cv2.imread("document.jpg"))

        >>> # Pass through PIL image
        >>> img = load_image(existing_pil_image)

        >>> # Load and convert to grayscale
        >>> img = load_image("document.jpg", mode='L')
    """
    try:
        # Load from file path
        if isinstance(image, (str, Path)):
            pil_image = Image.open(image)

        # Convert from numpy array
        elif isinstance(image, np.ndarray):
            # Handle different numpy array formats
            if image.ndim == 2:
                # Grayscale
                pil_image = Image.fromarray(image)
            elif image.ndim == 3:
                # Color - check channel order
                if image.shape[2] == 3:
                    # Assume BGR (OpenCV format), convert to RGB
                    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                elif image.shape[2] == 4:
                    # BGRA, convert to RGBA
                    pil_image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA))
                else:
                    raise ImageLoadError(f"Unsupported array shape: {image.shape}")
            else:
                raise ImageLoadError(f"Unsupported array dimensions: {image.ndim}")

        # Already PIL Image
        elif isinstance(image, Image.Image):
            pil_image = image

        else:
            raise ImageLoadError(
                f"Unsupported image type: {type(image)}. "
                f"Expected str, Path, np.ndarray, or PIL.Image.Image"
            )

        # Convert to specified mode if requested
        if mode and pil_image.mode != mode:
            pil_image = pil_image.convert(mode)

        return pil_image

    except Exception as e:
        if isinstance(e, ImageLoadError):
            raise
        raise ImageLoadError(f"Failed to load image: {str(e)}") from e


def image_to_numpy(image: Union[str, Path, Image.Image, np.ndarray]) -> np.ndarray:
    """
    Convert image to NumPy array (OpenCV format).

    Args:
        image: Input image (any supported format)

    Returns:
        np.ndarray in BGR format (OpenCV standard)

    Examples:
        >>> arr = image_to_numpy("document.jpg")
        >>> arr = image_to_numpy(pil_image)
    """
    if isinstance(image, np.ndarray):
        return image

    pil_image = load_image(image)

    # Convert PIL to numpy
    if pil_image.mode == 'RGB':
        # Convert RGB to BGR for OpenCV
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    elif pil_image.mode == 'RGBA':
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGBA2BGRA)
    elif pil_image.mode == 'L':
        return np.array(pil_image)
    else:
        # Convert to RGB first, then to BGR
        return cv2.cvtColor(np.array(pil_image.convert('RGB')), cv2.COLOR_RGB2BGR)


def validate_image(image: Union[str, Path, np.ndarray, Image.Image]) -> Tuple[bool, str]:
    """
    Validate if image is suitable for OCR processing.

    Args:
        image: Input image

    Returns:
        Tuple of (is_valid, message)
        - is_valid: True if image passes validation
        - message: Description of validation result

    Examples:
        >>> is_valid, msg = validate_image("document.jpg")
        >>> if not is_valid:
        >>>     print(f"Invalid image: {msg}")
    """
    try:
        pil_image = load_image(image)

        # Check dimensions
        width, height = pil_image.size

        if width < 100 or height < 100:
            return False, f"Image too small: {width}x{height} (minimum 100x100)"

        if width > 10000 or height > 10000:
            return False, f"Image too large: {width}x{height} (maximum 10000x10000)"

        # Check if image is not completely blank
        img_array = np.array(pil_image)
        if img_array.std() < 1:
            return False, "Image appears to be blank (no content detected)"

        return True, f"Image valid: {width}x{height}, mode={pil_image.mode}"

    except Exception as e:
        return False, f"Image validation failed: {str(e)}"


def prepare_image_for_ocr(
    image: Union[str, Path, np.ndarray, Image.Image],
    target_dpi: int = 300,
    grayscale: bool = True
) -> Image.Image:
    """
    Prepare image for OCR processing with standard preprocessing.

    Args:
        image: Input image
        target_dpi: Target DPI for OCR (default: 300)
        grayscale: Convert to grayscale (default: True)

    Returns:
        Preprocessed PIL Image ready for OCR

    Examples:
        >>> img = prepare_image_for_ocr("scan.jpg")
        >>> # Ready for Tesseract/EasyOCR/etc
    """
    pil_image = load_image(image)

    # Convert to grayscale if requested
    if grayscale and pil_image.mode != 'L':
        pil_image = pil_image.convert('L')

    # Ensure image is in RGB/L mode (remove alpha channel)
    if pil_image.mode == 'RGBA':
        # Create white background
        background = Image.new('RGB', pil_image.size, (255, 255, 255))
        background.paste(pil_image, mask=pil_image.split()[3])  # Use alpha as mask
        pil_image = background

    return pil_image


def get_image_info(image: Union[str, Path, np.ndarray, Image.Image]) -> dict:
    """
    Get comprehensive information about an image.

    Args:
        image: Input image

    Returns:
        Dictionary with image properties

    Examples:
        >>> info = get_image_info("document.jpg")
        >>> print(f"Size: {info['width']}x{info['height']}")
    """
    pil_image = load_image(image)

    return {
        'width': pil_image.size[0],
        'height': pil_image.size[1],
        'mode': pil_image.mode,
        'format': pil_image.format,
        'aspect_ratio': pil_image.size[0] / pil_image.size[1],
        'is_landscape': pil_image.size[0] > pil_image.size[1],
        'megapixels': (pil_image.size[0] * pil_image.size[1]) / 1_000_000
    }


# Export public API
__all__ = [
    'load_image',
    'image_to_numpy',
    'validate_image',
    'prepare_image_for_ocr',
    'get_image_info',
    'ImageLoadError',
    'ImageConversionError',
]
