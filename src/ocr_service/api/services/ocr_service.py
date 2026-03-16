"""
OCR Service API - Extract text from PDFs and images
Port: 8010
Base Path: /api/smart-ai/ocr

OCR Engines:
- Surya (primary, best quality open-source)
- Tesseract (fast, reliable)
- Local VLM (final fallback, pluggable local model)
"""

import base64
import logging
from pathlib import Path
from typing import Optional
from io import BytesIO

from fastapi import APIRouter, File, UploadFile, HTTPException, Form, Query
from pydantic import BaseModel
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Import OCR components
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False

# PyMuPDF - only for PDF to image conversion (not text extraction)
try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False

# Surya OCR (0.17+ API)
try:
    from surya.foundation import FoundationPredictor
    from surya.recognition import RecognitionPredictor
    from surya.detection import DetectionPredictor
    from surya.layout import LayoutPredictor
    SURYA_AVAILABLE = True
    _surya_models = None
except ImportError:
    SURYA_AVAILABLE = False
    _surya_models = None

# Local VLM adapter (pluggable final fallback)
try:
    from ocr_service.core.engines.local_vlm import get_adapter
    from ocr_service.core.config.pipeline_config import PipelineConfig
    _local_vlm_config = PipelineConfig.from_env().engines.local_vlm
    LOCAL_VLM_AVAILABLE = _local_vlm_config.enabled
except Exception:
    LOCAL_VLM_AVAILABLE = False
    _local_vlm_config = None

_local_vlm_adapter = None

try:
    from ocr_service.core.image_quality_analyzer import ImageQualityAnalyzer
    from ocr_service.core.image_preprocessor_advanced import AdvancedImagePreprocessor
    PREPROCESSOR_AVAILABLE = True
    _preprocessor = AdvancedImagePreprocessor()  # Singleton - reused across calls
except ImportError:
    PREPROCESSOR_AVAILABLE = False
    _preprocessor = None

from PIL import Image


# Pydantic models
class Base64Request(BaseModel):
    base64: str
    filename: Optional[str] = "document.pdf"
    engine: Optional[str] = "auto"  # auto, surya, tesseract, local_vlm


class OCRResponse(BaseModel):
    success: bool
    extractedText: str
    wordCount: int
    confidence: float
    filename: str
    processingTime: float
    engine: str
    pageCount: int = 1
    message: str


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    surya_available: bool
    tesseract_available: bool
    local_vlm_available: bool
    pdf_support: bool
    preprocessor_available: bool


class ServiceInfoResponse(BaseModel):
    service: str
    version: str
    description: str
    available_engines: list
    endpoints: list


router = APIRouter()


def _resolve_device(device_str: str) -> tuple:
    """Resolve device string to (device, dtype) for torch."""
    import torch
    if device_str == "auto":
        if torch.cuda.is_available():
            return "cuda", torch.bfloat16
        elif torch.backends.mps.is_available():
            return "mps", torch.float32
        else:
            return "cpu", torch.float32
    dtype = torch.float32 if device_str in ("mps", "cpu") else torch.bfloat16
    return device_str, dtype


def get_surya_models():
    """Lazy initialization of Surya OCR models (0.17+ API)"""
    global _surya_models
    if _surya_models is None and SURYA_AVAILABLE:
        try:
            foundation = FoundationPredictor()
            recognition = RecognitionPredictor(foundation)
            detection = DetectionPredictor()
            _surya_models = {
                'recognition': recognition,
                'detection': detection,
            }
        except Exception:
            return None
    return _surya_models


def get_local_vlm_adapter():
    """Lazy initialization of local VLM adapter from config."""
    global _local_vlm_adapter
    if _local_vlm_adapter is None and LOCAL_VLM_AVAILABLE and _local_vlm_config is not None:
        try:
            import ocr_service.core.engines.local_vlm.lightonocr_adapter  # noqa: F401
            adapter_cls = get_adapter(_local_vlm_config.adapter)
            _local_vlm_adapter = adapter_cls(
                model_name=_local_vlm_config.model,
                max_tokens=_local_vlm_config.max_tokens,
            )
        except Exception as e:
            logger.warning(f"Failed to initialize local VLM adapter: {e}")
            return None
    return _local_vlm_adapter


def perform_ocr_tesseract(image: np.ndarray) -> tuple:
    """Perform OCR using Tesseract"""
    if not TESSERACT_AVAILABLE:
        return "", 0

    try:
        # Convert to grayscale for better OCR
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # Apply threshold for better text recognition
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

        text = pytesseract.image_to_string(gray)

        try:
            data = pytesseract.image_to_data(gray, output_type=pytesseract.Output.DICT)
            confidences = [int(c) for c in data['conf'] if str(c).lstrip('-').isdigit() and int(c) >= 0]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 50
        except Exception:
            avg_confidence = 50

        return text, avg_confidence
    except Exception as e:
        return "", 0


def perform_ocr_surya(image: np.ndarray) -> tuple:
    """Perform OCR using Surya (0.17+ API)"""
    if not SURYA_AVAILABLE:
        return perform_ocr_tesseract(image)

    try:
        models = get_surya_models()
        if models is None:
            return perform_ocr_tesseract(image)

        from PIL import Image as PILImage
        if len(image.shape) == 3:
            pil_image = PILImage.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        else:
            pil_image = PILImage.fromarray(image)

        results = models['recognition'](
            [pil_image],
            det_predictor=models['detection'],
        )

        if not results or not results[0].text_lines:
            return "", 0

        texts = []
        confidences = []
        for line in results[0].text_lines:
            texts.append(line.text)
            confidences.append(line.confidence * 100)

        full_text = '\n'.join(texts)
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0
        return full_text, avg_confidence
    except Exception as e:
        return perform_ocr_tesseract(image)


def perform_ocr_local_vlm(image: np.ndarray) -> tuple:
    """Perform OCR using the local VLM adapter (final fallback)."""
    adapter = _local_vlm_adapter
    if adapter is None:
        adapter = get_local_vlm_adapter()
    if adapter is None:
        return "", 0

    try:
        if not adapter.is_loaded():
            device_str = _local_vlm_config.device if _local_vlm_config else "auto"
            device, dtype = _resolve_device(device_str)
            adapter.load_model(device, dtype)

        return adapter.recognize_page(image)
    except Exception as e:
        logger.warning(f"Local VLM OCR failed: {e}")
        return "", 0


def is_ocr_result_poor(text: str, confidence: float) -> bool:
    """
    Check if OCR result is poor and needs fallback.

    Returns True if:
    - Confidence is below 60%
    - Very few words extracted (< 10)
    - Text is mostly garbage characters
    """
    if confidence < 60:
        return True

    word_count = len(text.split())
    if word_count < 10:
        return True

    # Check for garbage text (high ratio of non-alphanumeric)
    if text:
        alphanumeric = sum(c.isalnum() or c.isspace() for c in text)
        ratio = alphanumeric / len(text)
        if ratio < 0.7:  # Less than 70% readable characters
            return True

    return False


def perform_ocr(image: np.ndarray, engine: str = "auto") -> tuple:
    """
    Perform OCR with cascading fallback approach.

    Flow:
    1. Try Surya first (best quality open-source OCR)
    2. If Surya struggles -> Try Tesseract (fast, reliable)
    3. If Tesseract struggles -> Try Local VLM (pluggable local model)
    4. Return the best result

    Args:
        image: Input image
        engine: "auto", "surya", "tesseract", or "local_vlm"

    Returns:
        tuple: (text, confidence, engine_used)
    """
    # If specific engine requested, use it directly
    if engine == "surya":
        if SURYA_AVAILABLE:
            text, confidence = perform_ocr_surya(image)
            return text, confidence, "surya"
        else:
            text, confidence = perform_ocr_tesseract(image)
            return text, confidence, "tesseract"

    if engine == "tesseract":
        text, confidence = perform_ocr_tesseract(image)
        return text, confidence, "tesseract"

    if engine == "local_vlm":
        if LOCAL_VLM_AVAILABLE:
            text, confidence = perform_ocr_local_vlm(image)
            return text, confidence, "local_vlm"
        else:
            text, confidence = perform_ocr_tesseract(image)
            return text, confidence, "tesseract"

    # AUTO MODE: Cascading fallback approach
    # Step 1: Try Surya first (best quality)
    best_text, best_conf = "", 0

    if SURYA_AVAILABLE:
        text_surya, conf_surya = perform_ocr_surya(image)
        if not is_ocr_result_poor(text_surya, conf_surya):
            return text_surya, conf_surya, "surya"
        best_text, best_conf = text_surya, conf_surya

    # Step 2: Try Tesseract (fast, reliable)
    text_tesseract, conf_tesseract = perform_ocr_tesseract(image)

    if not is_ocr_result_poor(text_tesseract, conf_tesseract):
        return text_tesseract, conf_tesseract, "tesseract"

    # Keep better result
    if conf_tesseract > best_conf:
        best_text, best_conf = text_tesseract, conf_tesseract

    # Step 3: Try Local VLM as last resort
    if LOCAL_VLM_AVAILABLE:
        text_vlm, conf_vlm = perform_ocr_local_vlm(image)

        if text_vlm and (conf_vlm > best_conf or is_ocr_result_poor(best_text, best_conf)):
            return text_vlm, conf_vlm, "local_vlm"

    # Return best result we have (even if poor)
    engine_name = "surya" if SURYA_AVAILABLE and best_conf > conf_tesseract else "tesseract"
    return best_text, best_conf, engine_name


def pdf_to_images(pdf_bytes: bytes) -> list:
    """
    Convert PDF to list of images using PyMuPDF.
    Only converts to images - NO text extraction.
    """
    if not PYMUPDF_AVAILABLE:
        raise HTTPException(
            status_code=500,
            detail="PDF support not available (PyMuPDF not installed). Please upload images instead."
        )

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        page_count = len(doc)
        images = []

        for page_num in range(page_count):
            page = doc[page_num]
            # Higher DPI for better OCR accuracy
            pix = page.get_pixmap(dpi=300)
            img_data = pix.tobytes("ppm")

            pil_image = Image.open(BytesIO(img_data))
            img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            images.append(img)

        doc.close()
        return images

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF conversion failed: {str(e)}")


def process_pdf(pdf_bytes: bytes, engine: str = "auto") -> tuple:
    """
    Process PDF by converting to images and performing OCR.

    Returns:
        tuple: (text, confidence, engine_used, page_count)
    """
    # Convert PDF to images
    images = pdf_to_images(pdf_bytes)
    page_count = len(images)

    if page_count == 0:
        raise HTTPException(status_code=400, detail="PDF has no pages")

    # Perform OCR on each page
    all_texts = []
    all_confidences = []
    engines_used = []

    for i, image in enumerate(images):
        # Preprocess image if available
        if PREPROCESSOR_AVAILABLE and _preprocessor is not None:
            try:
                image = _preprocessor.deskew(image)
                image = _preprocessor.enhance_contrast(image)
                image = _preprocessor.denoise(image)
            except Exception:
                pass

        # Perform OCR
        text, confidence, engine_used = perform_ocr(image, engine)

        page_text = f"--- Page {i + 1} of {page_count} ---\n{text}"
        all_texts.append(page_text)
        all_confidences.append(confidence)
        engines_used.append(engine_used)

    # Combine results
    full_text = "\n\n".join(all_texts)
    avg_confidence = sum(all_confidences) / len(all_confidences) if all_confidences else 0

    # Most common engine used
    primary_engine = max(set(engines_used), key=engines_used.count) if engines_used else "tesseract"

    return full_text, avg_confidence, primary_engine, page_count


def process_image(image_bytes: bytes, engine: str = "auto") -> tuple:
    """
    Process image bytes and perform OCR.

    Returns:
        tuple: (text, confidence, engine_used)
    """
    # Decode image
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Failed to decode image")

    # Preprocess if available
    if PREPROCESSOR_AVAILABLE:
        try:
            preprocessor = AdvancedImagePreprocessor()
            image = preprocessor.deskew(image)
            image = preprocessor.enhance_contrast(image)
            image = preprocessor.denoise(image)
        except:
            pass

    # Perform OCR
    text, confidence, engine_used = perform_ocr(image, engine)
    return text, confidence, engine_used


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check OCR service health with detailed status"""
    return HealthResponse(
        status="healthy",
        service="OCR Service",
        version="2.0.0",
        surya_available=SURYA_AVAILABLE,
        tesseract_available=TESSERACT_AVAILABLE,
        local_vlm_available=LOCAL_VLM_AVAILABLE,
        pdf_support=PYMUPDF_AVAILABLE,
        preprocessor_available=PREPROCESSOR_AVAILABLE
    )


@router.get("/", response_model=ServiceInfoResponse)
async def service_info():
    """Get OCR service information and available endpoints"""
    available_engines = []
    if SURYA_AVAILABLE:
        available_engines.append("surya")
    if TESSERACT_AVAILABLE:
        available_engines.append("tesseract")
    if LOCAL_VLM_AVAILABLE:
        available_engines.append("local_vlm")

    return ServiceInfoResponse(
        service="OCR Service",
        version="2.0.0",
        description="Extract text from PDFs and images using Surya, Tesseract, and Local VLM",
        available_engines=available_engines,
        endpoints=[
            {"method": "GET", "path": "/health", "description": "Health check"},
            {"method": "GET", "path": "/", "description": "Service info"},
            {"method": "POST", "path": "/read", "description": "Extract text from file (multipart)"},
            {"method": "POST", "path": "/read-base64", "description": "Extract text from base64 content"}
        ]
    )


@router.post("/read", response_model=OCRResponse)
async def ocr_read(
    file: UploadFile = File(...),
    engine: str = Query("auto", description="OCR engine: auto, surya, tesseract, local_vlm")
):
    """
    Extract text from a PDF or image file using OCR.

    **OCR Engines:**
    - `auto`: Automatically select best engine based on document analysis
    - `surya`: Use Surya OCR (best quality open-source)
    - `tesseract`: Use Tesseract OCR (fast, good for clean text)
    - `local_vlm`: Use local VLM (pluggable local model, final fallback)
    """
    import time
    start_time = time.time()

    filename = file.filename
    content = await file.read()

    # Determine file type
    file_ext = Path(filename).suffix.lower()

    try:
        if file_ext == '.pdf':
            text, confidence, engine_used, page_count = process_pdf(content, engine)
        elif file_ext in ['.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.webp']:
            text, confidence, engine_used = process_image(content, engine)
            page_count = 1
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_ext}")

        processing_time = time.time() - start_time
        word_count = len(text.split())

        return OCRResponse(
            success=True,
            extractedText=text,
            wordCount=word_count,
            confidence=round(confidence, 2),
            filename=filename,
            processingTime=round(processing_time, 3),
            engine=engine_used,
            pageCount=page_count,
            message=f"Successfully extracted {word_count} words from {page_count} page(s) using {engine_used}"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")


@router.post("/read-base64", response_model=OCRResponse)
async def ocr_read_base64(request: Base64Request):
    """
    Extract text using base64-encoded content.

    **Request Body:**
    - `base64`: Base64-encoded file content
    - `filename`: Original filename (to determine file type)
    - `engine`: OCR engine (auto, surya, tesseract, local_vlm)
    """
    import time
    start_time = time.time()

    try:
        content = base64.b64decode(request.base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 encoding: {str(e)}")

    file_ext = Path(request.filename).suffix.lower()
    engine = request.engine or "auto"

    try:
        if file_ext == '.pdf':
            text, confidence, engine_used, page_count = process_pdf(content, engine)
        elif file_ext in ['.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp', '.webp']:
            text, confidence, engine_used = process_image(content, engine)
            page_count = 1
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_ext}")

        processing_time = time.time() - start_time
        word_count = len(text.split())

        return OCRResponse(
            success=True,
            extractedText=text,
            wordCount=word_count,
            confidence=round(confidence, 2),
            filename=request.filename,
            processingTime=round(processing_time, 3),
            engine=engine_used,
            pageCount=page_count,
            message=f"Successfully extracted {word_count} words from {page_count} page(s) using {engine_used}"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"OCR processing failed: {str(e)}")
