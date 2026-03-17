"""Surya REST API engine — calls external Surya OCR/layout endpoints instead of local GPU.

Supports two API response formats:
1. Surya native: POST /ocr returns {result: {filename: [{text_lines: [...]}]}}
2. OpenAI-compatible VLM: POST /v1/chat/completions with base64 images

Configure via config/services.yaml OR environment variables (env takes precedence):

  services.yaml:
    surya_gpu:
      api_url: "http://surya-server:8004"
      api_ocr_path: "/ocr"
      api_layout_path: "/layout"
      api_timeout: 120
      api_mode: "surya"

  Environment variables:
    SURYA_API_URL          - Base URL (overrides config api_url)
    SURYA_API_OCR_PATH     - OCR endpoint path (default: /ocr)
    SURYA_API_LAYOUT_PATH  - Layout endpoint path (default: /layout)
    SURYA_API_TIMEOUT      - Request timeout in seconds (default: 120)
    SURYA_API_MODE         - "surya" or "openai" (default: surya)
"""
import base64
import io
import json
import logging
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

logger = logging.getLogger(__name__)


@dataclass
class OCRResult:
    text: str
    confidence: float
    processing_time: float = 0.0
    line_bboxes: list = field(default_factory=list)
    line_texts: list = field(default_factory=list)
    line_confidences: list = field(default_factory=list)


def _image_to_base64(image: np.ndarray) -> str:
    """Encode numpy BGR image as base64 PNG string."""
    _, encoded = cv2.imencode(".png", image)
    return base64.b64encode(encoded.tobytes()).decode("utf-8")


def _image_to_data_url(image: np.ndarray) -> str:
    """Encode numpy BGR image as a data URL."""
    return f"data:image/png;base64,{_image_to_base64(image)}"


def _parse_surya_ocr_response(result: dict) -> list[OCRResult]:
    """Parse Surya native OCR response into OCRResult list.

    Surya response format:
    {
      "result": {
        "<filename>": [
          {
            "text_lines": [
              {"text": "...", "confidence": 0.88, "polygon": [[x,y], ...], "chars": [...]},
              ...
            ]
          }
        ]
      }
    }

    Extracts raw text by joining all text_lines, computes average confidence.
    """
    ocr_results = []

    # Handle top-level "result" key containing filename-keyed results
    data = result.get("result", result)

    if isinstance(data, dict):
        for filename, pages in data.items():
            if not isinstance(pages, list):
                continue
            for page in pages:
                text_lines = page.get("text_lines", [])
                if not text_lines:
                    ocr_results.append(OCRResult(text="", confidence=0.0))
                    continue

                lines_text = []
                lines_conf = []
                lines_bbox = []
                for line in text_lines:
                    lines_text.append(line.get("text", ""))
                    lines_conf.append(line.get("confidence", 0.0))
                    lines_bbox.append(line.get("polygon", []))

                full_text = "\n".join(lines_text)
                avg_confidence = sum(lines_conf) / len(lines_conf) if lines_conf else 0.0

                ocr_results.append(OCRResult(
                    text=full_text,
                    confidence=avg_confidence,
                    line_texts=lines_text,
                    line_confidences=lines_conf,
                    line_bboxes=lines_bbox,
                ))
    elif isinstance(data, list):
        # Flat list of page results
        for page in data:
            text_lines = page.get("text_lines", [])
            lines_text = [l.get("text", "") for l in text_lines]
            lines_conf = [l.get("confidence", 0.0) for l in text_lines]
            full_text = "\n".join(lines_text)
            avg_conf = sum(lines_conf) / len(lines_conf) if lines_conf else 0.0
            ocr_results.append(OCRResult(text=full_text, confidence=avg_conf,
                                         line_texts=lines_text, line_confidences=lines_conf))

    return ocr_results


def _parse_surya_layout_response(result: dict) -> list[dict]:
    """Parse Surya native layout response.

    Expected format (may vary by Surya version):
    {
      "result": {
        "<filename>": [
          {
            "bboxes": [
              {"label": "Text", "bbox": [x1,y1,x2,y2], "position": 0},
              ...
            ]
          }
        ]
      }
    }
    """
    layout_results = []
    data = result.get("result", result)

    if isinstance(data, dict):
        for filename, pages in data.items():
            if not isinstance(pages, list):
                continue
            for page in pages:
                bboxes = page.get("bboxes", page.get("regions", []))
                regions = []
                for i, box in enumerate(bboxes):
                    regions.append({
                        "label": box.get("label", "Text"),
                        "bbox": box.get("bbox", []),
                        "position": box.get("position", i),
                    })
                layout_results.append({"regions": regions})
    elif isinstance(data, list):
        for page in data:
            bboxes = page.get("bboxes", page.get("regions", []))
            regions = [{"label": b.get("label", "Text"), "bbox": b.get("bbox", []),
                        "position": b.get("position", i)} for i, b in enumerate(bboxes)]
            layout_results.append({"regions": regions})

    return layout_results


def _extract_text_from_openai_response(result: dict) -> str:
    """Extract text from OpenAI-compatible chat-completions response."""
    if isinstance(result, str):
        return result.strip()
    if not isinstance(result, dict):
        return str(result).strip()

    choices = result.get("choices")
    if isinstance(choices, list) and choices:
        msg = choices[0].get("message")
        if isinstance(msg, dict) and msg.get("content"):
            return str(msg["content"]).strip()
        if choices[0].get("text"):
            return str(choices[0]["text"]).strip()

    for key in ("text", "extracted_text", "output", "content", "result"):
        val = result.get(key)
        if isinstance(val, str):
            return val.strip()
    return ""


def _estimate_confidence(text: str) -> float:
    """Estimate confidence 0.0-1.0 from OCR text heuristic."""
    if not text:
        return 0.0
    word_count = len(text.split())
    if word_count < 5:
        return 0.20
    base = 0.88
    if word_count >= 50:
        base += 0.04
    elif word_count >= 30:
        base += 0.02
    elif word_count < 15:
        base -= 0.10
    return max(0.0, min(1.0, base))


class SuryaRESTEngine:
    """Drop-in replacement for SuryaBatchEngine that calls external REST APIs.

    Environment variables override config values:
      SURYA_API_URL, SURYA_API_OCR_PATH, SURYA_API_LAYOUT_PATH,
      SURYA_API_TIMEOUT, SURYA_API_MODE
    """

    def __init__(self, config: dict):
        self._api_url = os.environ.get("SURYA_API_URL", config.get("api_url", "")).rstrip("/")
        self._ocr_path = os.environ.get("SURYA_API_OCR_PATH", config.get("api_ocr_path", "/ocr"))
        self._layout_path = os.environ.get("SURYA_API_LAYOUT_PATH", config.get("api_layout_path", "/layout"))
        self._timeout = int(os.environ.get("SURYA_API_TIMEOUT", config.get("api_timeout", 120)))
        self._mode = os.environ.get("SURYA_API_MODE", config.get("api_mode", "surya"))
        self._ocr_prompt = config.get("api_ocr_prompt",
            "You are an OCR assistant. Extract all readable text from the image. "
            "Return only the extracted text with no explanations."
        )
        self.is_initialized = False

    def initialize(self) -> bool:
        """Verify the REST API is reachable."""
        if not self._api_url:
            logger.error("SuryaRESTEngine: no api_url (set SURYA_API_URL or config api_url)")
            return False
        try:
            health_url = f"{self._api_url}/health"
            req = Request(health_url, method="GET")
            with urlopen(req, timeout=5) as resp:
                logger.info(f"Surya REST API healthy: {self._api_url} (status={resp.status})")
        except Exception as e:
            logger.warning(f"Surya REST API health check failed ({self._api_url}): {e}. Will try anyway.")
        self.is_initialized = True
        logger.info(f"Surya REST engine: url={self._api_url}, mode={self._mode}")
        return True

    def _post(self, url: str, payload: dict = None, files: dict = None) -> dict:
        """POST to an endpoint. Supports JSON payload or multipart file upload."""
        start = time.time()

        if files:
            # Multipart form upload (Surya /ocr endpoint expects file upload)
            boundary = "----SuryaBoundary" + str(int(time.time() * 1000))
            body_parts = []
            for field_name, (filename, file_bytes, content_type) in files.items():
                body_parts.append(f"--{boundary}\r\n".encode())
                body_parts.append(
                    f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                    f'Content-Type: {content_type}\r\n\r\n'.encode()
                )
                body_parts.append(file_bytes)
                body_parts.append(b"\r\n")
            body_parts.append(f"--{boundary}--\r\n".encode())
            body = b"".join(body_parts)
            headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        else:
            body = json.dumps(payload).encode("utf-8")
            headers = {"Content-Type": "application/json"}

        req = Request(url, data=body, headers=headers, method="POST")
        try:
            with urlopen(req, timeout=self._timeout) as resp:
                response_body = resp.read().decode("utf-8")
                elapsed = round(time.time() - start, 3)
                logger.debug(f"REST API {url} responded in {elapsed}s")
                return json.loads(response_body)
        except HTTPError as e:
            error_body = e.read().decode("utf-8", errors="replace") if e.fp else ""
            logger.error(f"REST API HTTP {e.code}: {error_body[:500]}")
            raise RuntimeError(f"REST API returned HTTP {e.code}: {error_body[:200]}") from e
        except URLError as e:
            logger.error(f"REST API connection error: {e.reason}")
            raise RuntimeError(f"REST API connection failed: {e.reason}") from e

    def _image_to_png_bytes(self, image: np.ndarray) -> bytes:
        """Convert numpy BGR image to PNG bytes."""
        _, encoded = cv2.imencode(".png", image)
        return encoded.tobytes()

    # ---- Layout Analysis ----

    def layout_batch(self, images: list[np.ndarray]) -> list[dict]:
        """Perform layout analysis via REST API."""
        if not images:
            return []
        if self._mode == "openai":
            return self._layout_batch_openai(images)
        return self._layout_batch_surya(images)

    def _layout_batch_surya(self, images: list[np.ndarray]) -> list[dict]:
        """Layout via Surya API: POST /layout with file upload (one at a time)."""
        url = f"{self._api_url}{self._layout_path}"
        all_results = []

        for img in images:
            try:
                png_bytes = self._image_to_png_bytes(img)
                files = {"file": ("page.png", png_bytes, "image/png")}
                result = self._post(url, files=files)
                parsed = _parse_surya_layout_response(result)
                all_results.extend(parsed if parsed else [{"regions": []}])
            except Exception as e:
                logger.error(f"Surya REST layout failed: {e}")
                all_results.append({"regions": []})

        # Pad if needed
        while len(all_results) < len(images):
            all_results.append({"regions": []})
        return all_results

    def _layout_batch_openai(self, images: list[np.ndarray]) -> list[dict]:
        """Layout via OpenAI-compatible VLM."""
        import re
        url = f"{self._api_url}{self._layout_path}"
        layout_prompt = (
            "Analyze the layout of this document image. Identify all text regions, "
            "their bounding boxes [x1,y1,x2,y2], and labels (Text, Paragraph, Title, "
            "Header, Footer, Table, Handwriting, Figure, Image). "
            'Return JSON: {"regions": [{"label": "...", "bbox": [x1,y1,x2,y2], "position": N}]}'
        )
        results = []
        for img in images:
            try:
                data_url = _image_to_data_url(img)
                payload = {
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": layout_prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ]}],
                    "max_tokens": 4096, "temperature": 0.0,
                }
                resp = self._post(url, payload=payload)
                text = _extract_text_from_openai_response(resp)
                try:
                    results.append(json.loads(text))
                except json.JSONDecodeError:
                    match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
                    results.append(json.loads(match.group(1)) if match else {"regions": []})
            except Exception as e:
                logger.error(f"OpenAI layout call failed: {e}")
                results.append({"regions": []})
        return results

    # ---- OCR Recognition ----

    def recognize_batch(self, images: list[np.ndarray]) -> list[OCRResult]:
        """Perform OCR recognition via REST API. Returns raw text + confidence."""
        if not images:
            return []
        if self._mode == "openai":
            return self._recognize_batch_openai(images)
        return self._recognize_batch_surya(images)

    def _recognize_batch_surya(self, images: list[np.ndarray]) -> list[OCRResult]:
        """OCR via Surya API: POST /ocr with file upload.

        Parses the text_lines response and joins into raw text.
        """
        url = f"{self._api_url}{self._ocr_path}"
        all_results = []
        start = time.time()

        for img in images:
            try:
                png_bytes = self._image_to_png_bytes(img)
                files = {"file": ("region.png", png_bytes, "image/png")}
                result = self._post(url, files=files)
                parsed = _parse_surya_ocr_response(result)
                if parsed:
                    all_results.extend(parsed)
                else:
                    all_results.append(OCRResult(text="", confidence=0.0))
            except Exception as e:
                logger.error(f"Surya REST OCR failed: {e}")
                all_results.append(OCRResult(text="", confidence=0.0))

        elapsed = time.time() - start
        per_image = elapsed / len(images) if images else 0
        for r in all_results:
            r.processing_time = per_image

        # Pad if fewer results than images
        while len(all_results) < len(images):
            all_results.append(OCRResult(text="", confidence=0.0, processing_time=per_image))
        return all_results

    def _recognize_batch_openai(self, images: list[np.ndarray]) -> list[OCRResult]:
        """OCR via OpenAI-compatible VLM."""
        url = f"{self._api_url}{self._ocr_path}"
        results = []
        start = time.time()

        for img in images:
            try:
                data_url = _image_to_data_url(img)
                payload = {
                    "messages": [{"role": "user", "content": [
                        {"type": "text", "text": self._ocr_prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ]}],
                    "max_tokens": 4096, "temperature": 0.0,
                }
                resp = self._post(url, payload=payload)
                text = _extract_text_from_openai_response(resp)
                results.append(OCRResult(text=text, confidence=_estimate_confidence(text)))
            except Exception as e:
                logger.error(f"OpenAI OCR call failed: {e}")
                results.append(OCRResult(text="", confidence=0.0))

        elapsed = time.time() - start
        per_image = elapsed / len(images) if images else 0
        for r in results:
            r.processing_time = per_image
        return results

    def cleanup(self):
        """No local resources to clean up for REST engine."""
        self.is_initialized = False
        logger.info("Surya REST engine stopped")
