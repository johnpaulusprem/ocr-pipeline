"""Start the Healthcare OCR Service.

Usage:
    python -m ocr_service
"""
import uvicorn

from ocr_service.api.app import create_app

app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
