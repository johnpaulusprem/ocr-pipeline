# Standalone OCR Service Dockerfile
# Includes: Surya OCR (primary), Tesseract (fallback), EasyOCR (tertiary)
# Port: 8000

FROM python:3.12-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Install system dependencies for OCR engines
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Tesseract OCR and language packs
    tesseract-ocr \
    tesseract-ocr-eng \
    libtesseract-dev \
    # OpenCV dependencies
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    # PDF processing
    mupdf-tools \
    # Build tools for some Python packages
    gcc \
    g++ \
    libffi-dev \
    # Cleanup
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Set working directory
WORKDIR /app

# Copy build config first for better caching
COPY pyproject.toml .

# Copy source code
COPY src/ ./src/
COPY config/ ./config/
COPY prompt/ ./prompt/

# Install package
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[surya,science]"

# Route bytecode to compiled directory
ENV PYTHONPYCACHEPREFIX="/app/src/compiled/bytecode"

# Create directories for input/output
RUN mkdir -p /app/input /app/output /app/logs

# Expose the OCR service port
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run via package entry point
CMD ["python", "-m", "ocr_service"]
