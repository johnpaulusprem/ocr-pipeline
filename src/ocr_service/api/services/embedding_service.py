"""
Embedding Service API - Generate text embeddings for semantic search
Port: 8011
Base Path: /api/smart-ai/embed
"""

from pathlib import Path
from typing import List, Optional
import time

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

# Try importing sentence transformers
try:
    from sentence_transformers import SentenceTransformer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

# Model configuration
MODEL_NAME = "all-MiniLM-L6-v2"  # Good balance of speed and quality
MODEL_DIMENSION = 384
_model = None


# Pydantic models
class SingleTextRequest(BaseModel):
    text: str


class BatchTextRequest(BaseModel):
    texts: List[str]


class EmbeddingResponse(BaseModel):
    success: bool
    embedding: List[float]
    dimension: int
    model: str
    processingTime: float


class BatchEmbeddingResponse(BaseModel):
    success: bool
    embeddings: List[List[float]]
    count: int
    dimension: int
    model: str
    processingTime: float


class ModelInfoResponse(BaseModel):
    model_name: str
    dimension: int
    max_sequence_length: int
    loaded: bool


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    model_loaded: bool
    transformers_available: bool


class ServiceInfoResponse(BaseModel):
    service: str
    version: str
    description: str
    model: str
    dimension: int
    endpoints: list


# Router with prefix
router = APIRouter()


def get_model():
    """Lazy initialization of embedding model"""
    global _model
    if _model is None and TRANSFORMERS_AVAILABLE:
        try:
            _model = SentenceTransformer(MODEL_NAME)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")
    return _model


def generate_embedding(text: str) -> List[float]:
    """Generate embedding for a single text"""
    model = get_model()
    if model is None:
        raise HTTPException(status_code=500, detail="Embedding model not available")

    embedding = model.encode(text, convert_to_numpy=True)
    return embedding.tolist()


def generate_batch_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings for multiple texts"""
    model = get_model()
    if model is None:
        raise HTTPException(status_code=500, detail="Embedding model not available")

    embeddings = model.encode(texts, convert_to_numpy=True)
    return [emb.tolist() for emb in embeddings]


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check embedding service health"""
    model_loaded = _model is not None

    return HealthResponse(
        status="healthy" if TRANSFORMERS_AVAILABLE else "degraded",
        service="Embedding Service",
        version="2.0.0",
        model_loaded=model_loaded,
        transformers_available=TRANSFORMERS_AVAILABLE
    )


@router.get("/", response_model=ServiceInfoResponse)
async def service_info():
    """Get embedding service information"""
    return ServiceInfoResponse(
        service="Embedding Service",
        version="2.0.0",
        description="Generate text embeddings for semantic search using sentence-transformers",
        model=MODEL_NAME,
        dimension=MODEL_DIMENSION,
        endpoints=[
            {"method": "GET", "path": "/health", "description": "Health check"},
            {"method": "GET", "path": "/", "description": "Service info"},
            {"method": "GET", "path": "/model-info", "description": "Model information"},
            {"method": "POST", "path": "/single", "description": "Embed single text"},
            {"method": "POST", "path": "/batch", "description": "Embed batch texts"}
        ]
    )


@router.get("/model-info", response_model=ModelInfoResponse)
async def model_info():
    """Get embedding model information"""
    model = get_model()
    max_seq_length = model.max_seq_length if model else 512

    return ModelInfoResponse(
        model_name=MODEL_NAME,
        dimension=MODEL_DIMENSION,
        max_sequence_length=max_seq_length,
        loaded=model is not None
    )


@router.post("/single", response_model=EmbeddingResponse)
async def embed_single(request: SingleTextRequest):
    """
    Generate embedding for a single text.

    **Request Body:**
    - `text` (required): Text to embed

    **Response:**
    - `embedding`: Vector of floats (dimension: 384)
    """
    if not request.text or len(request.text.strip()) == 0:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    if not TRANSFORMERS_AVAILABLE:
        raise HTTPException(status_code=500, detail="sentence-transformers not installed")

    try:
        start_time = time.time()
        embedding = generate_embedding(request.text)
        processing_time = time.time() - start_time

        return EmbeddingResponse(
            success=True,
            embedding=embedding,
            dimension=len(embedding),
            model=MODEL_NAME,
            processingTime=round(processing_time, 4)
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding generation failed: {str(e)}")


@router.post("/batch", response_model=BatchEmbeddingResponse)
async def embed_batch(request: BatchTextRequest):
    """
    Generate embeddings for multiple texts.

    **Request Body:**
    - `texts` (required): List of texts to embed

    **Response:**
    - `embeddings`: List of vectors
    """
    if not request.texts or len(request.texts) == 0:
        raise HTTPException(status_code=400, detail="Texts list cannot be empty")

    if len(request.texts) > 100:
        raise HTTPException(status_code=400, detail="Maximum 100 texts per batch")

    if not TRANSFORMERS_AVAILABLE:
        raise HTTPException(status_code=500, detail="sentence-transformers not installed")

    # Filter empty texts
    texts = [t for t in request.texts if t and len(t.strip()) > 0]
    if len(texts) == 0:
        raise HTTPException(status_code=400, detail="No valid texts provided")

    try:
        start_time = time.time()
        embeddings = generate_batch_embeddings(texts)
        processing_time = time.time() - start_time

        return BatchEmbeddingResponse(
            success=True,
            embeddings=embeddings,
            count=len(embeddings),
            dimension=len(embeddings[0]) if embeddings else 0,
            model=MODEL_NAME,
            processingTime=round(processing_time, 4)
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch embedding generation failed: {str(e)}")
