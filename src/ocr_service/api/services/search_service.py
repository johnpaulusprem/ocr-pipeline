"""
Search/Orchestration Service API - Main API for document upload and querying
Port: 8013
Base Path: /api/smart-ai/search
"""

import json
import base64
import httpx
import asyncio
from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime
import uuid

from fastapi import APIRouter, HTTPException, File, UploadFile, Form
from pydantic import BaseModel

# Configuration for other services
OCR_SERVICE_URL = "http://localhost:8010"
EMBED_SERVICE_URL = "http://localhost:8011"
FHIR_SERVICE_URL = "http://localhost:8012"
ELASTICSEARCH_URL = "http://localhost:9200"

# In-memory storage (replace with Elasticsearch in production)
_document_store: Dict[str, List[Dict]] = {}  # member_id -> list of documents
_fhir_store: Dict[str, List[Dict]] = {}  # member_id -> list of FHIR bundles


# Pydantic models
class Base64UploadRequest(BaseModel):
    base64: str
    member_id: str
    filename: str
    content_type: Optional[str] = "application/pdf"
    document_type: Optional[str] = "lab_report"


class QueryRequest(BaseModel):
    query: str
    member_id: str
    top_k: Optional[int] = 5
    include_llm_response: Optional[bool] = False


class UploadResponse(BaseModel):
    success: bool
    document_id: str
    member_id: str
    filename: str
    ocr_result: Dict
    fhir_result: Dict
    message: str


class QueryResponse(BaseModel):
    success: bool
    query: str
    member_id: str
    results: List[Dict]
    result_count: int
    llm_response: Optional[str] = None
    message: str


class MemberRecordsResponse(BaseModel):
    success: bool
    member_id: str
    record_count: int
    records: List[Dict]


class ServiceHealthResponse(BaseModel):
    status: str
    services: Dict[str, Dict]


class ServiceInfoResponse(BaseModel):
    service: str
    version: str
    description: str
    connected_services: Dict
    endpoints: list


# Router with prefix
router = APIRouter()


async def check_service_health(url: str, path: str) -> Dict:
    """Check health of a service"""
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{url}{path}")
            if response.status_code == 200:
                return {"status": "healthy", "details": response.json()}
            else:
                return {"status": "unhealthy", "error": f"HTTP {response.status_code}"}
    except Exception as e:
        return {"status": "unavailable", "error": str(e)}


async def call_ocr_service(content: bytes, filename: str) -> Dict:
    """Call OCR service to extract text"""
    try:
        # Convert to base64
        b64_content = base64.b64encode(content).decode('utf-8')

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{OCR_SERVICE_URL}/api/smart-ai/ocr/read-base64",
                json={"base64": b64_content, "filename": filename}
            )

            if response.status_code == 200:
                return response.json()
            else:
                return {"success": False, "error": f"OCR service error: {response.status_code}"}
    except Exception as e:
        return {"success": False, "error": f"OCR service unavailable: {str(e)}"}


async def call_fhir_service(extracted_text: str, member_id: str, filename: str) -> Dict:
    """Call FHIR service to convert text to FHIR bundle"""
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(
                f"{FHIR_SERVICE_URL}/api/smart-ai/fhir/convert",
                json={
                    "extractedText": extracted_text,
                    "memberId": member_id,
                    "sourceFilename": filename
                }
            )

            if response.status_code == 200:
                return response.json()
            else:
                return {"success": False, "error": f"FHIR service error: {response.status_code}"}
    except Exception as e:
        return {"success": False, "error": f"FHIR service unavailable: {str(e)}"}


async def call_embed_service(text: str) -> List[float]:
    """Call embedding service to generate embeddings"""
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{EMBED_SERVICE_URL}/api/smart-ai/embed/single",
                json={"text": text}
            )

            if response.status_code == 200:
                result = response.json()
                return result.get("embedding", [])
            else:
                return []
    except Exception as e:
        return []


def store_document(member_id: str, document: Dict):
    """Store document in memory (replace with Elasticsearch)"""
    if member_id not in _document_store:
        _document_store[member_id] = []
    _document_store[member_id].append(document)


def store_fhir_bundle(member_id: str, fhir_bundle: Dict):
    """Store FHIR bundle in memory"""
    if member_id not in _fhir_store:
        _fhir_store[member_id] = []
    _fhir_store[member_id].append(fhir_bundle)


def get_member_documents(member_id: str) -> List[Dict]:
    """Get all documents for a member"""
    return _document_store.get(member_id, [])


def get_member_fhir_bundles(member_id: str) -> List[Dict]:
    """Get all FHIR bundles for a member"""
    return _fhir_store.get(member_id, [])


def simple_text_search(query: str, member_id: str, top_k: int = 5) -> List[Dict]:
    """Simple text-based search (replace with vector search in production)"""
    documents = get_member_documents(member_id)
    if not documents:
        return []

    query_lower = query.lower()
    query_words = set(query_lower.split())

    results = []
    for doc in documents:
        text = doc.get("extracted_text", "").lower()

        # Simple keyword matching score
        score = 0
        for word in query_words:
            if word in text:
                score += text.count(word)

        if score > 0:
            results.append({
                "document_id": doc.get("document_id"),
                "filename": doc.get("filename"),
                "score": score,
                "snippet": text[:500] + "..." if len(text) > 500 else text,
                "extracted_json": doc.get("extracted_json", {})
            })

    # Sort by score and limit
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


@router.get("/health", response_model=ServiceHealthResponse)
async def health_check():
    """Check health of all services"""
    # Check all services in parallel
    ocr_health, embed_health, fhir_health = await asyncio.gather(
        check_service_health(OCR_SERVICE_URL, "/api/smart-ai/ocr/health"),
        check_service_health(EMBED_SERVICE_URL, "/api/smart-ai/embed/health"),
        check_service_health(FHIR_SERVICE_URL, "/api/smart-ai/fhir/health")
    )

    services = {
        "ocr": ocr_health,
        "embedding": embed_health,
        "fhir": fhir_health
    }

    # Overall status
    all_healthy = all(s["status"] == "healthy" for s in services.values())

    return ServiceHealthResponse(
        status="healthy" if all_healthy else "degraded",
        services=services
    )


@router.get("/", response_model=ServiceInfoResponse)
async def service_info():
    """Get search service information"""
    return ServiceInfoResponse(
        service="Search/Orchestration Service",
        version="2.0.0",
        description="Main API for document upload, processing, and semantic search",
        connected_services={
            "ocr": OCR_SERVICE_URL,
            "embedding": EMBED_SERVICE_URL,
            "fhir": FHIR_SERVICE_URL,
            "elasticsearch": ELASTICSEARCH_URL
        },
        endpoints=[
            {"method": "GET", "path": "/health", "description": "Check all services health"},
            {"method": "GET", "path": "/", "description": "Service info"},
            {"method": "POST", "path": "/upload", "description": "Upload document (base64)"},
            {"method": "POST", "path": "/upload-file", "description": "Upload document (multipart)"},
            {"method": "POST", "path": "/query", "description": "Semantic search"},
            {"method": "GET", "path": "/member/{member_id}", "description": "Get member records"}
        ]
    )


@router.post("/upload", response_model=UploadResponse)
async def upload_document_base64(request: Base64UploadRequest):
    """
    Upload a document using base64 encoding.

    Pipeline:
    1. Decode base64 content
    2. Call OCR service to extract text
    3. Call FHIR service to convert to FHIR bundle
    4. Store document and FHIR bundle
    """
    try:
        content = base64.b64decode(request.base64)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 encoding: {str(e)}")

    document_id = str(uuid.uuid4())

    # Step 1: OCR
    ocr_result = await call_ocr_service(content, request.filename)
    if not ocr_result.get("success"):
        raise HTTPException(status_code=500, detail=f"OCR failed: {ocr_result.get('error', 'Unknown error')}")

    extracted_text = ocr_result.get("extractedText", "")

    # Step 2: FHIR Conversion
    fhir_result = await call_fhir_service(extracted_text, request.member_id, request.filename)

    # Step 3: Store
    document = {
        "document_id": document_id,
        "member_id": request.member_id,
        "filename": request.filename,
        "document_type": request.document_type,
        "extracted_text": extracted_text,
        "extracted_json": fhir_result.get("extractedJson", {}),
        "uploaded_at": datetime.utcnow().isoformat()
    }
    store_document(request.member_id, document)

    if fhir_result.get("success"):
        store_fhir_bundle(request.member_id, fhir_result.get("fhir", {}))

    return UploadResponse(
        success=True,
        document_id=document_id,
        member_id=request.member_id,
        filename=request.filename,
        ocr_result={
            "wordCount": ocr_result.get("wordCount", 0),
            "confidence": ocr_result.get("confidence", 0),
            "engine": ocr_result.get("engine", "unknown")
        },
        fhir_result={
            "success": fhir_result.get("success", False),
            "resourceCount": len(fhir_result.get("fhir", {}).get("entry", [])),
            "testCount": fhir_result.get("extractedJson", {}).get("summary", {}).get("total_tests", 0)
        },
        message="Document uploaded and processed successfully"
    )


@router.post("/upload-file", response_model=UploadResponse)
async def upload_document_file(
    file: UploadFile = File(...),
    member_id: str = Form(...),
    document_type: str = Form("lab_report")
):
    """
    Upload a document as multipart form data.

    Pipeline:
    1. Read file content
    2. Call OCR service to extract text
    3. Call FHIR service to convert to FHIR bundle
    4. Store document and FHIR bundle
    """
    content = await file.read()
    document_id = str(uuid.uuid4())

    # Step 1: OCR
    ocr_result = await call_ocr_service(content, file.filename)
    if not ocr_result.get("success"):
        raise HTTPException(status_code=500, detail=f"OCR failed: {ocr_result.get('error', 'Unknown error')}")

    extracted_text = ocr_result.get("extractedText", "")

    # Step 2: FHIR Conversion
    fhir_result = await call_fhir_service(extracted_text, member_id, file.filename)

    # Step 3: Store
    document = {
        "document_id": document_id,
        "member_id": member_id,
        "filename": file.filename,
        "document_type": document_type,
        "extracted_text": extracted_text,
        "extracted_json": fhir_result.get("extractedJson", {}),
        "uploaded_at": datetime.utcnow().isoformat()
    }
    store_document(member_id, document)

    if fhir_result.get("success"):
        store_fhir_bundle(member_id, fhir_result.get("fhir", {}))

    return UploadResponse(
        success=True,
        document_id=document_id,
        member_id=member_id,
        filename=file.filename,
        ocr_result={
            "wordCount": ocr_result.get("wordCount", 0),
            "confidence": ocr_result.get("confidence", 0),
            "engine": ocr_result.get("engine", "unknown")
        },
        fhir_result={
            "success": fhir_result.get("success", False),
            "resourceCount": len(fhir_result.get("fhir", {}).get("entry", [])),
            "testCount": fhir_result.get("extractedJson", {}).get("summary", {}).get("total_tests", 0)
        },
        message="Document uploaded and processed successfully"
    )


@router.post("/query", response_model=QueryResponse)
async def semantic_search(request: QueryRequest):
    """
    Perform semantic search on member's documents.

    **Request Body:**
    - `query` (required): Search query
    - `member_id` (required): Member identifier
    - `top_k` (optional): Number of results to return (default: 5)
    - `include_llm_response` (optional): Include LLM-generated response
    """
    if not request.query or len(request.query.strip()) < 2:
        raise HTTPException(status_code=400, detail="Query too short")

    if not request.member_id:
        raise HTTPException(status_code=400, detail="member_id is required")

    # Perform search
    results = simple_text_search(request.query, request.member_id, request.top_k)

    # Optional: Generate LLM response
    llm_response = None
    if request.include_llm_response and results:
        # TODO: Integrate with LLM service (Bedrock/Ollama)
        llm_response = f"Based on the search results, found {len(results)} relevant documents for query: '{request.query}'"

    return QueryResponse(
        success=True,
        query=request.query,
        member_id=request.member_id,
        results=results,
        result_count=len(results),
        llm_response=llm_response,
        message=f"Found {len(results)} results"
    )


@router.get("/member/{member_id}", response_model=MemberRecordsResponse)
async def get_member_records(member_id: str):
    """Get all FHIR records for a member"""
    fhir_bundles = get_member_fhir_bundles(member_id)
    documents = get_member_documents(member_id)

    records = []
    for doc in documents:
        records.append({
            "document_id": doc.get("document_id"),
            "filename": doc.get("filename"),
            "document_type": doc.get("document_type"),
            "uploaded_at": doc.get("uploaded_at"),
            "summary": doc.get("extracted_json", {}).get("summary", {})
        })

    return MemberRecordsResponse(
        success=True,
        member_id=member_id,
        record_count=len(records),
        records=records
    )
