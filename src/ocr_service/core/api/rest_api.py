"""
FastAPI REST API for Healthcare OCR/NLP System
Provides HTTP endpoints for document processing
"""

import os
import json
import time
import asyncio
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import tempfile
import shutil

from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
import uvicorn

from ...module.pipeline.pipeline_orchestrator import HealthcarePipelineOrchestrator
from ...module.pipeline.concurrent_processor import ConcurrentOCRProcessor, ProcessingResult
from ..security import SecurityManager
from ..models import DocumentType
from ..io_utils import temp_directory, atomic_write_json

# Initialize FastAPI app
app = FastAPI(
    title="Healthcare OCR/NLP API",
    description="REST API for processing medical documents with OCR and NLP",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Global instances
security_manager = SecurityManager()
pipeline = HealthcarePipelineOrchestrator()

# Pydantic models for API
class ProcessingRequest(BaseModel):
    document_type: Optional[str] = Field("auto", description="Document type (auto, lab, prescription, discharge, radiology)")
    validate_medical: bool = Field(True, description="Enable medical validation")
    extract_tables: bool = Field(True, description="Enable table extraction")

class ProcessingResponse(BaseModel):
    success: bool
    processing_time: float
    document_id: str
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

class BatchProcessingResponse(BaseModel):
    batch_id: str
    total_files: int
    successful: int
    failed: int
    processing_time: float
    results: List[Dict[str, Any]]

class HealthResponse(BaseModel):
    status: str
    version: str
    uptime_seconds: float

# Global state for API
api_start_time = time.time()
processing_tasks = {}  # Store background tasks

@app.get("/", response_model=HealthResponse)
async def root():
    """API health check"""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        uptime_seconds=time.time() - api_start_time
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Detailed health check"""
    return HealthResponse(
        status="healthy",
        version="1.0.0", 
        uptime_seconds=time.time() - api_start_time
    )

@app.post("/process/single", response_model=ProcessingResponse)
async def process_single_document(
    file: UploadFile = File(...),
    document_type: str = Query("auto", description="Document type"),
    validate_medical: bool = Query(True, description="Enable medical validation"),
    extract_tables: bool = Query(True, description="Enable table extraction")
):
    """
    Process a single uploaded document
    
    Accepts PDF, PNG, JPG, JPEG, TIF, TIFF files
    """
    start_time = time.time()
    document_id = f"doc_{int(time.time() * 1000)}"
    
    try:
        # Validate file type
        if not file.filename:
            raise HTTPException(status_code=400, detail="No filename provided")
        
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in {'.pdf', '.png', '.jpg', '.jpeg', '.tif', '.tiff'}:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type: {file_ext}"
            )
        
        # Create temporary file for processing
        with temp_directory(prefix="api_upload_") as temp_dir:
            # Save uploaded file with sanitized filename
            sanitized_filename = security_manager.sanitize_filename(file.filename)
            temp_file = temp_dir / sanitized_filename
            with open(temp_file, "wb") as f:
                content = await file.read()
                f.write(content)
            
            # Security validation
            try:
                validated_path = security_manager.validate_path(temp_file)
                security_manager.validate_file_type(validated_path)
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"File validation failed: {e}")
            
            # Process document
            try:
                result = pipeline.process_document(
                    str(temp_file),
                    validate=validate_medical
                )
                
                processing_time = time.time() - start_time
                
                return ProcessingResponse(
                    success=True,
                    processing_time=processing_time,
                    document_id=document_id,
                    result=result.to_dict()
                )
                
            except Exception as e:
                processing_time = time.time() - start_time
                return ProcessingResponse(
                    success=False,
                    processing_time=processing_time,
                    document_id=document_id,
                    error=str(e)
                )
    
    except HTTPException:
        raise
    except Exception as e:
        processing_time = time.time() - start_time
        return ProcessingResponse(
            success=False,
            processing_time=processing_time,
            document_id=document_id,
            error=f"Unexpected error: {e}"
        )

@app.post("/process/batch", response_model=Dict[str, str])
async def process_batch_documents(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    document_type: str = Query("auto", description="Document type"),
    max_workers: Optional[int] = Query(None, description="Number of workers")
):
    """
    Process multiple documents in batch (background processing)
    
    Returns immediately with batch_id to check status later
    """
    batch_id = f"batch_{int(time.time() * 1000)}"
    
    if len(files) > 50:  # Limit batch size
        raise HTTPException(status_code=400, detail="Batch size limited to 50 files")
    
    # Start background processing
    background_tasks.add_task(
        _process_batch_background,
        batch_id,
        files,
        document_type,
        max_workers
    )
    
    # Store task status
    processing_tasks[batch_id] = {
        'status': 'started',
        'total_files': len(files),
        'start_time': time.time()
    }
    
    return {"batch_id": batch_id, "status": "processing_started"}

@app.get("/process/batch/{batch_id}/status")
async def get_batch_status(batch_id: str):
    """Get status of batch processing job"""
    if batch_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Batch ID not found")
    
    return processing_tasks[batch_id]

@app.get("/process/batch/{batch_id}/results")
async def get_batch_results(batch_id: str):
    """Get results of completed batch processing job"""
    if batch_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Batch ID not found")
    
    task_info = processing_tasks[batch_id]
    
    if task_info['status'] != 'completed':
        raise HTTPException(
            status_code=400, 
            detail=f"Batch processing not completed. Status: {task_info['status']}"
        )
    
    return task_info.get('results', {})

@app.delete("/process/batch/{batch_id}")
async def delete_batch_task(batch_id: str):
    """Delete batch processing task and cleanup"""
    if batch_id not in processing_tasks:
        raise HTTPException(status_code=404, detail="Batch ID not found")
    
    # Remove from memory
    del processing_tasks[batch_id]
    
    return {"message": f"Batch {batch_id} deleted successfully"}

async def _process_batch_background(
    batch_id: str,
    files: List[UploadFile],
    document_type: str,
    max_workers: Optional[int]
):
    """Background task for batch processing"""
    try:
        # Update status
        processing_tasks[batch_id]['status'] = 'processing'
        
        # Create temporary directory for batch
        with temp_directory(prefix=f"api_batch_{batch_id}_") as temp_dir:
            # Save all uploaded files
            file_paths = []
            for i, file in enumerate(files):
                if file.filename:
                    sanitized_filename = security_manager.sanitize_filename(file.filename)
                    temp_file = temp_dir / f"{i:03d}_{sanitized_filename}"
                    with open(temp_file, "wb") as f:
                        content = await file.read()
                        f.write(content)
                    file_paths.append(temp_file)
            
            # Process with concurrent processor
            processor = ConcurrentOCRProcessor(max_workers=max_workers)
            results = processor.process_batch(file_paths)
            
            # Calculate summary
            successful = sum(1 for r in results if r.success)
            failed = len(results) - successful
            processing_time = time.time() - processing_tasks[batch_id]['start_time']
            
            # Update task status
            processing_tasks[batch_id].update({
                'status': 'completed',
                'successful': successful,
                'failed': failed,
                'processing_time': processing_time,
                'results': [
                    {
                        'file': r.file_path,
                        'success': r.success,
                        'result': r.result,
                        'error': r.error,
                        'processing_time': r.processing_time
                    }
                    for r in results
                ]
            })
    
    except Exception as e:
        # Update with error status
        processing_tasks[batch_id].update({
            'status': 'failed',
            'error': str(e),
            'processing_time': time.time() - processing_tasks[batch_id]['start_time']
        })

@app.get("/stats")
async def get_api_stats():
    """Get API usage statistics"""
    active_tasks = sum(1 for task in processing_tasks.values() if task['status'] == 'processing')
    completed_tasks = sum(1 for task in processing_tasks.values() if task['status'] == 'completed')
    failed_tasks = sum(1 for task in processing_tasks.values() if task['status'] == 'failed')
    
    return {
        'uptime_seconds': time.time() - api_start_time,
        'active_tasks': active_tasks,
        'completed_tasks': completed_tasks,
        'failed_tasks': failed_tasks,
        'total_tasks': len(processing_tasks)
    }

# Add startup event to cleanup old tasks
@app.on_event("startup")
async def startup_event():
    """Cleanup on startup"""
    global processing_tasks
    processing_tasks = {}

if __name__ == "__main__":
    # For development/testing
    uvicorn.run(
        "ocr_service.core.api.rest_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )