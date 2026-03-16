"""
FHIR Conversion Service API - Convert OCR-extracted text to FHIR R4 Bundle
Port: 8012
Base Path: /api/smart-ai/fhir
"""

from pathlib import Path
from typing import Optional, List, Dict, Any
from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

# Import processing components
try:
    from ocr_service.module.processors.lab_report_processor import LabReportProcessor
    from ocr_service.module.medical.fhir_converter_abdm import FHIRConverterABDM
    PROCESSORS_AVAILABLE = True
except ImportError as e:
    PROCESSORS_AVAILABLE = False
    IMPORT_ERROR = str(e)

# Check for LOINC database
LOINC_DB_PATH = Path(__file__).parent.parent.parent / "data" / "loinc_common.csv"
LOINC_AVAILABLE = LOINC_DB_PATH.exists()


# Pydantic models
class ConvertRequest(BaseModel):
    extractedText: str
    memberId: str
    sourceFilename: Optional[str] = None


class PatientInfo(BaseModel):
    name: Optional[str] = None
    age: Optional[str] = None
    gender: Optional[str] = None
    patient_id: Optional[str] = None


class LabResult(BaseModel):
    test_name: str
    value: Any
    unit: Optional[str] = None
    reference_range: Optional[str] = None
    interpretation: Optional[str] = None
    loinc_code: Optional[str] = None
    category: Optional[str] = None


class Summary(BaseModel):
    total_tests: int
    normal: int
    abnormal: int
    critical: int = 0


class ExtractedJson(BaseModel):
    patient: Optional[Dict] = None
    lab_info: Optional[Dict] = None
    lab_results: List[Dict] = []
    summary: Optional[Summary] = None
    categories: Optional[Dict] = None


class ConvertResponse(BaseModel):
    success: bool
    memberId: str
    extractedJson: Dict
    fhir: Dict
    message: str


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    loinc_database_loaded: bool
    processors_available: bool


class ServiceInfoResponse(BaseModel):
    service: str
    version: str
    description: str
    endpoints: list


# Router with prefix
router = APIRouter()


def extract_structured_data(text: str) -> dict:
    """Extract structured lab report data from OCR text"""
    if not PROCESSORS_AVAILABLE:
        raise HTTPException(status_code=500, detail=f"Processors not available: {IMPORT_ERROR}")

    processor = LabReportProcessor()
    lab_data = processor.process(text)

    return lab_data


def convert_to_fhir_bundle(lab_data: dict, member_id: str) -> dict:
    """Convert lab data to FHIR R4 Bundle"""
    if not PROCESSORS_AVAILABLE:
        raise HTTPException(status_code=500, detail=f"FHIR converter not available: {IMPORT_ERROR}")

    converter = FHIRConverterABDM()

    # Get patient ID from data or use member_id
    patient_name = lab_data.get('patient_info', {}).get('name', 'Unknown')
    patient_id = f"{patient_name.lower().replace(' ', '.')}@abdm" if patient_name != 'Unknown' else f"{member_id}@abdm"

    fhir_bundle = converter.convert_lab_report_to_fhir(
        lab_data=lab_data,
        patient_id=patient_id,
        practitioner_id="DR_AUTO",
        organization_id="LAB_AUTO"
    )

    return fhir_bundle


def format_extracted_json(lab_data: dict) -> dict:
    """Format lab data for response"""
    tests = lab_data.get('tests', [])

    # Build lab results list
    lab_results = []
    normal_count = 0
    abnormal_count = 0
    critical_count = 0

    for test in tests:
        status = test.get('status', 'unknown').lower()

        if status == 'normal':
            normal_count += 1
            interpretation = 'normal'
        elif status in ['high', 'low']:
            abnormal_count += 1
            interpretation = status
        elif status == 'critical':
            critical_count += 1
            interpretation = 'critical'
        else:
            interpretation = 'unknown'

        lab_results.append({
            'test_name': test.get('name', ''),
            'value': test.get('value', ''),
            'unit': test.get('unit', ''),
            'reference_range': test.get('reference_range', ''),
            'interpretation': interpretation,
            'loinc_code': test.get('loinc_code', ''),
            'category': test.get('category', 'other')
        })

    # Build patient info
    patient_info = lab_data.get('patient_info', {})
    patient = {
        'name': patient_info.get('name'),
        'age': patient_info.get('age'),
        'gender': patient_info.get('gender') or patient_info.get('sex'),
        'patient_id': patient_info.get('patient_id')
    }

    # Build summary
    summary = {
        'total_tests': len(tests),
        'normal': normal_count,
        'abnormal': abnormal_count,
        'critical': critical_count
    }

    return {
        'patient': patient,
        'lab_info': lab_data.get('lab_info', {}),
        'lab_results': lab_results,
        'summary': summary,
        'categories': lab_data.get('categories', {}),
        'abnormal_results': lab_data.get('abnormal_results', []),
        'dates': lab_data.get('dates', {})
    }


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check FHIR service health and LOINC database status"""
    return HealthResponse(
        status="healthy" if PROCESSORS_AVAILABLE else "degraded",
        service="FHIR Conversion Service",
        version="2.0.0",
        loinc_database_loaded=LOINC_AVAILABLE,
        processors_available=PROCESSORS_AVAILABLE
    )


@router.get("/", response_model=ServiceInfoResponse)
async def service_info():
    """Get FHIR service information and available endpoints"""
    return ServiceInfoResponse(
        service="FHIR Conversion Service",
        version="2.0.0",
        description="Convert OCR-extracted text to FHIR R4 Bundle (ABDM-compliant)",
        endpoints=[
            {"method": "GET", "path": "/health", "description": "Health check"},
            {"method": "GET", "path": "/", "description": "Service info"},
            {"method": "POST", "path": "/convert", "description": "Convert text to FHIR Bundle"}
        ]
    )


@router.post("/convert", response_model=ConvertResponse)
async def convert_to_fhir(request: ConvertRequest):
    """
    Convert OCR-extracted text to FHIR R4 Bundle.

    **Request Body:**
    - `extractedText` (required): Text extracted from OCR
    - `memberId` (required): Member/Patient identifier
    - `sourceFilename` (optional): Original filename

    **Response:**
    - `extractedJson`: Structured data (patient info, lab results, summary)
    - `fhir`: Complete FHIR R4 Bundle
    """
    if not request.extractedText or len(request.extractedText.strip()) < 20:
        raise HTTPException(status_code=400, detail="Insufficient text content provided")

    if not request.memberId:
        raise HTTPException(status_code=400, detail="memberId is required")

    try:
        # Extract structured data
        lab_data = extract_structured_data(request.extractedText)

        # Format for response
        extracted_json = format_extracted_json(lab_data)

        # Convert to FHIR
        fhir_bundle = convert_to_fhir_bundle(lab_data, request.memberId)

        test_count = len(lab_data.get('tests', []))

        return ConvertResponse(
            success=True,
            memberId=request.memberId,
            extractedJson=extracted_json,
            fhir=fhir_bundle,
            message=f"Successfully converted text to FHIR Bundle with {test_count} lab results"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Conversion failed: {str(e)}")
