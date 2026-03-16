#!/usr/bin/env python3
"""
Test Fixtures and Data Generators

Comprehensive fixtures for testing healthcare OCR system:
- Sample document generators
- Medical data fixtures
- Image generation utilities
- Mock API responses
- Test database setup
"""

import json
import tempfile
import shutil
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from PIL import Image, ImageDraw, ImageFont
import pytest
from dataclasses import dataclass


@dataclass
class PatientInfo:
    """Patient information for test fixtures"""
    patient_id: str
    name: str
    date_of_birth: str
    gender: str
    address: str
    phone: str
    email: str
    mrn: str


@dataclass
class PrescriptionData:
    """Prescription data for test fixtures"""
    prescription_id: str
    patient: PatientInfo
    prescriber_name: str
    prescriber_npi: str
    medication_name: str
    strength: str
    dosage_form: str
    quantity: str
    directions: str
    refills: int
    date_prescribed: str
    dea_number: str


@dataclass
class LabResult:
    """Lab result data for test fixtures"""
    test_name: str
    result_value: str
    reference_range: str
    units: str
    status: str
    timestamp: str


class TestDataGenerator:
    """Generate test data for various healthcare document types"""
    
    @staticmethod
    def generate_patient_info(patient_id: str = None) -> PatientInfo:
        """Generate realistic patient information"""
        if not patient_id:
            patient_id = f"P{TestDataGenerator._generate_numeric_id(6)}"
        
        return PatientInfo(
            patient_id=patient_id,
            name="Jane Smith",
            date_of_birth="1985-03-15",
            gender="Female",
            address="123 Healthcare Ave, Medical City, MC 12345",
            phone="(555) 123-4567",
            email="jane.smith@email.com",
            mrn=f"MRN{TestDataGenerator._generate_numeric_id(8)}"
        )
    
    @staticmethod
    def generate_prescription_data(patient: PatientInfo = None) -> PrescriptionData:
        """Generate realistic prescription data"""
        if not patient:
            patient = TestDataGenerator.generate_patient_info()
        
        medications = [
            ("Lisinopril", "10mg", "Tablet"),
            ("Metformin", "500mg", "Tablet"),
            ("Atorvastatin", "20mg", "Tablet"),
            ("Amlodipine", "5mg", "Tablet"),
            ("Metoprolol", "25mg", "Tablet")
        ]
        
        medication, strength, form = medications[0]  # Use first medication
        
        return PrescriptionData(
            prescription_id=f"RX{TestDataGenerator._generate_numeric_id(9)}",
            patient=patient,
            prescriber_name="Dr. John Wilson",
            prescriber_npi="1234567890",
            medication_name=medication,
            strength=strength,
            dosage_form=form,
            quantity="30",
            directions="Take once daily with food",
            refills=2,
            date_prescribed=datetime.now().strftime("%m/%d/%Y"),
            dea_number="BW1234567"
        )
    
    @staticmethod
    def generate_lab_results() -> List[LabResult]:
        """Generate realistic lab result data"""
        lab_tests = [
            LabResult(
                test_name="Glucose, Random",
                result_value="95",
                reference_range="70-100",
                units="mg/dL",
                status="Normal",
                timestamp=datetime.now().strftime("%m/%d/%Y %H:%M")
            ),
            LabResult(
                test_name="Hemoglobin A1C",
                result_value="6.2",
                reference_range="<7.0",
                units="%",
                status="Normal",
                timestamp=datetime.now().strftime("%m/%d/%Y %H:%M")
            ),
            LabResult(
                test_name="Total Cholesterol",
                result_value="185",
                reference_range="<200",
                units="mg/dL",
                status="Normal",
                timestamp=datetime.now().strftime("%m/%d/%Y %H:%M")
            )
        ]
        
        return lab_tests
    
    @staticmethod
    def _generate_numeric_id(length: int) -> str:
        """Generate numeric ID of specified length"""
        import random
        return ''.join([str(random.randint(0, 9)) for _ in range(length)])


class DocumentImageGenerator:
    """Generate synthetic document images for testing"""
    
    def __init__(self, temp_dir: Optional[Path] = None):
        self.temp_dir = temp_dir or Path(tempfile.mkdtemp())
        self.temp_dir.mkdir(exist_ok=True)
    
    def create_prescription_image(self, prescription: PrescriptionData, 
                                 quality: str = "high") -> Path:
        """Create a synthetic prescription image"""
        # Image dimensions based on quality
        dimensions = {
            "high": (2550, 3300),    # 300 DPI letter size
            "medium": (1700, 2200),  # 200 DPI
            "low": (850, 1100)       # 100 DPI
        }
        
        width, height = dimensions[quality]
        image = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(image)
        
        # Try to load a font
        try:
            title_font = ImageFont.truetype("arial.ttf", 24)
            header_font = ImageFont.truetype("arial.ttf", 18)
            body_font = ImageFont.truetype("arial.ttf", 14)
        except OSError:
            # Fall back to default fonts
            title_font = ImageFont.load_default()
            header_font = ImageFont.load_default()
            body_font = ImageFont.load_default()
        
        # Draw prescription content
        y_offset = 50
        
        # Header
        draw.text((50, y_offset), "MEDICAL CENTER PRESCRIPTION", 
                 font=title_font, fill='black')
        y_offset += 60
        
        # Prescriber info
        prescriber_text = f"Dr. {prescription.prescriber_name}\nNPI: {prescription.prescriber_npi}\nDEA: {prescription.dea_number}"
        for line in prescriber_text.split('\n'):
            draw.text((50, y_offset), line, font=header_font, fill='black')
            y_offset += 25
        
        y_offset += 30
        
        # Patient info
        patient_text = f"Patient: {prescription.patient.name}\nDOB: {prescription.patient.date_of_birth}\nMRN: {prescription.patient.mrn}"
        for line in patient_text.split('\n'):
            draw.text((50, y_offset), line, font=body_font, fill='black')
            y_offset += 20
        
        y_offset += 40
        
        # Prescription details
        rx_text = f"Rx: {prescription.medication_name} {prescription.strength}\n"
        rx_text += f"Form: {prescription.dosage_form}\n"
        rx_text += f"Quantity: {prescription.quantity}\n"
        rx_text += f"Directions: {prescription.directions}\n"
        rx_text += f"Refills: {prescription.refills}\n"
        rx_text += f"Date: {prescription.date_prescribed}"
        
        for line in rx_text.split('\n'):
            draw.text((50, y_offset), line, font=body_font, fill='black')
            y_offset += 22
        
        # Save image
        filename = f"prescription_{prescription.prescription_id}_{quality}.png"
        image_path = self.temp_dir / filename
        image.save(image_path)
        
        return image_path
    
    def create_lab_report_image(self, patient: PatientInfo, 
                               lab_results: List[LabResult],
                               quality: str = "high") -> Path:
        """Create a synthetic lab report image"""
        dimensions = {
            "high": (2550, 3300),
            "medium": (1700, 2200),
            "low": (850, 1100)
        }
        
        width, height = dimensions[quality]
        image = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(image)
        
        # Fonts
        try:
            title_font = ImageFont.truetype("arial.ttf", 22)
            header_font = ImageFont.truetype("arial.ttf", 16)
            body_font = ImageFont.truetype("arial.ttf", 12)
        except OSError:
            title_font = ImageFont.load_default()
            header_font = ImageFont.load_default()
            body_font = ImageFont.load_default()
        
        y_offset = 50
        
        # Header
        draw.text((50, y_offset), "LABORATORY RESULTS", font=title_font, fill='black')
        y_offset += 50
        
        # Patient info
        patient_text = f"Patient: {patient.name}\nDOB: {patient.date_of_birth}\nMRN: {patient.mrn}"
        for line in patient_text.split('\n'):
            draw.text((50, y_offset), line, font=header_font, fill='black')
            y_offset += 25
        
        y_offset += 40
        
        # Table header
        headers = ["Test Name", "Result", "Reference Range", "Units", "Status"]
        x_positions = [50, 250, 350, 500, 600]
        
        for i, header in enumerate(headers):
            draw.text((x_positions[i], y_offset), header, font=header_font, fill='black')
        
        y_offset += 30
        
        # Draw line under headers
        draw.line([(50, y_offset), (700, y_offset)], fill='black', width=2)
        y_offset += 15
        
        # Lab results
        for result in lab_results:
            values = [
                result.test_name,
                result.result_value,
                result.reference_range,
                result.units,
                result.status
            ]
            
            for i, value in enumerate(values):
                draw.text((x_positions[i], y_offset), value, font=body_font, fill='black')
            
            y_offset += 20
        
        # Save image
        filename = f"lab_report_{patient.patient_id}_{quality}.png"
        image_path = self.temp_dir / filename
        image.save(image_path)
        
        return image_path
    
    def create_corrupted_image(self) -> Path:
        """Create a corrupted image file for error testing"""
        filename = "corrupted_image.png"
        image_path = self.temp_dir / filename
        
        # Write invalid image data
        with open(image_path, 'wb') as f:
            f.write(b"This is not a valid image file")
        
        return image_path
    
    def create_empty_image(self) -> Path:
        """Create an empty image file"""
        filename = "empty_image.png"
        image_path = self.temp_dir / filename
        
        # Create empty file
        image_path.touch()
        
        return image_path
    
    def cleanup(self):
        """Clean up temporary files"""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)


@pytest.fixture(scope="session")
def test_data_generator():
    """Fixture providing test data generator"""
    return TestDataGenerator()


@pytest.fixture(scope="session") 
def document_image_generator():
    """Fixture providing document image generator"""
    generator = DocumentImageGenerator()
    yield generator
    generator.cleanup()


@pytest.fixture
def sample_patient():
    """Fixture providing sample patient data"""
    return TestDataGenerator.generate_patient_info("P123456")


@pytest.fixture
def sample_prescription(sample_patient):
    """Fixture providing sample prescription data"""
    return TestDataGenerator.generate_prescription_data(sample_patient)


@pytest.fixture
def sample_lab_results():
    """Fixture providing sample lab results"""
    return TestDataGenerator.generate_lab_results()


@pytest.fixture
def prescription_image(document_image_generator, sample_prescription):
    """Fixture providing prescription image"""
    return document_image_generator.create_prescription_image(sample_prescription)


@pytest.fixture
def lab_report_image(document_image_generator, sample_patient, sample_lab_results):
    """Fixture providing lab report image"""
    return document_image_generator.create_lab_report_image(sample_patient, sample_lab_results)


@pytest.fixture
def medical_terminology_samples():
    """Fixture providing medical terminology samples"""
    return {
        "medications": [
            "Acetaminophen", "Ibuprofen", "Aspirin", "Lisinopril", "Metformin",
            "Atorvastatin", "Amlodipine", "Metoprolol", "Omeprazole", "Sertraline"
        ],
        "conditions": [
            "Hypertension", "Diabetes Mellitus", "Hyperlipidemia", "Arthritis",
            "Depression", "Anxiety", "Asthma", "COPD", "Pneumonia", "Bronchitis"
        ],
        "procedures": [
            "Colonoscopy", "Endoscopy", "Echocardiogram", "MRI", "CT Scan",
            "X-ray", "Ultrasound", "Blood Test", "Urine Test", "EKG"
        ],
        "units": [
            "mg", "mg/dL", "mmHg", "mL", "L", "kg", "lb", "cm", "in", "°F", "°C"
        ]
    }


@pytest.fixture
def mock_api_responses():
    """Fixture providing mock API response data"""
    return {
        "successful_upload": {
            "status": "success",
            "job_id": "job_123456789",
            "message": "Document uploaded successfully",
            "estimated_completion": "2024-01-15T10:30:00Z"
        },
        "processing_status": {
            "job_id": "job_123456789",
            "status": "processing",
            "progress": 0.75,
            "created_at": "2024-01-15T10:00:00Z",
            "updated_at": "2024-01-15T10:25:00Z"
        },
        "completed_result": {
            "job_id": "job_123456789",
            "status": "completed",
            "extracted_data": {
                "document_type": "prescription",
                "patient_name": "Jane Smith",
                "medications": [
                    {
                        "name": "Lisinopril",
                        "strength": "10mg",
                        "quantity": "30",
                        "directions": "Take once daily"
                    }
                ],
                "prescriber": "Dr. John Wilson",
                "date_prescribed": "01/15/2024"
            },
            "confidence_scores": {
                "overall": 0.92,
                "patient_name": 0.95,
                "medications": 0.90,
                "prescriber": 0.88
            },
            "processing_time": 4.2
        },
        "error_response": {
            "status": "error",
            "error_code": "INVALID_FILE_TYPE",
            "message": "File type not supported",
            "details": "Only PDF, PNG, JPG, and TIFF files are allowed"
        }
    }


@pytest.fixture
def temp_directory():
    """Fixture providing temporary directory"""
    temp_dir = Path(tempfile.mkdtemp())
    yield temp_dir
    if temp_dir.exists():
        shutil.rmtree(temp_dir)


@pytest.fixture
def sample_ocr_results():
    """Fixture providing sample OCR results for testing"""
    return {
        "high_confidence": {
            "text": "Patient Name: John Smith\nMedication: Lisinopril 10mg\nTake once daily",
            "confidence": 0.95,
            "word_confidences": [0.98, 0.96, 0.95, 0.97, 0.94, 0.93, 0.96, 0.95, 0.94]
        },
        "medium_confidence": {
            "text": "Patient Name: J0hn Smith\nMedication: Lisinopri1 10mg\nTake 0nce daily",
            "confidence": 0.75,
            "word_confidences": [0.98, 0.96, 0.65, 0.97, 0.94, 0.73, 0.96, 0.95, 0.70]
        },
        "low_confidence": {
            "text": "Pati3nt Nam3: J0hn 5mith\nM3dicati0n: Lis1n0pri1 1Omg\nTak3 0nc3 dai1y",
            "confidence": 0.45,
            "word_confidences": [0.48, 0.46, 0.35, 0.47, 0.44, 0.43, 0.46, 0.45, 0.40]
        }
    }


@pytest.fixture
def performance_benchmarks():
    """Fixture providing performance benchmark data"""
    return {
        "processing_time": {
            "single_page_pdf": 5.0,     # seconds
            "single_image": 3.0,        # seconds
            "prescription": 2.5,        # seconds
            "lab_report": 4.0           # seconds
        },
        "memory_usage": {
            "single_document": 250,     # MB
            "concurrent_documents": 100, # MB per document
            "peak_usage": 1000          # MB
        },
        "accuracy_targets": {
            "overall_accuracy": 0.90,
            "medication_names": 0.95,
            "numeric_values": 0.98,
            "patient_names": 0.92
        }
    }


@pytest.fixture(scope="session")
def test_database():
    """Fixture providing test database setup"""
    # This would set up a test database in a real implementation
    # For now, return mock database configuration
    return {
        "connection_string": "sqlite:///test_healthcare_ocr.db",
        "tables": ["patients", "prescriptions", "lab_results", "audit_logs"],
        "test_data_loaded": True
    }


class MockAPIClient:
    """Mock API client for testing external integrations"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session_token = None
    
    def authenticate(self, username: str, password: str) -> bool:
        """Mock authentication"""
        if username == "test_user" and password == "test_password":
            self.session_token = "mock_token_123456"
            return True
        return False
    
    def upload_document(self, file_path: Path, document_type: str) -> Dict[str, Any]:
        """Mock document upload"""
        return {
            "job_id": "mock_job_123",
            "status": "uploaded",
            "message": "Document uploaded successfully"
        }
    
    def get_processing_status(self, job_id: str) -> Dict[str, Any]:
        """Mock processing status check"""
        return {
            "job_id": job_id,
            "status": "completed",
            "progress": 1.0
        }
    
    def get_results(self, job_id: str) -> Dict[str, Any]:
        """Mock results retrieval"""
        return {
            "job_id": job_id,
            "extracted_data": {
                "document_type": "prescription",
                "text": "Mock extracted text"
            }
        }


@pytest.fixture
def mock_api_client():
    """Fixture providing mock API client"""
    return MockAPIClient()


if __name__ == "__main__":
    # Test fixture generation
    generator = TestDataGenerator()
    patient = generator.generate_patient_info()
    prescription = generator.generate_prescription_data(patient)
    lab_results = generator.generate_lab_results()
    
    print("Sample patient:", patient)
    print("Sample prescription:", prescription)
    print("Sample lab results:", lab_results)
    
    # Test image generation
    img_generator = DocumentImageGenerator()
    try:
        prescription_img = img_generator.create_prescription_image(prescription)
        print(f"Created prescription image: {prescription_img}")
        
        lab_img = img_generator.create_lab_report_image(patient, lab_results)
        print(f"Created lab report image: {lab_img}")
    finally:
        img_generator.cleanup()