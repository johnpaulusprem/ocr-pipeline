"""
Pytest configuration and shared fixtures for healthcare OCR testing

This file contains shared pytest fixtures and configuration used across
all test modules in the healthcare OCR testing framework.
"""

import asyncio
import tempfile
import pytest
import numpy as np
from pathlib import Path
from PIL import Image

@pytest.fixture(scope="session")
def event_loop():
    """Create an instance of the default event loop for the test session."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
async def ocr_orchestrator():
    """Provide OCROrchestrator instance for testing."""
    from ocr_service.core.orchestrator.main_orchestrator import OCROrchestrator
    orchestrator = OCROrchestrator()
    yield orchestrator
    if hasattr(orchestrator, 'shutdown'):
        await orchestrator.shutdown()


@pytest.fixture
async def parallel_processor():
    """Provide ParallelDocumentProcessor instance for testing."""
    from ocr_service.module.pipeline.parallel_document_processor import ParallelDocumentProcessor
    processor = ParallelDocumentProcessor()
    yield processor
    if hasattr(processor, 'cleanup'):
        processor.cleanup()


@pytest.fixture
async def unified_preprocessor():
    """Provide UnifiedPreprocessingOrchestrator instance for testing."""
    from ocr_service.core.preprocessing.unified_orchestrator import UnifiedPreprocessingOrchestrator
    preprocessor = UnifiedPreprocessingOrchestrator()
    yield preprocessor
    if hasattr(preprocessor, 'cleanup'):
        preprocessor.cleanup()


@pytest.fixture
def temp_dir():
    """Provide temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def sample_test_image():
    """Create a sample test image for OCR testing."""
    img = Image.new('RGB', (400, 300), color=(255, 255, 255))
    
    # Add some text-like content
    # In a real implementation, you'd draw actual text
    # For now, just return the basic image
    
    return np.array(img)


@pytest.fixture
def sample_prescription_image():
    """Create a sample prescription image."""
    img = Image.new('RGB', (600, 800), color=(255, 255, 255))
    # In real implementation, add prescription-like content
    return np.array(img)


@pytest.fixture
def sample_medical_documents(temp_dir):
    """Create sample medical document files for testing."""
    documents = []
    
    # Create different types of medical documents
    doc_types = ['prescription', 'lab_result', 'insurance_form']
    
    for i, doc_type in enumerate(doc_types):
        img = Image.new('RGB', (400 + i*50, 300 + i*40), color=(255, 255, 255))
        doc_path = temp_dir / f"{doc_type}_{i+1}.png"
        img.save(doc_path)
        documents.append({
            'path': doc_path,
            'type': doc_type,
            'expected_text': f"Sample {doc_type} document content"
        })
    
    return documents


@pytest.fixture
def test_ground_truth_data():
    """Provide ground truth data for accuracy testing."""
    return [
        {
            'document_type': 'prescription',
            'expected_text': 'Patient: John Doe\nMedication: Paracetamol 500mg\nDosage: Take twice daily',
            'expected_entities': {
                'patient_name': 'John Doe',
                'medication': 'Paracetamol',
                'dosage': '500mg',
                'frequency': 'twice daily'
            }
        },
        {
            'document_type': 'lab_result',
            'expected_text': 'Lab Report\nGlucose: 95 mg/dL\nReference Range: 70-100 mg/dL',
            'expected_entities': {
                'test_name': 'Glucose',
                'result_value': '95',
                'result_unit': 'mg/dL',
                'reference_range': '70-100 mg/dL'
            }
        }
    ]


@pytest.fixture
def performance_benchmarks():
    """Define performance benchmarks for testing."""
    return {
        'single_page_processing_time': 30.0,  # seconds
        'throughput_pages_per_second': 0.5,
        'memory_usage_mb': 512,
        'accuracy_threshold': 0.85,
        'confidence_threshold': 0.7
    }


@pytest.fixture
def compliance_requirements():
    """Define HIPAA compliance requirements for testing."""
    return {
        'audit_logging_required': True,
        'data_encryption_required': True,
        'access_control_required': True,
        'data_retention_days': 2555,  # 7 years
        'phi_protection_required': True,
        'breach_notification_required': True
    }


@pytest.fixture
def api_test_user():
    """Provide test user credentials for API testing."""
    return {
        'username': 'test_physician',
        'password': 'test_password',
        'role': 'physician',
        'permissions': ['read_documents', 'process_documents', 'view_results']
    }


# Pytest configuration
def pytest_configure(config):
    """Pytest configuration hook."""
    # Add custom markers
    config.addinivalue_line(
        "markers", "unit: mark test as a unit test"
    )
    config.addinivalue_line(
        "markers", "integration: mark test as an integration test"
    )
    config.addinivalue_line(
        "markers", "performance: mark test as a performance test"
    )
    config.addinivalue_line(
        "markers", "compliance: mark test as a compliance test"
    )
    config.addinivalue_line(
        "markers", "security: mark test as a security test"
    )
    config.addinivalue_line(
        "markers", "accuracy: mark test as an accuracy test"
    )
    config.addinivalue_line(
        "markers", "slow: mark test as slow running"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers based on file location."""
    for item in items:
        # Add markers based on test file location
        if "unit" in str(item.fspath):
            item.add_marker(pytest.mark.unit)
        elif "integration" in str(item.fspath):
            item.add_marker(pytest.mark.integration)
        elif "performance" in str(item.fspath):
            item.add_marker(pytest.mark.performance)
        elif "compliance" in str(item.fspath):
            item.add_marker(pytest.mark.compliance)
        elif "security" in str(item.fspath):
            item.add_marker(pytest.mark.security)
        elif "accuracy" in str(item.fspath):
            item.add_marker(pytest.mark.accuracy)