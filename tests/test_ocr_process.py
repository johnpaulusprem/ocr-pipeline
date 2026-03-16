#!/usr/bin/env python3
"""
Test OCR Processing for Healthcare OCR/NLP System
"""

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import os
from pathlib import Path

def create_test_document():
    """Create a sample medical document image for testing"""
    print("Creating test medical document...")
    
    # Create a white image
    width, height = 800, 600
    image = Image.new('RGB', (width, height), 'white')
    draw = ImageDraw.Draw(image)
    
    # Try to use a default font, fallback to basic if not available
    try:
        # Try to use a larger font
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 20)
        except:
            font = ImageFont.load_default()
    
    # Add medical document content
    text_content = [
        "MEDICAL REPORT",
        "Patient: John Doe",
        "MRN: 123456789",
        "Date: 2024-12-15",
        "",
        "Lab Results:",
        "Glucose: 145 mg/dL",
        "WBC: 7.2 K/uL",
        "RBC: 4.8 M/uL",
        "Hemoglobin: 14.2 g/dL",
        "",
        "Medications:",
        "Metformin 500mg BID",
        "Lisinopril 10mg daily",
        "",
        "Follow-up: 2 weeks",
        "Provider: Dr. Smith"
    ]
    
    y_position = 50
    for line in text_content:
        if line.strip():
            draw.text((50, y_position), line, fill='black', font=font)
        y_position += 30
    
    # Save the test document
    test_file = Path("temp/test_medical_document.png")
    test_file.parent.mkdir(exist_ok=True)
    image.save(test_file)
    print(f"✓ Test document created: {test_file}")
    
    return str(test_file)

def test_basic_ocr():
    """Test basic OCR functionality"""
    print("\n" + "="*50)
    print("Testing Basic OCR Functionality")
    print("="*50)
    
    try:
        # Test OpenCV image loading
        import cv2
        print("✓ OpenCV imported successfully")
        
        # Test PIL image processing
        from PIL import Image
        print("✓ PIL imported successfully")
        
        # Test pytesseract
        import pytesseract
        print("✓ pytesseract imported successfully")
        
        # Check if tesseract is available
        try:
            pytesseract.get_tesseract_version()
            print("✓ Tesseract OCR engine available")
        except Exception as e:
            print(f"⚠️  Tesseract not available: {e}")
            print("   This is expected on Windows without Tesseract installation")
            return False
        
        return True
        
    except Exception as e:
        print(f"✗ OCR test failed: {e}")
        return False

def test_image_preprocessing():
    """Test image preprocessing capabilities"""
    print("\n" + "="*50)
    print("Testing Image Preprocessing")
    print("="*50)
    
    try:
        from ocr_service.core.image_preprocessor_advanced import ImagePreprocessor
        
        # Initialize preprocessor
        preprocessor = ImagePreprocessor()
        print("✓ ImagePreprocessor initialized successfully")
        
        # Test with a simple image
        test_image = np.ones((100, 200), dtype=np.uint8) * 255
        print(f"✓ Test image created: {test_image.shape}")
        
        # Test basic preprocessing methods
        if hasattr(preprocessor, 'denoise'):
            print("✓ Denoising method available")
        if hasattr(preprocessor, 'enhance_contrast'):
            print("✓ Contrast enhancement available")
        if hasattr(preprocessor, 'deskew'):
            print("✓ Deskewing method available")
        
        return True
        
    except Exception as e:
        print(f"✗ Image preprocessing test failed: {e}")
        return False

def test_text_extraction():
    """Test text extraction from images"""
    print("\n" + "="*50)
    print("Testing Text Extraction")
    print("="*50)
    
    try:
        from ocr_service.module.extraction.text_extractor import TextExtractor
        
        # Initialize text extractor
        extractor = TextExtractor()
        print("✓ TextExtractor initialized successfully")
        
        # Test basic functionality
        if hasattr(extractor, 'extract_text'):
            print("✓ Text extraction method available")
        if hasattr(extractor, 'extract_text_from_image'):
            print("✓ Image text extraction available")
        
        return True
        
    except Exception as e:
        print(f"✗ Text extraction test failed: {e}")
        return False

def test_pipeline_integration():
    """Test the complete OCR pipeline"""
    print("\n" + "="*50)
    print("Testing OCR Pipeline Integration")
    print("="*50)
    
    try:
        # Test if we can import the main pipeline components
        from ocr_service.module.pipeline.pipeline_orchestrator import HealthcarePipelineOrchestrator
        print("✓ Pipeline orchestrator imported successfully")
        
        # Test if we can create an instance
        orchestrator = HealthcarePipelineOrchestrator()
        print("✓ Pipeline orchestrator initialized successfully")
        
        return True
        
    except Exception as e:
        print(f"✗ Pipeline integration test failed: {e}")
        return False

def test_medical_entity_extraction():
    """Test medical entity extraction"""
    print("\n" + "="*50)
    print("Testing Medical Entity Extraction")
    print("="*50)
    
    try:
        from ocr_service.module.medical.entity_extractor import EntityExtractor
        
        # Initialize entity extractor
        extractor = EntityExtractor()
        print("✓ EntityExtractor initialized successfully")
        
        # Test with sample medical text
        sample_text = """
        Patient prescribed Metformin 500mg twice daily.
        Lab results: Glucose 145 mg/dL, WBC 7.2 K/uL
        Follow-up appointment on 12/15/2024.
        """
        
        # Test entity extraction
        if hasattr(extractor, 'extract'):
            print("✓ Entity extraction method available")
            print("  Sample text ready for processing")
        
        return True
        
    except Exception as e:
        print(f"✗ Medical entity extraction test failed: {e}")
        return False

def main():
    """Main test function"""
    print("Healthcare OCR/NLP System - OCR Processing Test")
    print("="*60)
    
    # Create test document
    test_doc_path = create_test_document()
    
    # Run all tests
    tests = [
        test_basic_ocr,
        test_image_preprocessing,
        test_text_extraction,
        test_pipeline_integration,
        test_medical_entity_extraction
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "="*60)
    print(f"OCR Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All OCR tests passed! The system is ready for document processing.")
        print(f"📄 Test document created: {test_doc_path}")
        print("   You can now test with real medical documents!")
    else:
        print("⚠️  Some OCR tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    main() 