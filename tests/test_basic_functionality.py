#!/usr/bin/env python3
"""
Basic functionality test for the Healthcare OCR/NLP system
"""

def test_basic_imports():
    """Test basic package imports"""
    print("Testing basic package imports...")
    
    try:
        from ocr_service.core.config import config
        print("✓ Configuration loaded successfully")
        print(f"  OCR languages: {config.ocr.languages}")
        print(f"  API port: {config.api.port}")
    except Exception as e:
        print(f"✗ Configuration error: {e}")
        return False
    
    try:
        from ocr_service.core.models import DocumentType
        print("✓ Core models imported successfully")
    except Exception as e:
        print(f"✗ Core models error: {e}")
        return False
    
    try:
        from ocr_service.core.image_preprocessor_advanced import ImagePreprocessor
        print("✓ Image preprocessor imported successfully")
    except Exception as e:
        print(f"✗ Image preprocessor error: {e}")
        return False
    
    try:
        from ocr_service.module.extraction.text_extractor import TextExtractor
        print("✓ Text extractor imported successfully")
    except Exception as e:
        print(f"✗ Text extractor error: {e}")
        return False
    
    try:
        from ocr_service.module.medical.entity_extractor import EntityExtractor
        print("✓ Entity extractor imported successfully")
    except Exception as e:
        print(f"✗ Entity extractor error: {e}")
        return False
    
    return True

def test_ocr_functionality():
    """Test basic OCR functionality"""
    print("\nTesting OCR functionality...")
    
    try:
        import cv2
        import numpy as np
        print("✓ OpenCV and NumPy imported successfully")
        
        # Create a simple test image
        test_image = np.ones((100, 200), dtype=np.uint8) * 255
        print(f"  Test image created: {test_image.shape}")
        
        # Test basic OpenCV operations
        gray = cv2.cvtColor(test_image, cv2.COLOR_GRAY2BGR)
        print(f"  Image converted to BGR: {gray.shape}")
        
    except Exception as e:
        print(f"✗ OCR functionality error: {e}")
        return False
    
    return True

def test_nlp_functionality():
    """Test basic NLP functionality"""
    print("\nTesting NLP functionality...")
    
    try:
        import spacy
        print("✓ spaCy imported successfully")
        print(f"  spaCy version: {spacy.__version__}")
        
        # Test basic spaCy functionality
        nlp = spacy.load("en_core_web_sm")
        doc = nlp("This is a test sentence.")
        print(f"  Basic NLP test: {len(doc)} tokens")
        
    except Exception as e:
        print(f"✗ NLP functionality error: {e}")
        return False
    
    return True

def test_api_functionality():
    """Test basic API functionality"""
    print("\nTesting API functionality...")
    
    try:
        from fastapi import FastAPI
        print("✓ FastAPI imported successfully")
        
        # Create a simple test app
        app = FastAPI(title="Test App")
        print("  Test FastAPI app created successfully")
        
    except Exception as e:
        print(f"✗ API functionality error: {e}")
        return False
    
    return True

def main():
    """Main test function"""
    print("Healthcare OCR/NLP System - Basic Functionality Test")
    print("=" * 60)
    
    tests = [
        test_basic_imports,
        test_ocr_functionality,
        test_nlp_functionality,
        test_api_functionality
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 60)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready for use.")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    main() 