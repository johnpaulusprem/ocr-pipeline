#!/usr/bin/env python3
"""
Test script to verify all required packages are properly installed
"""

def test_imports():
    """Test importing all required packages"""
    print("Testing package imports...")
    
    # Test OCR and Image Processing
    try:
        import cv2
        print(f"✓ OpenCV: {cv2.__version__}")
    except ImportError as e:
        print(f"✗ OpenCV: {e}")
    
    try:
        import pytesseract
        print("✓ pytesseract")
    except ImportError as e:
        print(f"✗ pytesseract: {e}")
    
    try:
        import pdf2image
        print("✓ pdf2image")
    except ImportError as e:
        print(f"✗ pdf2image: {e}")
    
    try:
        import pdfplumber
        print("✓ pdfplumber")
    except ImportError as e:
        print(f"✗ pdfplumber: {e}")
    
    try:
        from PIL import Image
        print("✓ Pillow")
    except ImportError as e:
        print(f"✗ Pillow: {e}")
    
    # Test NLP and Machine Learning
    try:
        import transformers
        print(f"✓ transformers: {transformers.__version__}")
    except ImportError as e:
        print(f"✗ transformers: {e}")
    
    try:
        import torch
        print(f"✓ PyTorch: {torch.__version__}")
    except ImportError as e:
        print(f"✗ PyTorch: {e}")
    
    try:
        import spacy
        print(f"✓ spaCy: {spacy.__version__}")
    except ImportError as e:
        print(f"✗ spaCy: {e}")
    
    try:
        import scispacy
        print("✓ scispacy")
    except ImportError as e:
        print(f"✗ scispacy: {e}")
    
    try:
        import sklearn
        print(f"✓ scikit-learn: {sklearn.__version__}")
    except ImportError as e:
        print(f"✗ scikit-learn: {e}")
    
    try:
        import numpy
        print(f"✓ numpy: {numpy.__version__}")
    except ImportError as e:
        print(f"✗ numpy: {e}")
    
    # Test Web Framework and API
    try:
        import fastapi
        print(f"✓ FastAPI: {fastapi.__version__}")
    except ImportError as e:
        print(f"✗ FastAPI: {e}")
    
    try:
        import uvicorn
        print(f"✓ uvicorn: {uvicorn.__version__}")
    except ImportError as e:
        print(f"✗ uvicorn: {e}")
    
    try:
        import pydantic
        print(f"✓ pydantic: {pydantic.__version__}")
    except ImportError as e:
        print(f"✗ pydantic: {e}")
    
    # Test Data Processing
    try:
        import pandas
        print(f"✓ pandas: {pandas.__version__}")
    except ImportError as e:
        print(f"✗ pandas: {e}")
    
    try:
        import yaml
        print("✓ PyYAML")
    except ImportError as e:
        print(f"✗ PyYAML: {e}")
    
    print("\nImport test completed!")

if __name__ == "__main__":
    test_imports() 