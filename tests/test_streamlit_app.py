#!/usr/bin/env python3
"""
Test script for Streamlit application components
"""

def test_imports():
    """Test if all required modules can be imported"""
    print("Testing Streamlit app imports...")
    
    try:
        import streamlit as st
        print("✅ Streamlit imported successfully")
    except ImportError as e:
        print(f"❌ Streamlit import failed: {e}")
        return False
    
    try:
        import cv2
        print("✅ OpenCV imported successfully")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✅ NumPy imported successfully")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        from PIL import Image
        print("✅ PIL imported successfully")
    except ImportError as e:
        print(f"❌ PIL import failed: {e}")
        return False
    
    try:
        import pytesseract
        print("✅ pytesseract imported successfully")
    except ImportError as e:
        print(f"❌ pytesseract import failed: {e}")
        return False
    
    return True

def test_ocr_functionality():
    """Test OCR functionality"""
    print("\nTesting OCR functionality...")
    
    try:
        # Test with a simple image
        import numpy as np
        import cv2
        
        # Create a test image
        test_image = np.ones((100, 200), dtype=np.uint8) * 255
        print("✅ Test image created successfully")
        
        # Test OCR processing
        from streamlit_app import process_image_with_enhanced_ocr
        
        # Convert to RGB format (PIL format)
        test_image_rgb = cv2.cvtColor(test_image, cv2.COLOR_GRAY2RGB)
        
        result = process_image_with_enhanced_ocr(test_image_rgb)
        print("✅ OCR processing function works")
        
        return True
        
    except Exception as e:
        print(f"❌ OCR functionality test failed: {e}")
        return False

def test_file_operations():
    """Test file operations"""
    print("\nTesting file operations...")
    
    try:
        from pathlib import Path
        
        # Test directory creation
        test_dir = Path("test_temp")
        test_dir.mkdir(exist_ok=True)
        print("✅ Directory creation works")
        
        # Test file writing
        test_file = test_dir / "test.txt"
        with open(test_file, 'w') as f:
            f.write("Test content")
        print("✅ File writing works")
        
        # Test file reading
        with open(test_file, 'r') as f:
            content = f.read()
        print("✅ File reading works")
        
        # Cleanup
        test_file.unlink()
        test_dir.rmdir()
        print("✅ Cleanup successful")
        
        return True
        
    except Exception as e:
        print(f"❌ File operations test failed: {e}")
        return False

def main():
    """Main test function"""
    print("Streamlit Application Component Tests")
    print("="*50)
    
    tests = [
        test_imports,
        test_ocr_functionality,
        test_file_operations
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "="*50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Streamlit app is ready to use.")
        print("\nTo launch the app:")
        print("1. Double-click 'launch_streamlit_app.bat' (Windows)")
        print("2. Or run: streamlit run streamlit_app.py")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    main() 