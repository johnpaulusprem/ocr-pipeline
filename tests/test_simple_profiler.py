"""
Simple test script for modular document profiler system
"""

import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_imports():
    """Test if we can import the new profiler components"""
    print("[TEST] Testing imports...")
    
    try:
        from ocr_service.module.document_profiler.master_profiler import MasterProfiler
        print("[PASS] MasterProfiler import successful")
        
        from ocr_service.module.profile_models import (
            DocumentProfile, BasicDocumentInfo, AnalysisDepth
        )
        print("[PASS] Profile models import successful")
        
        from ocr_service.module.document_profiler.analyzers import (
            QualityAnalyzer, ContentAnalyzer, LanguageAnalyzer
        )
        print("[PASS] Analyzers import successful")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Import failed: {e}")
        return False

def test_profiler_initialization():
    """Test profiler initialization"""
    print("\n[TEST] Testing profiler initialization...")
    
    try:
        from ocr_service.module.document_profiler.master_profiler import MasterProfiler
        
        # Test basic initialization
        profiler = MasterProfiler()
        print("[PASS] Basic profiler initialization successful")
        
        # Test with config
        config = {
            "default_depth": "standard",
            "quality": {"threshold": 0.7}
        }
        profiler_with_config = MasterProfiler(config)
        print("[PASS] Profiler initialization with config successful")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Profiler initialization failed: {e}")
        return False

def test_basic_document_info():
    """Test BasicDocumentInfo creation"""
    print("\n[TEST] Testing BasicDocumentInfo...")
    
    try:
        from ocr_service.module.profile_models import BasicDocumentInfo
        
        # Create a dummy file for testing
        test_file = Path("dummy_test.txt")
        test_file.write_text("test content")
        
        # Test BasicDocumentInfo creation
        basic_info = BasicDocumentInfo(
            file_path=str(test_file),
            image_dimensions=(800, 600),
            file_size=test_file.stat().st_size
        )
        
        print(f"[PASS] BasicDocumentInfo created: {basic_info.file_path}")
        print(f"       Dimensions: {basic_info.image_dimensions}")
        print(f"       File size: {basic_info.file_size}")
        
        # Cleanup
        test_file.unlink()
        
        return True
        
    except Exception as e:
        print(f"[FAIL] BasicDocumentInfo test failed: {e}")
        return False

def test_profile_models():
    """Test profile model enums and dataclasses"""
    print("\n[TEST] Testing profile models...")
    
    try:
        from ocr_service.module.profile_models import (
            DocumentType, LayoutType, QualityLevel, AnalysisDepth
        )
        
        # Test enums
        doc_type = DocumentType.PRESCRIPTION
        layout_type = LayoutType.STRUCTURED_FORM
        quality_level = QualityLevel.GOOD
        analysis_depth = AnalysisDepth.STANDARD
        
        print(f"[PASS] Document type: {doc_type.value}")
        print(f"[PASS] Layout type: {layout_type.value}")
        print(f"[PASS] Quality level: {quality_level.value}")
        print(f"[PASS] Analysis depth: {analysis_depth.value}")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Profile models test failed: {e}")
        return False

def main():
    """Run basic tests"""
    print("Starting basic profiler system tests...")
    
    tests = [
        ("Imports", test_imports),
        ("Profiler Initialization", test_profiler_initialization),
        ("BasicDocumentInfo", test_basic_document_info),
        ("Profile Models", test_profile_models),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running: {test_name}")
        print('='*50)
        
        try:
            if test_func():
                print(f"[PASS] {test_name}")
                passed += 1
            else:
                print(f"[FAIL] {test_name}")
        except Exception as e:
            print(f"[ERROR] {test_name} failed with exception: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n{'='*50}")
    print(f"RESULTS: {passed}/{total} tests passed")
    print('='*50)
    
    if passed == total:
        print("[SUCCESS] All basic tests passed!")
        return True
    else:
        print("[WARNING] Some tests failed.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)