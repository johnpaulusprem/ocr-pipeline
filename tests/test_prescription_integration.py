"""
Test script to validate prescription extractor integration with modular profiler
"""

import sys
import os
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_prescription_orchestrator_import():
    """Test if prescription orchestrator can be imported with new profiler"""
    print("[TEST] Testing prescription orchestrator import...")
    
    try:
        from ocr_service.core.orchestrator.prescription_orchestrator import EnhancedPrescriptionExtractor
        print("[PASS] EnhancedPrescriptionExtractor import successful")
        return True
        
    except Exception as e:
        print(f"[FAIL] Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_orchestrator_import():
    """Test if main orchestrator can be imported with new profiler"""
    print("\n[TEST] Testing main orchestrator import...")
    
    try:
        from ocr_service.core.orchestrator.main_orchestrator import OCROrchestrator
        print("[PASS] OCROrchestrator import successful")
        return True
        
    except Exception as e:
        print(f"[FAIL] Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_master_profiler_integration():
    """Test if master profiler is correctly integrated"""
    print("\n[TEST] Testing master profiler integration...")
    
    try:
        from ocr_service.core.orchestrator.main_orchestrator import OCROrchestrator
        from ocr_service.module.document_profiler.master_profiler import MasterProfiler, DocumentProfile
        
        # Create orchestrator (should initialize MasterProfiler internally)
        orchestrator = OCROrchestrator()
        print("[PASS] OCROrchestrator initialization successful")
        
        # Check if document_profiler is instance of MasterProfiler
        if isinstance(orchestrator.document_profiler, MasterProfiler):
            print("[PASS] MasterProfiler correctly integrated in orchestrator")
        else:
            print(f"[FAIL] Expected MasterProfiler, got {type(orchestrator.document_profiler)}")
            return False
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Integration test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_enhanced_extractor_initialization():
    """Test enhanced prescription extractor initialization"""
    print("\n[TEST] Testing enhanced prescription extractor initialization...")
    
    try:
        from ocr_service.core.orchestrator.prescription_orchestrator import EnhancedPrescriptionExtractor
        from ocr_service.module.document_profiler.master_profiler import MasterProfiler
        
        # Create extractor (should work with new profiler)
        extractor = EnhancedPrescriptionExtractor(
            input_dir="test_input",
            output_dir="test_output",
            enable_monitoring=False  # Disable monitoring for test
        )
        print("[PASS] EnhancedPrescriptionExtractor initialization successful")
        
        # Check if orchestrator has correct profiler
        if isinstance(extractor.orchestrator.document_profiler, MasterProfiler):
            print("[PASS] MasterProfiler correctly integrated in enhanced extractor")
        else:
            print(f"[FAIL] Expected MasterProfiler in extractor, got {type(extractor.orchestrator.document_profiler)}")
            return False
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Enhanced extractor initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_profile_api_compatibility():
    """Test if new DocumentProfile is compatible with existing code"""
    print("\n[TEST] Testing profile API compatibility...")
    
    try:
        from ocr_service.module.document_profiler.master_profiler import DocumentProfile, BasicDocumentInfo
        import cv2
        import numpy as np
        
        # Create a test image
        test_image_path = "test_prescription.png"
        img = np.ones((400, 600, 3), dtype=np.uint8) * 255  # White background
        cv2.rectangle(img, (50, 50), (550, 80), (0, 0, 0), -1)  # Header
        cv2.rectangle(img, (50, 150), (300, 180), (0, 0, 0), -1)  # Content
        cv2.imwrite(test_image_path, img)
        
        # Create basic document info
        basic_info = BasicDocumentInfo(
            file_path=test_image_path,
            image_dimensions=(600, 400),
            file_size=1000
        )
        
        # Create a minimal DocumentProfile
        profile = DocumentProfile(basic_info=basic_info)
        
        print("[PASS] DocumentProfile creation successful")
        
        # Test property access patterns used in prescription orchestrator
        quality_score = profile.quality.quality_score if profile.quality else 0
        document_type = profile.content.document_type.value if profile.content else 'unknown'
        detected_scripts = profile.language.detected_scripts if profile.language else []
        
        print("[PASS] Profile property access patterns work correctly")
        print(f"       Quality score: {quality_score}")
        print(f"       Document type: {document_type}")
        print(f"       Detected scripts: {detected_scripts}")
        
        # Cleanup
        Path(test_image_path).unlink()
        
        return True
        
    except Exception as e:
        print(f"[FAIL] Profile API compatibility test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run integration tests"""
    print("Starting prescription extractor integration tests...")
    
    tests = [
        ("Prescription Orchestrator Import", test_prescription_orchestrator_import),
        ("Main Orchestrator Import", test_orchestrator_import),
        ("Master Profiler Integration", test_master_profiler_integration),
        ("Enhanced Extractor Initialization", test_enhanced_extractor_initialization),
        ("Profile API Compatibility", test_profile_api_compatibility),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*60}")
        print(f"Running: {test_name}")
        print('='*60)
        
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
    
    print(f"\n{'='*60}")
    print(f"INTEGRATION TEST RESULTS: {passed}/{total} tests passed")
    print('='*60)
    
    if passed == total:
        print("[SUCCESS] All integration tests passed!")
        print("          The modular profiler is successfully integrated with the prescription extractor.")
        return True
    else:
        print("[WARNING] Some integration tests failed.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)