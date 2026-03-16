"""
Test script for modular document profiler system
Validates the new component-based architecture
"""

import sys
import os
from pathlib import Path
import traceback

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

try:
    from ocr_service.module.document_profiler.master_profiler import MasterProfiler
    from ocr_service.module.profile_models import AnalysisDepth
    print("[PASS] Successfully imported MasterProfiler")
except ImportError as e:
    print(f"[FAIL] Import error: {e}")
    traceback.print_exc()
    sys.exit(1)

def test_basic_profile_creation():
    """Test basic profile creation"""
    print("\n[TEST] Testing basic profile creation...")
    
    # Create a test image file (if it doesn't exist, we'll create a simple one)
    test_image_path = "test_image.png"
    
    # Create a simple test image if it doesn't exist
    if not Path(test_image_path).exists():
        try:
            import cv2
            import numpy as np
            
            # Create a simple test image with some text-like patterns
            img = np.ones((400, 600, 3), dtype=np.uint8) * 255  # White background
            
            # Add some black rectangles to simulate text
            cv2.rectangle(img, (50, 50), (550, 80), (0, 0, 0), -1)
            cv2.rectangle(img, (50, 100), (300, 130), (0, 0, 0), -1)
            cv2.rectangle(img, (50, 150), (400, 180), (0, 0, 0), -1)
            cv2.rectangle(img, (50, 300), (200, 320), (0, 0, 0), -1)  # Signature area
            
            cv2.imwrite(test_image_path, img)
            print(f"✅ Created test image: {test_image_path}")
        except Exception as e:
            print(f"⚠️ Could not create test image: {e}")
            return False
    
    try:
        # Initialize master profiler
        profiler = MasterProfiler()
        print("✅ MasterProfiler initialized successfully")
        
        # Test basic profile
        print("Testing basic profile...")
        basic_profile = profiler.create_basic_profile(test_image_path)
        print(f"✅ Basic profile created - completeness: {basic_profile.analysis_completeness:.1%}")
        print(f"   Analyzers used: {basic_profile.analyzers_used}")
        print(f"   Analysis time: {basic_profile.total_analysis_time:.2f}s")
        
        # Test standard profile
        print("Testing standard profile...")
        standard_profile = profiler.create_standard_profile(test_image_path)
        print(f"✅ Standard profile created - completeness: {standard_profile.analysis_completeness:.1%}")
        print(f"   Analyzers used: {standard_profile.analyzers_used}")
        
        # Test comprehensive profile
        print("Testing comprehensive profile...")
        comprehensive_profile = profiler.create_comprehensive_profile(test_image_path)
        print(f"✅ Comprehensive profile created - completeness: {comprehensive_profile.analysis_completeness:.1%}")
        print(f"   Analyzers used: {comprehensive_profile.analyzers_used}")
        
        return True
        
    except Exception as e:
        print(f"❌ Profile creation failed: {e}")
        traceback.print_exc()
        return False

def test_profile_components():
    """Test individual profile components"""
    print("\n🧪 Testing profile components...")
    
    try:
        profiler = MasterProfiler()
        profile = profiler.create_comprehensive_profile("test_image.png")
        
        # Test basic info
        if profile.basic_info:
            print(f"✅ Basic info: {profile.basic_info.file_path}")
            print(f"   Dimensions: {profile.basic_info.image_dimensions}")
            print(f"   File size: {profile.basic_info.file_size} bytes")
        
        # Test quality analysis
        if profile.quality:
            print(f"✅ Quality analysis: {profile.quality.quality_level.value}")
            print(f"   Quality score: {profile.quality.quality_score:.1f}")
            print(f"   Processable: {profile.quality.is_processable}")
        
        # Test content analysis
        if profile.content:
            print(f"✅ Content analysis: {profile.content.document_type.value}")
            print(f"   Layout type: {profile.content.layout_type.value}")
            print(f"   Text density: {profile.content.text_density:.2f}")
        
        # Test language analysis
        if profile.language:
            print(f"✅ Language analysis: {profile.language.primary_language}")
            print(f"   Scripts: {profile.language.detected_scripts}")
        
        # Test geometry analysis
        if profile.geometry:
            print(f"✅ Geometry analysis: skew={profile.geometry.skew_angle:.1f}°")
            print(f"   Needs deskewing: {profile.geometry.needs_deskewing}")
        
        # Test medical analysis
        if profile.medical:
            print(f"✅ Medical analysis: complexity={profile.medical.medical_complexity}")
            print(f"   Has signatures: {profile.medical.has_signatures}")
        
        # Test processing recommendations
        if profile.processing:
            print(f"✅ Processing recommendations: {profile.processing.recommended_primary_engine}")
            print(f"   Preprocessing: {len(profile.processing.preprocessing_requirements)} steps")
            print(f"   Estimated time: {profile.processing.estimated_processing_time:.2f}s")
        
        return True
        
    except Exception as e:
        print(f"❌ Component testing failed: {e}")
        traceback.print_exc()
        return False

def test_profile_validation():
    """Test profile validation functionality"""
    print("\n🧪 Testing profile validation...")
    
    try:
        profiler = MasterProfiler()
        
        # Create profiles with different completeness levels
        basic_profile = profiler.create_basic_profile("test_image.png")
        comprehensive_profile = profiler.create_comprehensive_profile("test_image.png")
        
        # Validate profiles
        basic_validation = profiler.validate_profile(basic_profile)
        comprehensive_validation = profiler.validate_profile(comprehensive_profile)
        
        print(f"✅ Basic profile validation:")
        print(f"   Valid: {basic_validation['is_valid']}")
        print(f"   Completeness: {basic_validation['completeness']:.1%}")
        print(f"   Issues: {len(basic_validation['issues'])}")
        
        print(f"✅ Comprehensive profile validation:")
        print(f"   Valid: {comprehensive_validation['is_valid']}")
        print(f"   Completeness: {comprehensive_validation['completeness']:.1%}")
        print(f"   Issues: {len(comprehensive_validation['issues'])}")
        
        return True
        
    except Exception as e:
        print(f"❌ Validation testing failed: {e}")
        traceback.print_exc()
        return False

def test_profile_summary():
    """Test profile summary functionality"""
    print("\n🧪 Testing profile summary...")
    
    try:
        profiler = MasterProfiler()
        profile = profiler.create_comprehensive_profile("test_image.png")
        
        # Get profile summary
        summary = profile.summary_dict()
        
        print("✅ Profile summary:")
        for key, value in summary.items():
            print(f"   {key}: {value}")
        
        return True
        
    except Exception as e:
        print(f"❌ Summary testing failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all tests"""
    print("🚀 Starting modular profiler system tests...")
    
    tests = [
        ("Basic Profile Creation", test_basic_profile_creation),
        ("Profile Components", test_profile_components),
        ("Profile Validation", test_profile_validation),
        ("Profile Summary", test_profile_summary),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*60}")
        print(f"Running: {test_name}")
        print('='*60)
        
        try:
            if test_func():
                print(f"✅ {test_name} PASSED")
                passed += 1
            else:
                print(f"❌ {test_name} FAILED")
        except Exception as e:
            print(f"❌ {test_name} FAILED with exception: {e}")
            traceback.print_exc()
    
    print(f"\n{'='*60}")
    print(f"TEST RESULTS: {passed}/{total} tests passed")
    print('='*60)
    
    if passed == total:
        print("🎉 All tests passed! Modular profiler system is working correctly.")
        return True
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    
    # Clean up test image
    test_image_path = Path("test_image.png")
    if test_image_path.exists():
        test_image_path.unlink()
        print(f"🧹 Cleaned up test image: {test_image_path}")
    
    sys.exit(0 if success else 1)