"""
Compilation test for new document layout detection module.
Verifies all imports and basic instantiation work correctly.
"""

import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent
sys.path.insert(0, str(src_path))

print("=" * 60)
print("LAYOUT DETECTION MODULE - COMPILATION TEST")
print("=" * 60)

try:
    # Test 1: Import main module
    print("\n[Test 1] Importing main module...")
    from ocr_service.core.document_layout import (
        PDFProcessor,
        create_pdf_processor,
        PDFInfo,
        PDFType,
        PageImage,
        LayoutRegion,
        RegionType,
        LayoutDetectionResult
    )
    print("✓ Main module imports successful")

    # Test 2: Import models
    print("\n[Test 2] Importing models...")
    from ocr_service.core.document_layout.models import (
        PDFInfo, PDFType, PageImage, LayoutRegion,
        RegionType, LayoutDetectionResult, PageSplitResult
    )
    print("✓ Models import successful")

    # Test 3: Import layout detectors
    print("\n[Test 3] Importing layout detectors...")
    from ocr_service.core.document_layout.layout_detection import (
        BaseLayoutDetector,
        XYCutDetector,
        DocstrumDetector,
        HybridLayoutDetector,
        create_layout_detector
    )
    print("✓ Layout detectors import successful")

    # Test 4: Instantiate PDFProcessor
    print("\n[Test 4] Creating PDFProcessor...")
    processor = PDFProcessor(output_base_dir="test_output", image_dpi=300)
    print(f"✓ PDFProcessor created: output={processor.output_base_dir}, dpi={processor.image_dpi}")

    # Test 5: Create via factory
    print("\n[Test 5] Creating via factory function...")
    processor2 = create_pdf_processor(output_dir="test_output2", dpi=150)
    print(f"✓ Factory function works: dpi={processor2.image_dpi}")

    # Test 6: Instantiate layout detectors
    print("\n[Test 6] Creating layout detectors...")
    xycut = XYCutDetector(min_region_size=100)
    print(f"✓ XYCut detector: method={xycut.method_name}, speed={xycut.typical_speed_ms}ms")

    docstrum = DocstrumDetector(min_region_size=100, k_neighbors=5)
    print(f"✓ Docstrum detector: method={docstrum.method_name}, speed={docstrum.typical_speed_ms}ms")

    hybrid = HybridLayoutDetector(min_region_size=100)
    print(f"✓ Hybrid detector: method={hybrid.method_name}, speed={hybrid.typical_speed_ms}ms")

    # Test 7: Create via factory
    print("\n[Test 7] Creating layout detector via factory...")
    detector = create_layout_detector(min_region_size=150)
    print(f"✓ Layout detector factory works: {type(detector).__name__}")

    # Test 8: Test enum values
    print("\n[Test 8] Testing enum values...")
    for pdf_type in PDFType:
        print(f"  PDFType.{pdf_type.name} = {pdf_type.value}")

    for region_type in RegionType:
        print(f"  RegionType.{region_type.name} = {region_type.value}")

    print("\n" + "=" * 60)
    print("✓ ALL COMPILATION TESTS PASSED")
    print("=" * 60)
    print("\nModule structure:")
    print("  - pyt.core.document_layout")
    print("    ├── PDFProcessor (4-step API)")
    print("    ├── models (dataclasses)")
    print("    └── layout_detection")
    print("        ├── XYCutDetector (fast, ~80ms)")
    print("        ├── DocstrumDetector (robust, ~300ms)")
    print("        └── HybridLayoutDetector (auto-select)")
    print("\nReady for use!")

    sys.exit(0)

except ImportError as e:
    print(f"\n✗ Import Error: {e}")
    print("\nThis usually means:")
    print("  1. Missing dependencies (PyMuPDF, opencv-python, scipy, magic)")
    print("  2. Module path issue")
    print("  3. Syntax error in module files")
    sys.exit(1)

except Exception as e:
    print(f"\n✗ Unexpected Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
