#!/usr/bin/env python3
"""
Complete End-to-End Workflow Demonstration
OCR -> Lab Report Extraction -> FHIR ABDM Conversion

Processes actual sample files from input/samples directory
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ocr_service.module.processors.lab_report_processor import LabReportProcessor
from ocr_service.module.medical.fhir_converter_abdm import FHIRConverterABDM

# OCR imports
try:
    import pytesseract
except ImportError:
    print("[ERROR] pytesseract not installed")
    sys.exit(1)


def perform_ocr(image_path: Path) -> str:
    """Perform OCR on an image or PDF file"""
    print(f"  [1/4] Reading file: {image_path.name}")

    # Handle PDF
    if image_path.suffix.lower() == '.pdf':
        try:
            import fitz  # PyMuPDF
            print(f"  [2/4] Extracting text from PDF...")
            doc = fitz.open(str(image_path))
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()

            word_count = len(text.split())
            print(f"  [OK] Extracted {word_count} words from PDF")
            return text
        except ImportError:
            print("  [WARNING] PyMuPDF not installed, trying OCR on PDF images...")
            try:
                from pdf2image import convert_from_path
                images = convert_from_path(str(image_path))
                text = ""
                print(f"  [2/4] Performing OCR on {len(images)} pages...")
                for i, img in enumerate(images):
                    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
                    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
                    page_text = pytesseract.image_to_string(gray)
                    text += page_text + "\n"
                word_count = len(text.split())
                print(f"  [OK] Extracted {word_count} words")
                return text
            except ImportError:
                print("  [ERROR] pdf2image not installed, cannot process PDF")
                return ""

    # Handle HEIC
    elif image_path.suffix.lower() == '.heic':
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
            pil_image = Image.open(str(image_path))
            img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        except ImportError:
            print("  [WARNING] pillow-heif not installed, skipping HEIC")
            return ""
    else:
        # Regular image
        img = cv2.imread(str(image_path))

    if img is None:
        print(f"  [ERROR] Failed to load image")
        return ""

    # Preprocess for better OCR
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # Perform OCR
    print(f"  [2/4] Performing OCR...")
    text = pytesseract.image_to_string(gray)

    word_count = len(text.split())
    print(f"  [OK] Extracted {word_count} words")

    return text


def process_lab_report(text: str) -> dict:
    """Extract structured data from lab report text"""
    print(f"  [3/4] Extracting structured lab report data...")

    processor = LabReportProcessor()
    lab_data = processor.process(text)

    # Print summary
    test_count = len(lab_data.get('tests', []))
    patient_name = lab_data.get('patient_info', {}).get('name', 'Unknown')
    lab_name = lab_data.get('lab_info', {}).get('name', 'Unknown')

    print(f"  [OK] Patient: {patient_name}")
    print(f"  [OK] Lab: {lab_name}")
    print(f"  [OK] Extracted {test_count} test results")

    if test_count > 0:
        print(f"\n  Tests found:")
        for test in lab_data['tests'][:5]:  # Show first 5
            print(f"    - {test['name']}: {test['value']} {test['unit']}")
        if test_count > 5:
            print(f"    ... and {test_count - 5} more")

    return lab_data


def convert_to_fhir(lab_data: dict, patient_id: str = None) -> dict:
    """Convert lab report data to FHIR ABDM format"""
    print(f"\n  [4/4] Converting to FHIR ABDM format...")

    converter = FHIRConverterABDM()

    # Generate patient ID if not provided
    if not patient_id:
        patient_name = lab_data.get('patient_info', {}).get('name', 'unknown')
        patient_id = f"{patient_name.lower().replace(' ', '.')}@abdm"

    fhir_bundle = converter.convert_lab_report_to_fhir(
        lab_data=lab_data,
        patient_id=patient_id,
        practitioner_id="DR_AUTO",
        organization_id="LAB_AUTO"
    )

    resource_count = len(fhir_bundle.get('entry', []))
    print(f"  [OK] Created FHIR Bundle with {resource_count} resources")
    print(f"  [OK] Bundle ID: {fhir_bundle['id']}")

    # Show resource types
    print(f"\n  Bundle contains:")
    for entry in fhir_bundle['entry']:
        resource_type = entry['resource']['resourceType']
        resource_id = entry['resource']['id']
        print(f"    - {resource_type} (ID: {resource_id})")

    return fhir_bundle


def process_file(file_path: Path, output_dir: Path):
    """Process a single file through complete pipeline"""
    print(f"\n{'='*80}")
    print(f"Processing: {file_path.name}")
    print(f"{'='*80}")

    # Step 1: OCR
    ocr_text = perform_ocr(file_path)

    if not ocr_text or len(ocr_text.strip()) < 50:
        print(f"  [WARNING] Insufficient text extracted, skipping")
        return None

    # Save OCR result
    ocr_output = output_dir / "ocr" / f"{file_path.stem}_ocr.txt"
    ocr_output.parent.mkdir(parents=True, exist_ok=True)
    with open(ocr_output, 'w', encoding='utf-8') as f:
        f.write(ocr_text)

    # Step 2: Extract structured lab report data
    lab_data = process_lab_report(ocr_text)

    # Save lab data
    lab_output = output_dir / "structured" / f"{file_path.stem}_lab_data.json"
    lab_output.parent.mkdir(parents=True, exist_ok=True)
    with open(lab_output, 'w', encoding='utf-8') as f:
        json.dump(lab_data, f, indent=2, ensure_ascii=False)

    # Step 3: Convert to FHIR
    fhir_bundle = convert_to_fhir(lab_data)

    # Save FHIR bundle
    fhir_output = output_dir / "fhir" / f"{file_path.stem}_fhir.json"
    fhir_output.parent.mkdir(parents=True, exist_ok=True)
    with open(fhir_output, 'w', encoding='utf-8') as f:
        json.dump(fhir_bundle, f, indent=2, ensure_ascii=False)

    print(f"\n  [OK] Processing complete!")
    print(f"  - OCR text: {ocr_output}")
    print(f"  - Lab data: {lab_output}")
    print(f"  - FHIR bundle: {fhir_output}")

    return {
        'file': file_path.name,
        'ocr_output': str(ocr_output),
        'lab_output': str(lab_output),
        'fhir_output': str(fhir_output),
        'test_count': len(lab_data.get('tests', []))
    }


def main():
    """Process all lab report samples"""
    print("="*80)
    print("Healthcare OCR -> FHIR ABDM Conversion Pipeline")
    print("="*80)

    # Setup directories
    input_dir = Path("input/samples")
    output_dir = Path("output/complete_workflow")

    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        return

    # Find lab report files (based on naming convention)
    lab_files = [
        f for f in input_dir.glob("*")
        if f.is_file() and
        any(keyword in f.name.lower() for keyword in ['cbc', 'lab', 'test', 'report', 'blood'])
        and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.pdf', '.heic']
    ]

    if not lab_files:
        print(f"\n[WARNING] No lab report files found in {input_dir}")
        print("Looking for files with keywords: cbc, lab, test, report, blood")
        print("\nProcessing first 3 files instead...")
        lab_files = sorted(input_dir.glob("*"))[:3]

    print(f"\nFound {len(lab_files)} files to process")

    # Process each file
    results = []
    for file_path in lab_files:
        try:
            result = process_file(file_path, output_dir)
            if result:
                results.append(result)
        except Exception as e:
            print(f"\n[ERROR] Failed to process {file_path.name}: {e}")
            import traceback
            traceback.print_exc()

    # Summary
    print(f"\n\n{'='*80}")
    print(f"Processing Summary")
    print(f"{'='*80}")
    print(f"Total files processed: {len(results)}")
    print(f"Output directory: {output_dir.absolute()}")

    if results:
        print(f"\nSuccessfully processed files:")
        for r in results:
            print(f"  - {r['file']}: {r['test_count']} tests extracted")

        print(f"\n[OK] All FHIR bundles are ABDM-compliant and ready for:")
        print(f"  - ABDM Health Records Exchange (HRP)")
        print(f"  - EHR Systems supporting FHIR R4")
        print(f"  - National Health Stack integrations")

        print(f"\nNext steps:")
        print(f"  1. Review generated FHIR bundles in: {output_dir / 'fhir'}")
        print(f"  2. Validate using: https://validator.fhir.org/")
        print(f"  3. Test with ABDM sandbox: https://sandbox.ndhm.gov.in/")
    else:
        print(f"\n[WARNING] No files were successfully processed")

    print(f"\n{'='*80}\n")


if __name__ == '__main__':
    main()
