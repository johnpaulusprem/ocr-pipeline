#!/usr/bin/env python3
"""
Complete Pipeline: Quality-Based OCR -> Classification -> FHIR Conversion
Processes all files in input/samples with intelligent preprocessing
"""

import sys
import json
from pathlib import Path
import cv2
import numpy as np
from datetime import datetime

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ocr_service.core.image_quality_analyzer import ImageQualityAnalyzer
from ocr_service.core.image_preprocessor_advanced import AdvancedImagePreprocessor
from ocr_service.module.processors.lab_report_processor import LabReportProcessor
from ocr_service.module.medical.fhir_converter_abdm import FHIRConverterABDM

try:
    import pytesseract
except ImportError:
    print("[ERROR] pytesseract not installed")
    sys.exit(1)

try:
    import fitz  # PyMuPDF
    PYMUPDF_AVAILABLE = True
except ImportError:
    PYMUPDF_AVAILABLE = False
    print("[WARNING] PyMuPDF not installed, PDF text extraction limited")


class IntelligentBatchProcessor:
    """
    Process all documents with quality-based preprocessing + FHIR conversion
    """

    SUPPORTED_EXTENSIONS = {'.pdf', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.heic'}

    def __init__(self, quality_threshold: float = 70, confidence_threshold: float = 60):
        self.quality_analyzer = ImageQualityAnalyzer()
        self.preprocessor = AdvancedImagePreprocessor()
        self.lab_processor = LabReportProcessor()
        self.fhir_converter = FHIRConverterABDM()
        self.quality_threshold = quality_threshold
        self.confidence_threshold = confidence_threshold

    def process_all(self, input_dir: Path, output_dir: Path):
        """Process all supported files in input directory"""
        print("="*80)
        print("Intelligent OCR Pipeline - Batch Processing")
        print("="*80)
        print(f"Input: {input_dir}")
        print(f"Output: {output_dir}")
        print(f"Quality Threshold: {self.quality_threshold}")
        print(f"Confidence Threshold: {self.confidence_threshold}")

        # Find all supported files
        files = []
        for ext in self.SUPPORTED_EXTENSIONS:
            files.extend(input_dir.glob(f"*{ext}"))
            files.extend(input_dir.glob(f"*{ext.upper()}"))

        files = sorted(set(files))
        print(f"\nFound {len(files)} files to process")

        # Create output directories
        (output_dir / "ocr").mkdir(parents=True, exist_ok=True)
        (output_dir / "structured").mkdir(parents=True, exist_ok=True)
        (output_dir / "fhir").mkdir(parents=True, exist_ok=True)
        (output_dir / "preprocessed").mkdir(parents=True, exist_ok=True)

        results = []
        for i, file_path in enumerate(files, 1):
            print(f"\n{'='*80}")
            print(f"[{i}/{len(files)}] Processing: {file_path.name}")
            print("="*80)

            try:
                result = self.process_single_file(file_path, output_dir)
                results.append(result)
            except Exception as e:
                print(f"[ERROR] Failed: {e}")
                import traceback
                traceback.print_exc()
                results.append({
                    'file': file_path.name,
                    'success': False,
                    'error': str(e)
                })

        # Print summary
        self._print_summary(results, output_dir)

        return results

    def process_single_file(self, file_path: Path, output_dir: Path) -> dict:
        """Process a single file through the complete pipeline"""

        # Step 1: Load and analyze image/PDF
        print("\n[STEP 1] Loading document...")

        if file_path.suffix.lower() == '.pdf':
            text, images = self._process_pdf(file_path)
            if images:
                # Use first page image for quality analysis
                image = images[0]
            else:
                image = None
        else:
            image = self._load_image(file_path)
            text = None

        if image is None and not text:
            return {'file': file_path.name, 'success': False, 'error': 'Failed to load'}

        # Step 2: Quality analysis (for images)
        quality_score = 100
        issues = []
        preprocessing_applied = False
        processing_path = "direct"

        if image is not None:
            print("\n[STEP 2] Quality Analysis...")
            quality_result = self.quality_analyzer.analyze(image)
            quality_score = quality_result.quality_score
            issues = [i.value for i in quality_result.issues]

            print(f"  Quality Score: {quality_score:.1f}/100")
            print(f"  Issues: {issues if issues else 'None'}")

            # Step 3: Decision gate
            print("\n[STEP 3] Decision Gate...")

            if quality_score >= self.quality_threshold:
                print(f"  [OK] Quality score >= {self.quality_threshold}")
                print(f"  -> Taking FAST PATH (Direct OCR)")
                ocr_image = image
            else:
                print(f"  [X] Quality score < {self.quality_threshold}")
                print(f"  -> Taking PREPROCESSING PATH")

                # Apply targeted preprocessing
                ocr_image = self.preprocessor.preprocess(image, quality_result.issues)
                preprocessing_applied = True
                processing_path = "preprocessed"

                # Save preprocessed image
                preproc_path = output_dir / "preprocessed" / f"{file_path.stem}_preprocessed.jpg"
                cv2.imwrite(str(preproc_path), ocr_image)
                print(f"  [SAVED] Preprocessed: {preproc_path.name}")

        # Step 4: OCR
        print("\n[STEP 4] OCR Extraction...")

        if text is None or len(text.strip()) < 50:
            # Need to do OCR
            if image is not None:
                text, confidence = self._perform_ocr(ocr_image if 'ocr_image' in dir() else image)
                print(f"  OCR Confidence: {confidence:.1f}%")

                # Fallback if confidence is low
                if confidence < self.confidence_threshold and not preprocessing_applied:
                    print(f"  [X] Low confidence, applying fallback preprocessing...")
                    fallback_image = self._apply_fallback_preprocessing(image)
                    text_fallback, conf_fallback = self._perform_ocr(fallback_image)

                    if conf_fallback > confidence:
                        text = text_fallback
                        confidence = conf_fallback
                        processing_path = "fallback"
                        print(f"  [OK] Fallback improved to {confidence:.1f}%")
            else:
                confidence = 0
        else:
            confidence = 90  # Assume good confidence for PDF text extraction
            print(f"  [OK] Text extracted from PDF directly")

        word_count = len(text.split()) if text else 0
        print(f"  Words extracted: {word_count}")

        # Save OCR text
        ocr_path = output_dir / "ocr" / f"{file_path.stem}_ocr.txt"
        with open(ocr_path, 'w', encoding='utf-8') as f:
            f.write(text or "")

        if not text or word_count < 10:
            return {
                'file': file_path.name,
                'success': False,
                'error': 'Insufficient text extracted',
                'word_count': word_count
            }

        # Step 5: Extract structured data
        print("\n[STEP 5] Extracting structured data...")
        lab_data = self.lab_processor.process(text)

        test_count = len(lab_data.get('tests', []))
        patient_name = lab_data.get('patient_info', {}).get('name', 'Unknown')

        print(f"  Patient: {patient_name}")
        print(f"  Tests found: {test_count}")

        # Save structured data
        struct_path = output_dir / "structured" / f"{file_path.stem}_structured.json"
        with open(struct_path, 'w', encoding='utf-8') as f:
            json.dump(lab_data, f, indent=2, ensure_ascii=False)

        # Step 6: Convert to FHIR
        print("\n[STEP 6] Converting to FHIR...")
        fhir_bundle = self.fhir_converter.convert_lab_report_to_fhir(lab_data)

        resource_count = len(fhir_bundle.get('entry', []))
        bundle_id = fhir_bundle.get('id', 'unknown')

        print(f"  Bundle ID: {bundle_id}")
        print(f"  Resources: {resource_count}")

        # Save FHIR bundle
        fhir_path = output_dir / "fhir" / f"{file_path.stem}_fhir.json"
        with open(fhir_path, 'w', encoding='utf-8') as f:
            json.dump(fhir_bundle, f, indent=2, ensure_ascii=False)

        print(f"\n[SUCCESS] Processing complete!")
        print(f"  - OCR: {ocr_path.name}")
        print(f"  - Structured: {struct_path.name}")
        print(f"  - FHIR: {fhir_path.name}")

        return {
            'file': file_path.name,
            'success': True,
            'quality_score': quality_score,
            'issues': issues,
            'processing_path': processing_path,
            'preprocessing_applied': preprocessing_applied,
            'word_count': word_count,
            'test_count': test_count,
            'fhir_resources': resource_count
        }

    def _load_image(self, file_path: Path) -> np.ndarray:
        """Load image from file"""
        if file_path.suffix.lower() == '.heic':
            try:
                from pillow_heif import register_heif_opener
                from PIL import Image
                register_heif_opener()
                pil_image = Image.open(str(file_path))
                return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            except ImportError:
                print("  [WARNING] pillow-heif not installed for HEIC support")
                return None
        else:
            return cv2.imread(str(file_path))

    def _process_pdf(self, file_path: Path) -> tuple:
        """Process PDF file, return (text, list of page images)"""
        text = ""
        images = []

        if PYMUPDF_AVAILABLE:
            try:
                doc = fitz.open(str(file_path))

                # Extract text
                for page in doc:
                    text += page.get_text()

                # Convert pages to images for quality analysis
                for page_num in range(min(len(doc), 3)):  # First 3 pages
                    page = doc[page_num]
                    pix = page.get_pixmap(dpi=150)
                    img_data = pix.tobytes("ppm")

                    from io import BytesIO
                    from PIL import Image
                    pil_image = Image.open(BytesIO(img_data))
                    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                    images.append(img)

                doc.close()
                print(f"  [OK] PDF: {len(doc)} pages, {len(text.split())} words from text layer")

            except Exception as e:
                print(f"  [WARNING] PDF processing error: {e}")

        return text, images

    def _perform_ocr(self, image: np.ndarray, language: str = 'eng') -> tuple:
        """Perform OCR and return (text, confidence)"""
        try:
            text = pytesseract.image_to_string(image, lang=language)

            try:
                data = pytesseract.image_to_data(image, lang=language, output_type=pytesseract.Output.DICT)
                confidences = [int(c) for c in data['conf'] if c != '-1' and str(c).lstrip('-').isdigit()]
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            except:
                avg_confidence = 50

            return text, avg_confidence
        except Exception as e:
            print(f"  [ERROR] OCR failed: {e}")
            return "", 0

    def _apply_fallback_preprocessing(self, image: np.ndarray) -> np.ndarray:
        """Apply aggressive preprocessing for fallback"""
        processed = image.copy()

        processed = self.preprocessor.deskew(processed)
        processed = self.preprocessor.remove_shadow(processed)
        processed = self.preprocessor.enhance_contrast(processed)
        processed = self.preprocessor.denoise(processed)
        processed = self.preprocessor.sharpen(processed)
        processed = self.preprocessor.adaptive_threshold(processed)

        return processed

    def _print_summary(self, results: list, output_dir: Path):
        """Print processing summary"""
        print("\n" + "="*80)
        print("PROCESSING SUMMARY")
        print("="*80)

        successful = [r for r in results if r.get('success')]
        failed = [r for r in results if not r.get('success')]

        print(f"Total files: {len(results)}")
        print(f"Successful: {len(successful)}")
        print(f"Failed: {len(failed)}")

        if successful:
            print(f"\nSuccessful files:")
            for r in successful:
                path = r.get('processing_path', 'unknown')
                tests = r.get('test_count', 0)
                fhir = r.get('fhir_resources', 0)
                print(f"  - {r['file']}: {tests} tests, {fhir} FHIR resources [{path}]")

        if failed:
            print(f"\nFailed files:")
            for r in failed:
                print(f"  - {r['file']}: {r.get('error', 'Unknown error')}")

        print(f"\nOutput directory: {output_dir.absolute()}")
        print("="*80)


def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Intelligent OCR Pipeline - Batch Processing')
    parser.add_argument('--input', '-i', default='input/samples', help='Input directory')
    parser.add_argument('--output', '-o', default='output/intelligent_batch', help='Output directory')
    parser.add_argument('--quality-threshold', '-q', type=float, default=70, help='Quality threshold (0-100)')
    parser.add_argument('--confidence-threshold', '-c', type=float, default=60, help='OCR confidence threshold (0-100)')

    args = parser.parse_args()

    processor = IntelligentBatchProcessor(
        quality_threshold=args.quality_threshold,
        confidence_threshold=args.confidence_threshold
    )

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        sys.exit(1)

    results = processor.process_all(input_dir, output_dir)

    # Save summary
    summary_path = output_dir / "processing_summary.json"
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'input_directory': str(input_dir),
            'output_directory': str(output_dir),
            'quality_threshold': args.quality_threshold,
            'confidence_threshold': args.confidence_threshold,
            'results': results
        }, f, indent=2)

    print(f"\n[SAVED] Summary: {summary_path}")


if __name__ == '__main__':
    main()
