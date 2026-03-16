#!/usr/bin/env python3
"""
Simple script to process sample documents using the OCR system
"""

import sys
from pathlib import Path
import json
import time

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def main():
    # Paths
    input_dir = Path("input/samples")
    output_dir = Path("output/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find all supported files
    supported_extensions = {'.pdf', '.png', '.jpg', '.jpeg', '.tif', '.tiff', '.PDF', '.PNG', '.JPG', '.JPEG', '.HEIC', '.heic'}
    sample_files = []

    for ext in supported_extensions:
        sample_files.extend(input_dir.glob(f"*{ext}"))

    sample_files = sorted(set(sample_files))

    print(f"\nFound {len(sample_files)} sample documents")
    print("=" * 60)

    # Use basic Tesseract OCR
    import pytesseract
    from PIL import Image
    import cv2
    import numpy as np
    import fitz  # PyMuPDF

    # Configure Tesseract path
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

    results = []
    for i, file_path in enumerate(sample_files, 1):
        print(f"\n[{i}/{len(sample_files)}] Processing: {file_path.name}")
        start_time = time.time()

        try:
            # Handle HEIC images
            if file_path.suffix.lower() == '.heic':
                print(f"  Converting HEIC to image...")
                try:
                    from pillow_heif import register_heif_opener
                    register_heif_opener()

                    pil_image = Image.open(str(file_path))
                    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

                    # Convert to grayscale
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                    # Basic preprocessing
                    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

                    # OCR
                    text = pytesseract.image_to_string(gray)

                except Exception as heic_error:
                    print(f"  [X] HEIC conversion error: {heic_error}")
                    continue
            # Handle PDFs
            if file_path.suffix.lower() == '.pdf':
                print(f"  Converting PDF to images...")
                try:
                    # Open PDF with PyMuPDF
                    pdf_document = fitz.open(str(file_path))
                    print(f"  PDF has {len(pdf_document)} page(s)")

                    # Process all pages
                    all_text = []
                    for page_num in range(len(pdf_document)):
                        print(f"    Processing page {page_num + 1}/{len(pdf_document)}")
                        page = pdf_document[page_num]

                        # Convert page to image (pixmap)
                        pix = page.get_pixmap(dpi=300)

                        # Convert pixmap to PIL Image then to numpy array
                        img_data = pix.tobytes("ppm")
                        from io import BytesIO
                        pil_image = Image.open(BytesIO(img_data))
                        img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

                        # Convert to grayscale
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                        # Basic preprocessing
                        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

                        # OCR
                        page_text = pytesseract.image_to_string(gray)
                        all_text.append(page_text)

                    pdf_document.close()
                    text = "\n\n--- PAGE BREAK ---\n\n".join(all_text)

                except Exception as pdf_error:
                    print(f"  [X] PDF conversion error: {pdf_error}")
                    continue
            else:
                # Handle regular images
                img = cv2.imread(str(file_path))
                if img is None:
                    print(f"  [X] Failed to load image")
                    continue

                # Convert to grayscale
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

                # Basic preprocessing
                gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

                # OCR
                text = pytesseract.image_to_string(gray)

            elapsed = time.time() - start_time

            # Analyze content
            lines = [l.strip() for l in text.split('\n') if l.strip()]
            word_count = len(text.split())

            print(f"  [OK] Extracted {len(lines)} lines, {word_count} words in {elapsed:.2f}s")

            # Save result
            result = {
                'file_name': file_path.name,
                'file_path': str(file_path),
                'processing_time': elapsed,
                'text_length': len(text),
                'line_count': len(lines),
                'word_count': word_count,
                'raw_text': text,
                'preview': text[:500] if text else ''
            }

            results.append(result)

            # Save individual result
            output_file = output_dir / f"{file_path.stem}_result.json"
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            print(f"  Saved to: {output_file}")

        except Exception as e:
            print(f"  [X] Error: {e}")
            results.append({
                'file_name': file_path.name,
                'error': str(e)
            })

    # Save summary
    summary_file = output_dir / "processing_summary.json"
    summary = {
        'total_files': len(sample_files),
        'processed': len([r for r in results if 'error' not in r]),
        'failed': len([r for r in results if 'error' in r]),
        'results': results
    }

    with open(summary_file, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)
    print(f"Total files: {summary['total_files']}")
    print(f"Processed: {summary['processed']}")
    print(f"Failed: {summary['failed']}")
    print(f"Results saved to: {output_dir}")
    print(f"Summary: {summary_file}")

if __name__ == '__main__':
    main()
