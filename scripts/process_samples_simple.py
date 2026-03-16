#!/usr/bin/env python3
"""
Simple script to process sample documents
Uses PyMuPDF text extraction (works without Tesseract for searchable PDFs)
"""

import sys
from pathlib import Path
import json
import time

def main():
    # Paths
    input_dir = Path("input/samples")
    output_dir = Path("output/processed_simple")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Import after setup
    import fitz  # PyMuPDF

    # Find all PDF files
    sample_files = sorted(input_dir.glob("*.pdf"))

    print(f"\nFound {len(sample_files)} PDF documents")
    print("=" * 60)
    print("Using PyMuPDF text extraction (for searchable PDFs)")
    print("=" * 60)

    results = []
    for i, file_path in enumerate(sample_files, 1):
        print(f"\n[{i}/{len(sample_files)}] Processing: {file_path.name}")
        start_time = time.time()

        try:
            # Open PDF with PyMuPDF
            pdf_document = fitz.open(str(file_path))
            print(f"  PDF has {len(pdf_document)} page(s)")

            # Extract text from all pages
            all_text = []
            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]
                page_text = page.get_text()
                all_text.append(page_text)

                # Show progress
                if page_text.strip():
                    print(f"    Page {page_num + 1}: Extracted {len(page_text)} characters")
                else:
                    print(f"    Page {page_num + 1}: No text found (might be scanned image)")

            pdf_document.close()
            text = "\n\n--- PAGE BREAK ---\n\n".join(all_text)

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
                'has_text': word_count > 10,  # Likely searchable if >10 words
                'raw_text': text,
                'preview': text[:1000] if text else ''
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
    searchable_pdfs = [r for r in results if 'has_text' in r and r['has_text']]
    scanned_pdfs = [r for r in results if 'has_text' in r and not r['has_text']]

    summary = {
        'total_files': len(sample_files),
        'processed': len([r for r in results if 'error' not in r]),
        'failed': len([r for r in results if 'error' in r]),
        'searchable_pdfs': len(searchable_pdfs),
        'scanned_pdfs': len(scanned_pdfs),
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
    print(f"Searchable PDFs: {summary['searchable_pdfs']}")
    print(f"Scanned PDFs (need OCR): {summary['scanned_pdfs']}")
    print(f"Results saved to: {output_dir}")
    print(f"Summary: {summary_file}")

if __name__ == '__main__':
    main()
