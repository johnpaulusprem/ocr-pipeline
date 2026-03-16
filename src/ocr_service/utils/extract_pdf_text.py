#!/usr/bin/env python3
"""
Extract and aggregate text from PDF page OCR results
"""

import json
import os
from pathlib import Path


def extract_pdf_text():
    """Extract text from all PDF page results and create combined output"""
    output_dir = Path('output')
    
    # Find all page extraction results
    page_files = list(output_dir.glob('page_*_extracted.json'))
    
    if not page_files:
        print('No page extraction results found')
        return
    
    print('EXTRACTED TEXT FROM PDF PAGES:')
    print('=' * 80)
    
    all_text_content = []
    
    for page_file in sorted(page_files):
        print(f'\n{page_file.name}:')
        print('-' * 40)
        
        try:
            with open(page_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Extract text content
            extracted_text = data.get('extracted_text', '')
            confidence = data.get('confidence', 0.0)
            medications = data.get('medications', [])
            
            print(f'Confidence: {confidence:.2%}')
            print(f'Text Length: {len(extracted_text)} characters')
            print(f'Medications Found: {len(medications)}')
            
            if medications:
                print('Medications:')
                for med in medications:
                    print(f'  - {med.get("name", "Unknown")}: {med.get("dosage", "N/A")}')
            
            print(f'\nExtracted Text:')
            print(extracted_text[:800] + ('...' if len(extracted_text) > 800 else ''))
            
            all_text_content.append({
                'page': page_file.name,
                'text': extracted_text,
                'confidence': confidence,
                'medications': medications
            })
            
        except Exception as e:
            print(f'Error reading {page_file.name}: {e}')
    
    # Aggregate all medications
    all_medications = []
    for page in all_text_content:
        all_medications.extend(page.get('medications', []))
    
    # Create combined output
    combined_output = {
        'pdf_name': '1.pdf',
        'total_pages': len(all_text_content),
        'combined_text': '\n\n--- PAGE BREAK ---\n\n'.join([page['text'] for page in all_text_content]),
        'all_medications': all_medications,
        'pages': all_text_content,
        'processing_summary': {
            'avg_confidence': sum(page['confidence'] for page in all_text_content) / len(all_text_content) if all_text_content else 0,
            'total_characters': sum(len(page['text']) for page in all_text_content),
            'successful_pages': len([page for page in all_text_content if page['confidence'] > 0.5]),
            'total_medications': len(all_medications)
        }
    }
    
    # Save combined results
    output_file = output_dir / '1_pdf_complete_extraction.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(combined_output, f, indent=2, ensure_ascii=False)
    
    print(f'\n\nCOMBINED RESULTS SAVED TO: {output_file}')
    print('=' * 80)
    print(f'SUMMARY:')
    print(f'   Total Pages: {combined_output["total_pages"]}')
    print(f'   Average Confidence: {combined_output["processing_summary"]["avg_confidence"]:.2%}')
    print(f'   Total Characters: {combined_output["processing_summary"]["total_characters"]}')
    print(f'   Successful Pages: {combined_output["processing_summary"]["successful_pages"]}')
    print(f'   Total Medications: {combined_output["processing_summary"]["total_medications"]}')
    
    # Show first 500 characters of combined text
    print(f'\nCOMBINED TEXT PREVIEW:')
    print('-' * 40)
    print(combined_output['combined_text'][:800])
    if len(combined_output['combined_text']) > 800:
        print('...')


if __name__ == "__main__":
    extract_pdf_text()