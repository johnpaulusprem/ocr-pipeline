#!/usr/bin/env python3
"""
Extract text content directly from PDF pages using the OCR orchestrator
"""

import asyncio
import sys
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ocr_service.core.orchestrator.main_orchestrator import OCROrchestrator


async def extract_pdf_content():
    """Extract text content from all PDF pages"""
    pages_dir = Path('output/1_pages')
    
    if not pages_dir.exists():
        print('PDF pages directory not found')
        return
    
    page_files = sorted(list(pages_dir.glob('page_*.png')))
    
    if not page_files:
        print('No page images found')
        return
    
    # Initialize OCR orchestrator
    orchestrator = OCROrchestrator()
    
    print('EXTRACTING TEXT FROM PDF PAGES:')
    print('=' * 60)
    
    all_pages = []
    total_text = ""
    
    for i, page_file in enumerate(page_files):
        print(f'\nProcessing Page {i+1}: {page_file.name}')
        print('-' * 30)
        
        try:
            # Process page through OCR orchestrator
            result = await orchestrator.process_document(page_file)
            
            extracted_text = result.final_text or ""
            confidence = result.confidence_score
            
            print(f'Success: {result.success}')
            print(f'Confidence: {confidence:.2%}')
            print(f'Text Length: {len(extracted_text)} characters')
            print(f'Text Preview: {extracted_text[:200]}{"..." if len(extracted_text) > 200 else ""}')
            
            page_data = {
                'page_number': i + 1,
                'page_file': str(page_file),
                'success': result.success,
                'confidence': confidence,
                'text': extracted_text,
                'character_count': len(extracted_text),
                'processing_time': result.execution_time
            }
            
            all_pages.append(page_data)
            total_text += f"\n\n=== PAGE {i+1} ===\n\n{extracted_text}"
            
        except Exception as e:
            print(f'Error processing {page_file}: {e}')
            all_pages.append({
                'page_number': i + 1,
                'page_file': str(page_file),
                'success': False,
                'error': str(e),
                'text': '',
                'confidence': 0.0
            })
    
    # Create comprehensive output
    output_data = {
        'pdf_name': '1.pdf',
        'extraction_timestamp': str(asyncio.get_event_loop().time()),
        'total_pages': len(all_pages),
        'successful_pages': len([p for p in all_pages if p.get('success', False)]),
        'combined_text': total_text.strip(),
        'pages': all_pages,
        'summary': {
            'total_characters': sum(p.get('character_count', 0) for p in all_pages),
            'average_confidence': sum(p.get('confidence', 0) for p in all_pages) / len(all_pages) if all_pages else 0,
            'pages_with_content': len([p for p in all_pages if p.get('character_count', 0) > 10])
        }
    }
    
    # Save comprehensive results
    output_file = Path('output/1_pdf_comprehensive_extraction.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    # Also save just the text
    text_file = Path('output/1_pdf_extracted_text.txt')
    with open(text_file, 'w', encoding='utf-8') as f:
        f.write(total_text)
    
    print(f'\n\n' + '=' * 60)
    print('EXTRACTION COMPLETE')
    print('=' * 60)
    print(f'JSON Results: {output_file}')
    print(f'Text File: {text_file}')
    print(f'Total Pages: {output_data["total_pages"]}')
    print(f'Successful Pages: {output_data["successful_pages"]}')
    print(f'Total Characters: {output_data["summary"]["total_characters"]}')
    print(f'Average Confidence: {output_data["summary"]["average_confidence"]:.2%}')
    print(f'Pages with Content: {output_data["summary"]["pages_with_content"]}')
    
    # Show preview of combined text
    if output_data['combined_text']:
        print(f'\nCOMBINED TEXT PREVIEW:')
        print('-' * 30)
        print(output_data['combined_text'][:500])
        if len(output_data['combined_text']) > 500:
            print('...')
    
    await orchestrator.shutdown()


if __name__ == "__main__":
    # Ensure event loop for Windows compatibility
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
    
    asyncio.run(extract_pdf_content())