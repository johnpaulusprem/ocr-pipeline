"""
Debug script to see raw OCR text output
"""
import sys
sys.path.append('src')

import cv2
from pathlib import Path
from ocr_service.core.engines.tesseract_engine import TesseractEngine

def debug_text_extraction(image_path: str):
    """Extract and print raw OCR text"""
    print(f"Extracting text from: {image_path}")

    # Initialize Tesseract engine
    engine = TesseractEngine()

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return

    # Extract text
    result = engine.recognize_text(image)

    print("\n" + "="*80)
    print("RAW OCR TEXT:")
    print("="*80)
    print(result.text)
    print("="*80)
    print(f"Confidence: {result.confidence}")
    print("="*80)

    # Look for potential medication patterns
    lines = result.text.split('\n')
    print("\nLINES CONTAINING MEDICATION-LIKE PATTERNS:")
    print("-"*50)

    medication_keywords = ['tab', 'cap', 'syp', 'inj', 'mg', 'tablet', 'capsule', 'syrup', 'injection']

    for i, line in enumerate(lines, 1):
        line = line.strip()
        if line and any(keyword.lower() in line.lower() for keyword in medication_keywords):
            print(f"Line {i:2d}: {line}")

    print("-"*50)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        image_path = "output/1_pages/page_0001.png"

    debug_text_extraction(image_path)