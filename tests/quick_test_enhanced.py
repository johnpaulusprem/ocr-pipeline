#!/usr/bin/env python3
"""
Quick test of enhanced OCR improvements
"""

import cv2
import numpy as np
import pytesseract
import json
from datetime import datetime
import re

def enhance_image_for_prescription(image_path):
    """CPU-friendly prescription image enhancement"""
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Resize if too small
    h, w = gray.shape
    if h < 1200 or w < 1200:
        scale = max(1200/h, 1200/w, 1.5)
        new_w, new_h = int(w * scale), int(h * scale)
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    # Enhance contrast
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    
    # Apply sharpening
    kernel = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]])
    sharpened = cv2.filter2D(enhanced, -1, kernel)
    
    # Adaptive threshold for mixed content
    adaptive = cv2.adaptiveThreshold(sharpened, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2)
    
    # Otsu threshold for printed text
    _, otsu = cv2.threshold(sharpened, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Combine both
    combined = cv2.bitwise_or(adaptive, otsu)
    
    return combined

def extract_with_multiple_configs(image):
    """Try multiple Tesseract configurations"""
    configs = {
        'prescription_form': '--oem 1 --psm 4 -c preserve_interword_spaces=1',
        'mixed_content': '--oem 1 --psm 6',
        'single_column': '--oem 1 --psm 4',
        'default': '--oem 1 --psm 3'
    }
    
    results = {}
    for name, config in configs.items():
        try:
            text = pytesseract.image_to_string(image, config=config).strip()
            if text:
                results[name] = text
                print(f"SUCCESS {name}: {len(text)} chars extracted")
        except Exception as e:
            print(f"ERROR {name} failed: {e}")
    
    return results

def extract_prescription_entities(text):
    """Extract key prescription information"""
    entities = {
        'patient_info': [],
        'medications': [],
        'doctor_info': [],
        'dates': []
    }
    
    # Patient patterns
    patient_patterns = [
        r'Mr\.\s*([A-Z][A-Za-z\s]+)',
        r'NAME[:\s]*([A-Z][A-Za-z\s]+)',
        r'(\d+)\s*Years',
        r'(MALE|FEMALE)'
    ]
    
    # Medication patterns (enhanced for Indian prescriptions)
    med_patterns = [
        r'TAB\.\s*([A-Z][A-Z\s-]+)\s*(\d+\.?\d*\s*(?:mg|mcg))',
        r'(ATOCOR|CEFTUM|DULCOFLEX|SYNDOPA|LEVIPILL|DOXOLIN|DIGRAFT|MONTEK|RAZO|ALPRAX|SINAREST|BENADRYL)',
        r'([A-Z][A-Za-z]+)\s+(\d+\.?\d*\s*(?:mg|mcg|g|mL))'
    ]
    
    # Doctor patterns
    doctor_patterns = [
        r'Dr\.?\s*([A-Z][A-Za-z\s\.]+)',
        r'RegNo[:\s]*(\d+)'
    ]
    
    # Date patterns
    date_patterns = [
        r'(\d{1,2}/\d{1,2}/\d{4})',
        r'Next\s+review[:\s]*(\d{1,2}/\d{1,2}/\d{4})'
    ]
    
    # Extract entities
    for pattern in patient_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        entities['patient_info'].extend(matches)
    
    for pattern in med_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        entities['medications'].extend(matches)
    
    for pattern in doctor_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        entities['doctor_info'].extend(matches)
    
    for pattern in date_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        entities['dates'].extend(matches)
    
    return entities

def main():
    image_path = "input/WhatsApp Image 2025-08-25 at 21.33.59_68852c0c.jpg"
    
    print("Enhanced Prescription OCR Test")
    print("=" * 40)
    
    # Enhanced preprocessing
    print("Applying enhanced preprocessing...")
    enhanced_image = enhance_image_for_prescription(image_path)
    
    if enhanced_image is None:
        print("ERROR: Could not load image")
        return
    
    # Save preprocessed image
    cv2.imwrite("output/quick_test_preprocessed.png", enhanced_image)
    print("SUCCESS: Preprocessed image saved")
    
    # Try multiple OCR configurations
    print("\nTrying multiple OCR configurations...")
    ocr_results = extract_with_multiple_configs(enhanced_image)
    
    # Find best result
    best_config = max(ocr_results.keys(), key=lambda k: len(ocr_results[k])) if ocr_results else None
    
    if best_config:
        best_text = ocr_results[best_config]
        print(f"\nBEST RESULT from: {best_config}")
        print(f"Extracted {len(best_text)} characters")
        
        # Save best text
        with open("output/quick_test_extracted.txt", "w", encoding="utf-8") as f:
            f.write(best_text)
        
        # Extract entities
        print("\nExtracting medical entities...")
        entities = extract_prescription_entities(best_text)
        
        # Display results
        print("\nEXTRACTED INFORMATION:")
        print("-" * 30)
        
        if entities['patient_info']:
            print(f"Patient Info: {entities['patient_info']}")
        
        if entities['medications']:
            print(f"Medications ({len(entities['medications'])}):")
            for med in entities['medications']:
                if isinstance(med, tuple):
                    print(f"   - {med[0]} {med[1] if len(med) > 1 else ''}")
                else:
                    print(f"   - {med}")
        
        if entities['doctor_info']:
            print(f"Doctor Info: {entities['doctor_info']}")
        
        if entities['dates']:
            print(f"Dates: {entities['dates']}")
        
        # Save results
        results = {
            'processing_date': datetime.now().isoformat(),
            'best_config': best_config,
            'text_length': len(best_text),
            'extracted_text': best_text,
            'entities': entities,
            'all_configs_tried': list(ocr_results.keys())
        }
        
        with open("output/quick_test_results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        print("\nSUCCESS: Results saved to output/quick_test_results.json")
        
    else:
        print("ERROR: No text extracted with any configuration")

if __name__ == "__main__":
    main()