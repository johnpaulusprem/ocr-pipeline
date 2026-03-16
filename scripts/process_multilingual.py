#!/usr/bin/env python3
"""
Multilingual OCR Processing for Indian Healthcare Documents
Supports English + Indian languages (Hindi, Tamil, Telugu, Bengali, etc.)
"""

import sys
import subprocess
from pathlib import Path
from typing import List, Tuple, Optional
import cv2
import numpy as np
from PIL import Image

try:
    import pytesseract
except ImportError:
    print("[ERROR] pytesseract not installed")
    sys.exit(1)


def get_available_languages() -> List[str]:
    """Get list of available Tesseract languages"""
    try:
        result = subprocess.run(
            ['tesseract', '--list-langs'],
            capture_output=True,
            text=True,
            check=True
        )
        # Parse output to get language codes
        lines = result.stdout.strip().split('\n')
        langs = [line.strip() for line in lines if len(line.strip()) == 3]
        return langs
    except:
        # Fallback: try common location on Windows
        try:
            result = subprocess.run(
                [r'C:\Program Files\Tesseract-OCR\tesseract.exe', '--list-langs'],
                capture_output=True,
                text=True,
                check=True
            )
            lines = result.stdout.strip().split('\n')
            langs = [line.strip() for line in lines if len(line.strip()) == 3]
            return langs
        except:
            return ['eng']  # Minimum fallback


def detect_indian_language(text: str) -> Optional[str]:
    """
    Detect which Indian language might be present based on Unicode ranges
    Returns language code or None
    """
    # Unicode ranges for Indian scripts
    script_ranges = {
        'hin': (0x0900, 0x097F),  # Devanagari (Hindi/Marathi/Sanskrit)
        'ben': (0x0980, 0x09FF),  # Bengali
        'tam': (0x0B80, 0x0BFF),  # Tamil
        'tel': (0x0C00, 0x0C7F),  # Telugu
        'guj': (0x0A80, 0x0AFF),  # Gujarati
        'kan': (0x0C80, 0x0CFF),  # Kannada
        'mal': (0x0D00, 0x0D7F),  # Malayalam
        'pan': (0x0A00, 0x0A7F),  # Gurmukhi (Punjabi)
        'ori': (0x0B00, 0x0B7F),  # Oriya
        'urd': (0x0600, 0x06FF),  # Arabic (Urdu)
    }

    detected_scripts = {}
    for char in text:
        code_point = ord(char)
        for lang, (start, end) in script_ranges.items():
            if start <= code_point <= end:
                detected_scripts[lang] = detected_scripts.get(lang, 0) + 1

    if detected_scripts:
        # Return most frequent script
        return max(detected_scripts, key=detected_scripts.get)

    return None


def perform_ocr_multilingual(
    image_path: Path,
    language_combinations: List[str],
    verbose: bool = True
) -> Tuple[str, str, int]:
    """
    Perform OCR with multiple language combinations and return best result

    Returns:
        (text, best_language, confidence)
    """
    if verbose:
        print(f"\n  Trying language combinations: {language_combinations}")

    # Load and preprocess image
    if image_path.suffix.lower() == '.pdf':
        if verbose:
            print(f"  [WARNING] PDF detected, extracting text directly...")
        try:
            import fitz
            doc = fitz.open(str(image_path))
            text = ""
            for page in doc:
                text += page.get_text()
            doc.close()
            return text, 'pdf_text', len(text.split())
        except:
            pass

    # Handle HEIC
    if image_path.suffix.lower() == '.heic':
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
            pil_image = Image.open(str(image_path))
            img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        except ImportError:
            print("  [WARNING] pillow-heif not installed")
            return "", 'none', 0
    else:
        img = cv2.imread(str(image_path))

    if img is None:
        print(f"  [ERROR] Failed to load image")
        return "", 'none', 0

    # Preprocess
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # Try each language combination
    results = []

    for lang in language_combinations:
        if verbose:
            print(f"    Trying: {lang}...", end=' ')

        try:
            # Perform OCR
            text = pytesseract.image_to_string(gray, lang=lang)
            word_count = len(text.split())

            # Get confidence if possible
            try:
                data = pytesseract.image_to_data(gray, lang=lang, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if conf != '-1']
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            except:
                avg_confidence = 0

            if verbose:
                print(f"Words: {word_count}, Confidence: {avg_confidence:.1f}%")

            results.append({
                'text': text,
                'language': lang,
                'word_count': word_count,
                'confidence': avg_confidence
            })

        except Exception as e:
            if verbose:
                print(f"[FAILED] {e}")
            continue

    # Select best result based on word count and confidence
    if not results:
        return "", 'none', 0

    # Prefer results with more words and higher confidence
    best = max(results, key=lambda r: r['word_count'] * (1 + r['confidence'] / 100))

    if verbose:
        print(f"\n  [BEST] Language: {best['language']}, Words: {best['word_count']}, Confidence: {best['confidence']:.1f}%")

    return best['text'], best['language'], best['word_count']


def process_file_multilingual(file_path: Path, output_dir: Path):
    """Process a file with multilingual OCR support"""
    print(f"\n{'='*80}")
    print(f"Processing: {file_path.name}")
    print(f"{'='*80}")

    # Check available languages
    available_langs = get_available_languages()
    print(f"\n  Available Tesseract languages: {', '.join(available_langs)}")

    # Define language combinations to try
    # Priority: most common combinations first
    language_combinations = []

    # Check if Indian languages are available
    indian_langs_available = any(lang in available_langs for lang in ['hin', 'tam', 'tel', 'ben', 'guj', 'kan', 'mal', 'mar'])

    if indian_langs_available:
        if 'hin' in available_langs:
            language_combinations.append('eng+hin')  # Most common
        if 'tam' in available_langs:
            language_combinations.append('eng+tam')
        if 'tel' in available_langs:
            language_combinations.append('eng+tel')
        if 'ben' in available_langs:
            language_combinations.append('eng+ben')
        if 'mar' in available_langs:
            language_combinations.append('eng+mar')

    # Always try English as fallback
    if 'eng' in available_langs:
        language_combinations.append('eng')

    if not language_combinations:
        print(f"  [ERROR] No suitable languages available")
        print(f"  Please install Indian language packs using: install_indian_languages.ps1")
        return None

    # Perform OCR
    text, best_lang, word_count = perform_ocr_multilingual(
        file_path,
        language_combinations,
        verbose=True
    )

    if not text or word_count < 10:
        print(f"  [WARNING] Insufficient text extracted ({word_count} words)")
        return None

    # Save results
    output_file = output_dir / f"{file_path.stem}_multilingual.txt"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"File: {file_path.name}\n")
        f.write(f"Language used: {best_lang}\n")
        f.write(f"Word count: {word_count}\n")
        f.write(f"\n{'='*80}\n\n")
        f.write(text)

    print(f"\n  [OK] Saved to: {output_file}")

    # Detect if text contains Indian language characters
    detected_lang = detect_indian_language(text)
    if detected_lang:
        print(f"  [INFO] Detected Indian script: {detected_lang}")

    return {
        'file': file_path.name,
        'language': best_lang,
        'word_count': word_count,
        'output': str(output_file),
        'detected_script': detected_lang
    }


def main():
    """Process sample files with multilingual OCR"""
    print("="*80)
    print("Multilingual OCR Processing for Indian Healthcare Documents")
    print("="*80)

    input_dir = Path("input/samples")
    output_dir = Path("output/multilingual_ocr")

    if not input_dir.exists():
        print(f"[ERROR] Input directory not found: {input_dir}")
        return

    # Check available languages
    available_langs = get_available_languages()
    print(f"\nInstalled Tesseract languages: {', '.join(available_langs)}")

    # Check for Indian languages
    indian_langs = [lang for lang in available_langs if lang in ['hin', 'ben', 'tam', 'tel', 'guj', 'kan', 'mal', 'mar', 'pan', 'ori', 'urd', 'san']]

    if indian_langs:
        print(f"Indian languages available: {', '.join(indian_langs)}")
    else:
        print("\n[WARNING] No Indian language packs installed!")
        print("Run one of these to install:")
        print("  - install_hindi.bat (Quick: Hindi only)")
        print("  - install_indian_languages.ps1 (Complete: All Indian languages)")
        print("\nContinuing with English only...")

    # Find all document files
    files = [
        f for f in input_dir.glob("*")
        if f.is_file() and f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.pdf', '.heic']
    ]

    print(f"\nFound {len(files)} files to process\n")

    # Process files
    results = []
    for file_path in files:
        try:
            result = process_file_multilingual(file_path, output_dir)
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
        print(f"\nResults:")
        for r in results:
            detected = f" (contains {r['detected_script']})" if r['detected_script'] else ""
            print(f"  - {r['file']}: {r['word_count']} words using {r['language']}{detected}")

        # Language usage statistics
        lang_usage = {}
        for r in results:
            lang = r['language']
            lang_usage[lang] = lang_usage.get(lang, 0) + 1

        print(f"\nLanguage usage:")
        for lang, count in sorted(lang_usage.items(), key=lambda x: x[1], reverse=True):
            print(f"  - {lang}: {count} files")

    print(f"\n{'='*80}\n")


if __name__ == '__main__':
    main()
