#!/usr/bin/env python3
"""
Intelligent OCR Pipeline - Option 3: Hybrid Approach
Fast quality check -> Targeted preprocessing -> OCR with fallback
"""

import sys
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Dict
from dataclasses import dataclass

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from ocr_service.core.image_quality_analyzer import ImageQualityAnalyzer, QualityAnalysisResult, QualityIssue
from ocr_service.core.image_preprocessor_advanced import AdvancedImagePreprocessor

try:
    import pytesseract
except ImportError:
    print("[ERROR] pytesseract not installed")
    sys.exit(1)


@dataclass
class OCRResult:
    """Results from intelligent OCR pipeline"""
    text: str
    confidence: float
    word_count: int
    quality_score: float
    preprocessing_applied: bool
    issues_detected: list
    processing_path: str  # "direct" | "preprocessed" | "fallback"


class IntelligentOCRPipeline:
    """
    Intelligent OCR Pipeline with quality-based preprocessing decision

    Flow:
    1. Fast quality analysis (<1 sec)
    2. Decision gate: clean -> direct OCR | issues -> preprocess -> OCR
    3. Fallback: if confidence low, advanced preprocessing -> retry
    """

    def __init__(self, quality_threshold: float = 70, confidence_threshold: float = 60):
        """
        Args:
            quality_threshold: Below this, preprocessing is applied (0-100)
            confidence_threshold: Below this, fallback preprocessing is triggered (0-100)
        """
        self.quality_analyzer = ImageQualityAnalyzer()
        self.preprocessor = AdvancedImagePreprocessor()
        self.quality_threshold = quality_threshold
        self.confidence_threshold = confidence_threshold

    def process(
        self,
        image_path: str,
        language: str = 'eng+tam',
        save_intermediate: bool = False,
        output_dir: Optional[str] = None
    ) -> OCRResult:
        """
        Process image with intelligent quality-based pipeline

        Args:
            image_path: Path to input image
            language: Tesseract language string (e.g., 'eng', 'eng+tam')
            save_intermediate: Whether to save intermediate images
            output_dir: Directory to save intermediate results

        Returns:
            OCRResult with text, confidence, and processing details
        """
        print(f"\n{'='*80}")
        print(f"Intelligent OCR Pipeline")
        print(f"{'='*80}")
        print(f"Input: {Path(image_path).name}")
        print(f"Language: {language}")

        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Failed to load image: {image_path}")

        print(f"Image size: {image.shape[1]}x{image.shape[0]} pixels")

        # ========================================================================
        # STEP 1: Fast Quality Analysis (<1 second)
        # ========================================================================
        print(f"\n[STEP 1] Quality Analysis...")
        quality_result = self.quality_analyzer.analyze(image)

        print(f"  Quality Score: {quality_result.quality_score:.1f}/100")
        print(f"  Issues Detected: {len(quality_result.issues)}")
        for issue in quality_result.issues:
            detail = quality_result.issue_details.get(issue.value, '')
            print(f"    • {issue.value}: {detail}")

        if save_intermediate and output_dir:
            self._save_quality_visualization(image, quality_result, output_dir, image_path)

        # ========================================================================
        # STEP 2: Decision Gate
        # ========================================================================
        print(f"\n[STEP 2] Decision Gate...")

        if quality_result.quality_score >= self.quality_threshold:
            # Clean image - Direct OCR path
            print(f"  [OK] Quality score {quality_result.quality_score:.1f} >= {self.quality_threshold}")
            print(f"  -> Taking FAST PATH (Direct OCR)")

            text, confidence, word_count = self._perform_ocr(image, language)

            if confidence >= self.confidence_threshold:
                # Success!
                print(f"\n[SUCCESS] Direct OCR succeeded!")
                print(f"  Confidence: {confidence:.1f}%")
                print(f"  Words extracted: {word_count}")

                return OCRResult(
                    text=text,
                    confidence=confidence,
                    word_count=word_count,
                    quality_score=quality_result.quality_score,
                    preprocessing_applied=False,
                    issues_detected=[i.value for i in quality_result.issues],
                    processing_path="direct"
                )
            else:
                # OCR gave poor results despite good quality score
                # Fall through to preprocessing
                print(f"  [X] Low OCR confidence ({confidence:.1f}%) despite good quality")
                print(f"  -> Falling back to preprocessing")

        else:
            # Quality issues detected
            print(f"  [X] Quality score {quality_result.quality_score:.1f} < {self.quality_threshold}")
            print(f"  -> Taking PREPROCESSING PATH")

        # ========================================================================
        # STEP 3: Targeted Preprocessing
        # ========================================================================
        print(f"\n[STEP 3] Targeted Preprocessing...")
        print(f"  Applying fixes for: {[i.value for i in quality_result.issues]}")

        preprocessed_image = self.preprocessor.preprocess(image, quality_result.issues)

        if save_intermediate and output_dir:
            self._save_preprocessed_image(preprocessed_image, output_dir, image_path)

        # OCR on preprocessed image
        text, confidence, word_count = self._perform_ocr(preprocessed_image, language)

        if confidence >= self.confidence_threshold:
            # Success after preprocessing!
            print(f"\n[SUCCESS] Preprocessing + OCR succeeded!")
            print(f"  Confidence: {confidence:.1f}%")
            print(f"  Words extracted: {word_count}")

            return OCRResult(
                text=text,
                confidence=confidence,
                word_count=word_count,
                quality_score=quality_result.quality_score,
                preprocessing_applied=True,
                issues_detected=[i.value for i in quality_result.issues],
                processing_path="preprocessed"
            )

        # ========================================================================
        # STEP 4: Fallback - Advanced Preprocessing
        # ========================================================================
        print(f"\n[STEP 4] Fallback - Advanced Preprocessing...")
        print(f"  Previous confidence: {confidence:.1f}%")
        print(f"  Applying aggressive preprocessing...")

        # Apply all preprocessing techniques
        fallback_image = self._apply_fallback_preprocessing(image)

        if save_intermediate and output_dir:
            self._save_fallback_image(fallback_image, output_dir, image_path)

        # Final OCR attempt
        text_final, confidence_final, word_count_final = self._perform_ocr(fallback_image, language)

        # Use whichever result is better
        if confidence_final > confidence:
            print(f"\n[FALLBACK SUCCESS] Improved confidence: {confidence_final:.1f}%")
            return OCRResult(
                text=text_final,
                confidence=confidence_final,
                word_count=word_count_final,
                quality_score=quality_result.quality_score,
                preprocessing_applied=True,
                issues_detected=[i.value for i in quality_result.issues],
                processing_path="fallback"
            )
        else:
            print(f"\n[USING PREVIOUS] Fallback didn't improve (conf: {confidence_final:.1f}%)")
            return OCRResult(
                text=text,
                confidence=confidence,
                word_count=word_count,
                quality_score=quality_result.quality_score,
                preprocessing_applied=True,
                issues_detected=[i.value for i in quality_result.issues],
                processing_path="preprocessed"
            )

    def _perform_ocr(self, image: np.ndarray, language: str) -> Tuple[float, float, int]:
        """
        Perform OCR and return text, confidence, word count
        """
        try:
            # Extract text
            text = pytesseract.image_to_string(image, lang=language)

            # Get confidence
            try:
                data = pytesseract.image_to_data(image, lang=language, output_type=pytesseract.Output.DICT)
                confidences = [int(conf) for conf in data['conf'] if conf != '-1']
                avg_confidence = sum(confidences) / len(confidences) if confidences else 0
            except:
                avg_confidence = 0

            word_count = len(text.split())

            return text, avg_confidence, word_count

        except Exception as e:
            print(f"  [ERROR] OCR failed: {e}")
            return "", 0, 0

    def _apply_fallback_preprocessing(self, image: np.ndarray) -> np.ndarray:
        """
        Apply aggressive preprocessing for fallback
        """
        # Apply all techniques in sequence
        processed = image.copy()

        # Deskew
        processed = self.preprocessor.deskew(processed)

        # Remove shadow
        processed = self.preprocessor.remove_shadow(processed)

        # Enhance contrast
        processed = self.preprocessor.enhance_contrast(processed)

        # Denoise
        processed = self.preprocessor.denoise(processed)

        # Sharpen
        processed = self.preprocessor.sharpen(processed)

        # Adaptive threshold
        processed = self.preprocessor.adaptive_threshold(processed)

        return processed

    def _save_quality_visualization(self, image, quality_result, output_dir, image_path):
        """Save visualization of quality issues"""
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            vis = self.quality_analyzer.visualize_issues(image, quality_result)
            filename = f"{Path(image_path).stem}_quality_analysis.jpg"
            cv2.imwrite(str(output_path / filename), vis)
            print(f"  [SAVED] Quality visualization: {output_path / filename}")
        except Exception as e:
            print(f"  [ERROR] Failed to save quality visualization: {e}")

    def _save_preprocessed_image(self, image, output_dir, image_path):
        """Save preprocessed image"""
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            filename = f"{Path(image_path).stem}_preprocessed.jpg"
            cv2.imwrite(str(output_path / filename), image)
            print(f"  [SAVED] Preprocessed image: {output_path / filename}")
        except Exception as e:
            print(f"  [ERROR] Failed to save preprocessed image: {e}")

    def _save_fallback_image(self, image, output_dir, image_path):
        """Save fallback preprocessed image"""
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            filename = f"{Path(image_path).stem}_fallback.jpg"
            cv2.imwrite(str(output_path / filename), image)
            print(f"  [SAVED] Fallback image: {output_path / filename}")
        except Exception as e:
            print(f"  [ERROR] Failed to save fallback image: {e}")


def main():
    """Test intelligent pipeline with Tamil image"""
    import argparse

    parser = argparse.ArgumentParser(description='Intelligent OCR Pipeline')
    parser.add_argument('image', help='Path to image file')
    parser.add_argument('--lang', default='eng+tam', help='Tesseract language (default: eng+tam)')
    parser.add_argument('--save', action='store_true', help='Save intermediate images')
    parser.add_argument('--output', default='output/intelligent_ocr', help='Output directory for results')

    args = parser.parse_args()

    # Create pipeline
    pipeline = IntelligentOCRPipeline(
        quality_threshold=70,
        confidence_threshold=60
    )

    # Process image
    result = pipeline.process(
        args.image,
        language=args.lang,
        save_intermediate=args.save,
        output_dir=args.output
    )

    # Print results
    print(f"\n{'='*80}")
    print(f"FINAL RESULTS")
    print(f"{'='*80}")
    print(f"Processing Path: {result.processing_path.upper()}")
    print(f"Quality Score: {result.quality_score:.1f}/100")
    print(f"OCR Confidence: {result.confidence:.1f}%")
    print(f"Words Extracted: {result.word_count}")
    print(f"Preprocessing Applied: {'Yes' if result.preprocessing_applied else 'No'}")
    print(f"Issues Detected: {', '.join(result.issues_detected) if result.issues_detected else 'None'}")

    # Save text result
    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)
    text_file = output_path / f"{Path(args.image).stem}_result.txt"

    with open(text_file, 'w', encoding='utf-8') as f:
        f.write(f"Processing Path: {result.processing_path}\n")
        f.write(f"Quality Score: {result.quality_score:.1f}/100\n")
        f.write(f"OCR Confidence: {result.confidence:.1f}%\n")
        f.write(f"Words Extracted: {result.word_count}\n")
        f.write(f"Issues: {', '.join(result.issues_detected)}\n")
        f.write(f"\n{'='*80}\n\n")
        f.write(result.text)

    print(f"\n[SAVED] Results: {text_file}")
    print(f"{'='*80}\n")


if __name__ == '__main__':
    main()
