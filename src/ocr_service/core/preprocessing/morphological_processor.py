"""
Morphological Processor for Healthcare OCR Character Repair and Cleanup
Specializes in repairing broken characters and cleaning up medical document artifacts
"""

import cv2
import numpy as np
import logging
from typing import Dict, List, Tuple, Optional, Any
from enum import Enum
from dataclasses import dataclass

class MorphOperation(Enum):
    """Morphological operations for text enhancement"""
    OPENING = "opening"
    CLOSING = "closing"
    EROSION = "erosion"
    DILATION = "dilation"
    GRADIENT = "gradient"
    TOPHAT = "tophat"
    BLACKHAT = "blackhat"

@dataclass
class MorphProcessingResult:
    """Result of morphological processing"""
    processed_image: np.ndarray
    operations_applied: List[str]
    character_repair_count: int
    noise_removal_count: int
    processing_time: float
    quality_improvement: float

class MorphologicalProcessor:
    """
    Advanced morphological processor for healthcare documents
    Focuses on character repair, noise removal, and text clarity enhancement
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

        # Predefined kernels for different operations
        self.kernels = {
            'dot_removal': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
            'line_repair': cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)),
            'character_repair': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            'noise_removal': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
            'text_thickening': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)),
            'gap_filling': cv2.getStructuringElement(cv2.MORPH_RECT, (2, 3)),
        }

    def process_for_healthcare_ocr(self, image: np.ndarray,
                                  document_type: str = "prescription") -> MorphProcessingResult:
        """
        Process image with healthcare-specific morphological operations

        Args:
            image: Binary input image (0 for text, 255 for background)
            document_type: Type of healthcare document

        Returns:
            MorphProcessingResult with enhanced image
        """
        import time

        start_time = time.time()
        original_image = image.copy()
        processed = image.copy()
        operations_applied = []

        # Ensure binary image
        if len(processed.shape) == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

        # Apply document-specific processing chain
        if document_type == "prescription":
            processed, ops = self._process_prescription(processed)
            operations_applied.extend(ops)

        elif document_type == "lab_report":
            processed, ops = self._process_lab_report(processed)
            operations_applied.extend(ops)

        elif document_type == "discharge_summary":
            processed, ops = self._process_discharge_summary(processed)
            operations_applied.extend(ops)

        else:
            # Generic medical document processing
            processed, ops = self._process_generic_medical(processed)
            operations_applied.extend(ops)

        # Calculate quality metrics
        char_repair_count = self._count_character_repairs(original_image, processed)
        noise_removal_count = self._count_noise_removal(original_image, processed)
        quality_improvement = self._calculate_quality_improvement(original_image, processed)

        processing_time = time.time() - start_time

        return MorphProcessingResult(
            processed_image=processed,
            operations_applied=operations_applied,
            character_repair_count=char_repair_count,
            noise_removal_count=noise_removal_count,
            processing_time=processing_time,
            quality_improvement=quality_improvement
        )

    def _process_prescription(self, image: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Process prescription documents with specific morphological operations"""

        processed = image.copy()
        operations = []

        # 1. Remove small noise (salt and pepper)
        processed = self._remove_small_noise(processed)
        operations.append("noise_removal")

        # 2. Repair broken characters (common in prescriptions)
        processed = self._repair_broken_characters(processed)
        operations.append("character_repair")

        # 3. Fill small gaps in characters (faded ink)
        processed = self._fill_character_gaps(processed)
        operations.append("gap_filling")

        # 4. Enhance thin strokes (handwritten text)
        processed = self._enhance_thin_strokes(processed)
        operations.append("stroke_enhancement")

        # 5. Remove table lines if present (but preserve text)
        processed = self._remove_table_lines_preserve_text(processed)
        operations.append("line_removal")

        return processed, operations

    def _process_lab_report(self, image: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Process lab reports with specific focus on numerical values"""

        processed = image.copy()
        operations = []

        # 1. Remove grid lines (common in lab reports)
        processed = self._remove_grid_lines(processed)
        operations.append("grid_removal")

        # 2. Enhance numerical characters
        processed = self._enhance_numerical_text(processed)
        operations.append("numerical_enhancement")

        # 3. Remove small artifacts
        processed = self._remove_small_noise(processed)
        operations.append("noise_removal")

        # 4. Repair broken characters
        processed = self._repair_broken_characters(processed)
        operations.append("character_repair")

        return processed, operations

    def _process_discharge_summary(self, image: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Process discharge summaries with focus on mixed text types"""

        processed = image.copy()
        operations = []

        # 1. Remove noise
        processed = self._remove_small_noise(processed)
        operations.append("noise_removal")

        # 2. Repair characters
        processed = self._repair_broken_characters(processed)
        operations.append("character_repair")

        # 3. Enhance form fields
        processed = self._enhance_form_fields(processed)
        operations.append("form_enhancement")

        # 4. Fill gaps
        processed = self._fill_character_gaps(processed)
        operations.append("gap_filling")

        return processed, operations

    def _process_generic_medical(self, image: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        """Generic medical document processing"""

        processed = image.copy()
        operations = []

        # Standard processing chain for medical documents
        processed = self._remove_small_noise(processed)
        operations.append("noise_removal")

        processed = self._repair_broken_characters(processed)
        operations.append("character_repair")

        processed = self._fill_character_gaps(processed)
        operations.append("gap_filling")

        return processed, operations

    def _remove_small_noise(self, image: np.ndarray) -> np.ndarray:
        """Remove small noise particles that can confuse OCR"""

        # Use opening to remove small noise (salt and pepper)
        kernel = self.kernels['noise_removal']
        cleaned = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)

        # Remove very small connected components
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(255 - cleaned)

        # Create output image
        output = cleaned.copy()

        # Remove components smaller than threshold
        min_area = 5  # pixels
        for i in range(1, num_labels):  # Skip background (label 0)
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_area:
                # Remove this component
                output[labels == i] = 255

        return output

    def _repair_broken_characters(self, image: np.ndarray) -> np.ndarray:
        """Repair broken or fragmented characters"""

        # Use closing to connect nearby character parts
        kernel = self.kernels['character_repair']
        repaired = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel)

        # Additional repair for horizontally broken characters
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 1))
        repaired = cv2.morphologyEx(repaired, cv2.MORPH_CLOSE, h_kernel)

        return repaired

    def _fill_character_gaps(self, image: np.ndarray) -> np.ndarray:
        """Fill small gaps within characters (common with faded text)"""

        # Use dilation followed by erosion to fill gaps
        kernel = self.kernels['gap_filling']

        # Dilate to fill gaps
        filled = cv2.dilate(image, kernel, iterations=1)

        # Erode back to original size
        filled = cv2.erode(filled, kernel, iterations=1)

        return filled

    def _enhance_thin_strokes(self, image: np.ndarray) -> np.ndarray:
        """Enhance thin strokes common in handwritten prescriptions"""

        # Light dilation to thicken thin strokes
        kernel = self.kernels['text_thickening']
        enhanced = cv2.dilate(image, kernel, iterations=1)

        return enhanced

    def _remove_table_lines_preserve_text(self, image: np.ndarray) -> np.ndarray:
        """Remove table lines while preserving text content"""

        # Detect horizontal lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        horizontal_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, horizontal_kernel)

        # Detect vertical lines
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))
        vertical_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, vertical_kernel)

        # Combine detected lines
        lines = cv2.addWeighted(horizontal_lines, 0.5, vertical_lines, 0.5, 0.0)

        # Remove lines from original image
        cleaned = cv2.addWeighted(image, 1.0, lines, -1.0, 255)

        return cleaned

    def _remove_grid_lines(self, image: np.ndarray) -> np.ndarray:
        """Remove grid lines common in lab reports"""

        # Detect and remove horizontal lines
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 1))
        h_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, h_kernel)

        # Detect and remove vertical lines
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 20))
        v_lines = cv2.morphologyEx(image, cv2.MORPH_OPEN, v_kernel)

        # Remove detected lines
        no_h_lines = cv2.subtract(image, h_lines)
        no_lines = cv2.subtract(no_h_lines, v_lines)

        return no_lines

    def _enhance_numerical_text(self, image: np.ndarray) -> np.ndarray:
        """Enhance numerical text common in lab values"""

        # Light erosion followed by dilation to clean up numerical characters
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))

        # Clean up
        cleaned = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel)

        # Slightly thicken for better OCR
        enhanced = cv2.dilate(cleaned, kernel, iterations=1)

        return enhanced

    def _enhance_form_fields(self, image: np.ndarray) -> np.ndarray:
        """Enhance text in form fields"""

        # Remove form field borders while preserving text
        # Use opening to remove thin rectangular borders
        border_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        cleaned = cv2.morphologyEx(image, cv2.MORPH_OPEN, border_kernel)

        return cleaned

    def _count_character_repairs(self, original: np.ndarray, processed: np.ndarray) -> int:
        """Count estimated character repairs made"""

        # Compare connected components before and after
        orig_components = cv2.connectedComponents(255 - original)[0] - 1
        proc_components = cv2.connectedComponents(255 - processed)[0] - 1

        # Estimate repairs as reduction in component count
        # (broken characters merged into single components)
        repairs = max(0, orig_components - proc_components)

        return repairs

    def _count_noise_removal(self, original: np.ndarray, processed: np.ndarray) -> int:
        """Count noise particles removed"""

        # Count small components removed
        orig_stats = cv2.connectedComponentsWithStats(255 - original)[2]
        proc_stats = cv2.connectedComponentsWithStats(255 - processed)[2]

        # Count small components (area < 10) in original vs processed
        orig_small = np.sum(orig_stats[1:, cv2.CC_STAT_AREA] < 10)  # Skip background
        proc_small = np.sum(proc_stats[1:, cv2.CC_STAT_AREA] < 10)

        noise_removed = max(0, orig_small - proc_small)

        return noise_removed

    def _calculate_quality_improvement(self, original: np.ndarray, processed: np.ndarray) -> float:
        """Calculate quality improvement score (0-1)"""

        try:
            # Calculate metrics that indicate better OCR readiness

            # 1. Component analysis - fewer small components is better
            orig_components = cv2.connectedComponents(255 - original)[0] - 1
            proc_components = cv2.connectedComponents(255 - processed)[0] - 1

            component_improvement = max(0, (orig_components - proc_components) / max(orig_components, 1))

            # 2. Edge quality - cleaner edges are better for OCR
            orig_edges = cv2.Canny(original, 50, 150)
            proc_edges = cv2.Canny(processed, 50, 150)

            orig_edge_density = np.sum(orig_edges > 0) / orig_edges.size
            proc_edge_density = np.sum(proc_edges > 0) / proc_edges.size

            edge_improvement = abs(proc_edge_density - orig_edge_density) / max(orig_edge_density, 0.01)
            edge_improvement = min(edge_improvement, 0.5)  # Cap at 0.5

            # 3. Text density consistency
            orig_text_ratio = np.sum(original == 0) / original.size
            proc_text_ratio = np.sum(processed == 0) / processed.size

            # Prefer slight increase in text density (filled gaps)
            density_improvement = max(0, (proc_text_ratio - orig_text_ratio)) * 2
            density_improvement = min(density_improvement, 0.3)  # Cap at 0.3

            # Combine improvements
            total_improvement = (
                component_improvement * 0.4 +
                edge_improvement * 0.3 +
                density_improvement * 0.3
            )

            return min(max(total_improvement, 0.0), 1.0)

        except Exception as e:
            self.logger.warning(f"Error calculating quality improvement: {e}")
            return 0.0

# Testing and validation functions
def test_morphological_processor():
    """Test the morphological processor"""

    processor = MorphologicalProcessor()
    print("Morphological Processor initialized successfully!")
    print(f"Available kernels: {list(processor.kernels.keys())}")
    print(f"Operations available: {[op.value for op in MorphOperation]}")

if __name__ == "__main__":
    test_morphological_processor()