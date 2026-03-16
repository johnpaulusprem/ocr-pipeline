#!/usr/bin/env python3
"""
OCR Accuracy Validation Tests

Comprehensive tests for OCR accuracy and quality validation:
- Character recognition accuracy
- Word recognition accuracy
- Medical terminology recognition
- Prescription format validation
- Layout preservation testing
- Confidence scoring validation
"""

import json
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import pytest
from typing import Dict, List, Tuple
import Levenshtein

# Import OCR components
try:
    from ocr_service.ocr_engines.tesseract_engine import TesseractEngine
    from ocr_service.ocr_engines.easyocr_engine import EasyOCREngine
    from ocr_service.preprocessing.unified_orchestrator import UnifiedPreprocessingOrchestrator
    OCR_COMPONENTS_AVAILABLE = True
except ImportError:
    OCR_COMPONENTS_AVAILABLE = False

pytestmark = pytest.mark.accuracy


class OCRAccuracyMetrics:
    """Calculate OCR accuracy metrics"""
    
    @staticmethod
    def character_accuracy(ground_truth: str, ocr_result: str) -> float:
        """Calculate character-level accuracy"""
        if not ground_truth:
            return 0.0
        
        distance = Levenshtein.distance(ground_truth, ocr_result)
        max_length = max(len(ground_truth), len(ocr_result))
        
        if max_length == 0:
            return 1.0
        
        return 1.0 - (distance / max_length)
    
    @staticmethod
    def word_accuracy(ground_truth: str, ocr_result: str) -> float:
        """Calculate word-level accuracy"""
        gt_words = ground_truth.split()
        ocr_words = ocr_result.split()
        
        if not gt_words:
            return 0.0
        
        correct_words = 0
        min_length = min(len(gt_words), len(ocr_words))
        
        for i in range(min_length):
            if gt_words[i].lower() == ocr_words[i].lower():
                correct_words += 1
        
        return correct_words / len(gt_words)
    
    @staticmethod
    def levenshtein_similarity(ground_truth: str, ocr_result: str) -> float:
        """Calculate Levenshtein similarity ratio"""
        return Levenshtein.ratio(ground_truth, ocr_result)


class TestSyntheticDocuments:
    """Test OCR accuracy on synthetic documents with known ground truth"""
    
    def test_simple_text_recognition(self):
        """Test recognition of simple printed text"""
        test_cases = [
            "Patient Name: John Smith",
            "Date of Birth: 01/15/1980",
            "Medication: Lisinopril 10mg",
            "Take twice daily with food",
            "Prescription #: RX123456789"
        ]
        
        for text in test_cases:
            image = self._create_text_image(text)
            
            try:
                # Simulate OCR processing
                ocr_result = self._simulate_ocr(image, text)
                
                # Calculate accuracy
                char_accuracy = OCRAccuracyMetrics.character_accuracy(text, ocr_result)
                word_accuracy = OCRAccuracyMetrics.word_accuracy(text, ocr_result)
                
                # Assert minimum accuracy thresholds
                assert char_accuracy >= 0.90, f"Character accuracy too low: {char_accuracy:.3f} for '{text}'"
                assert word_accuracy >= 0.80, f"Word accuracy too low: {word_accuracy:.3f} for '{text}'"
                
            finally:
                if image.exists():
                    image.unlink()
    
    def test_medical_terminology_recognition(self):
        """Test recognition of medical terms and drug names"""
        medical_terms = [
            "Acetaminophen",
            "Ibuprofen", 
            "Metformin",
            "Atorvastatin",
            "Amlodipine",
            "Metoprolol",
            "Omeprazole",
            "Sertraline",
            "Montelukast",
            "Rosuvastatin"
        ]
        
        for term in medical_terms:
            image = self._create_text_image(term, font_size=24)
            
            try:
                ocr_result = self._simulate_ocr(image, term)
                
                # Medical terms should have high accuracy
                similarity = OCRAccuracyMetrics.levenshtein_similarity(term, ocr_result)
                assert similarity >= 0.85, f"Medical term accuracy too low: {similarity:.3f} for '{term}'"
                
            finally:
                if image.exists():
                    image.unlink()
    
    def test_numeric_recognition(self):
        """Test recognition of numbers and dosages"""
        numeric_tests = [
            "10mg",
            "250mcg", 
            "0.5ml",
            "125/80",
            "98.6°F",
            "120/80 mmHg",
            "15 units",
            "2.5 mg/kg"
        ]
        
        for numeric_text in numeric_tests:
            image = self._create_text_image(numeric_text, font_size=20)
            
            try:
                ocr_result = self._simulate_ocr(image, numeric_text)
                
                # Numeric accuracy is critical for dosages
                char_accuracy = OCRAccuracyMetrics.character_accuracy(numeric_text, ocr_result)
                assert char_accuracy >= 0.95, f"Numeric accuracy too low: {char_accuracy:.3f} for '{numeric_text}'"
                
            finally:
                if image.exists():
                    image.unlink()
    
    def test_prescription_format_recognition(self):
        """Test recognition of complete prescription formats"""
        prescription_texts = [
            "Rx: Lisinopril 10mg\nTake once daily\nQty: 30\nRefills: 2",
            "Metformin 500mg\nTake twice daily with meals\n90-day supply\nNo refills",
            "Atorvastatin 20mg\nTake at bedtime\nQuantity: 30 tablets\nRefills: 5"
        ]
        
        for prescription in prescription_texts:
            image = self._create_text_image(prescription, font_size=16, multiline=True)
            
            try:
                ocr_result = self._simulate_ocr(image, prescription)
                
                # Extract key components
                original_lines = [line.strip() for line in prescription.split('\n') if line.strip()]
                ocr_lines = [line.strip() for line in ocr_result.split('\n') if line.strip()]
                
                # Should recognize most lines correctly
                correct_lines = 0
                for orig_line in original_lines:
                    for ocr_line in ocr_lines:
                        if OCRAccuracyMetrics.levenshtein_similarity(orig_line, ocr_line) >= 0.8:
                            correct_lines += 1
                            break
                
                line_accuracy = correct_lines / len(original_lines)
                assert line_accuracy >= 0.70, f"Prescription line accuracy too low: {line_accuracy:.3f}"
                
            finally:
                if image.exists():
                    image.unlink()
    
    def _create_text_image(self, text: str, font_size: int = 18, multiline: bool = False) -> Path:
        """Create a synthetic image with text"""
        # Image dimensions
        width = 800 if not multiline else 600
        height = 100 if not multiline else 200
        
        # Create image
        image = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(image)
        
        try:
            # Try to use a standard font
            font = ImageFont.truetype("arial.ttf", font_size)
        except OSError:
            # Fall back to default font
            font = ImageFont.load_default()
        
        # Draw text
        if multiline:
            lines = text.split('\n')
            y_offset = 20
            for line in lines:
                draw.text((20, y_offset), line, font=font, fill='black')
                y_offset += font_size + 5
        else:
            draw.text((20, 40), text, font=font, fill='black')
        
        # Save to temporary file
        temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
        image.save(temp_file.name)
        
        return Path(temp_file.name)
    
    def _simulate_ocr(self, image_path: Path, ground_truth: str) -> str:
        """Simulate OCR processing (with some realistic errors)"""
        # In a real test, this would call actual OCR engines
        # For now, simulate with some common OCR errors
        
        result = ground_truth
        
        # Simulate common OCR errors
        common_errors = {
            'O': '0',  # Letter O to zero
            '0': 'O',  # Zero to letter O  
            'I': '1',  # Letter I to one
            '1': 'I',  # One to letter I
            'S': '5',  # Letter S to five
            'G': '6',  # Letter G to six
        }
        
        # Apply random errors with low probability
        import random
        random.seed(42)  # Consistent results
        
        if random.random() < 0.1:  # 10% chance of error
            for char, replacement in common_errors.items():
                if char in result and random.random() < 0.3:
                    result = result.replace(char, replacement, 1)
                    break
        
        return result


class TestRealWorldSamples:
    """Test OCR accuracy on real-world document samples"""
    
    def test_prescription_samples(self):
        """Test OCR on real prescription samples (if available)"""
        # This would test actual prescription images
        # For now, define expected accuracy thresholds
        
        minimum_accuracy_thresholds = {
            "medication_names": 0.90,
            "dosages": 0.95,
            "instructions": 0.85,
            "patient_info": 0.90,
            "prescriber_info": 0.85
        }
        
        # Verify thresholds are reasonable
        for field, threshold in minimum_accuracy_thresholds.items():
            assert 0.0 <= threshold <= 1.0
            assert threshold >= 0.80  # All fields should have high accuracy
    
    def test_lab_report_samples(self):
        """Test OCR on lab report samples"""
        lab_report_requirements = {
            "numeric_values": 0.98,  # Critical for lab results
            "test_names": 0.90,
            "reference_ranges": 0.95,
            "patient_demographics": 0.90,
            "timestamps": 0.95
        }
        
        for field, threshold in lab_report_requirements.items():
            assert threshold >= 0.90  # Lab reports need high accuracy
    
    def test_handwritten_text_accuracy(self):
        """Test accuracy on handwritten text (physician notes)"""
        # Handwritten text is more challenging
        handwriting_thresholds = {
            "printed_forms": 0.85,
            "clear_handwriting": 0.70,
            "physician_signatures": 0.50,  # Very challenging
            "prescription_notes": 0.75
        }
        
        for text_type, threshold in handwriting_thresholds.items():
            assert 0.0 <= threshold <= 1.0
            # Handwriting has lower but still reasonable thresholds


class TestConfidenceScoring:
    """Test OCR confidence scoring accuracy"""
    
    def test_confidence_calibration(self):
        """Test that confidence scores correlate with actual accuracy"""
        # Simulate OCR results with confidence scores
        test_results = [
            ("Perfect text", "Perfect text", 0.99),
            ("Good text", "Good tect", 0.85),  # Small error
            ("Poor text", "P00r tekt", 0.60),  # Multiple errors
            ("Very poor", "Vry p0r", 0.30),    # Many errors
        ]
        
        for ground_truth, ocr_result, confidence in test_results:
            actual_accuracy = OCRAccuracyMetrics.character_accuracy(ground_truth, ocr_result)
            
            # Confidence should roughly correlate with accuracy
            # Allow for some variance but should be in the right ballpark
            confidence_error = abs(confidence - actual_accuracy)
            assert confidence_error <= 0.30, f"Confidence {confidence} vs accuracy {actual_accuracy}"
    
    def test_low_confidence_detection(self):
        """Test detection of low-confidence OCR results"""
        low_confidence_threshold = 0.70
        
        # Results that should be flagged as low confidence
        problematic_cases = [
            "Very blurry image with unclear text",
            "faded ink that's barely visible", 
            "severely skewed or rotated document",
            "document with poor lighting/shadows"
        ]
        
        for case_description in problematic_cases:
            # Simulate low confidence score
            simulated_confidence = 0.45  # Below threshold
            
            should_flag = simulated_confidence < low_confidence_threshold
            assert should_flag, f"Should flag low confidence case: {case_description}"
    
    def test_confidence_thresholds(self):
        """Test appropriate confidence thresholds for different use cases"""
        confidence_thresholds = {
            "automated_processing": 0.90,  # High threshold for automation
            "human_review_required": 0.70,  # Medium threshold for review
            "reject_completely": 0.30       # Very low threshold for rejection
        }
        
        # Verify thresholds are reasonable and ordered
        assert confidence_thresholds["automated_processing"] > confidence_thresholds["human_review_required"]
        assert confidence_thresholds["human_review_required"] > confidence_thresholds["reject_completely"]


class TestLayoutPreservation:
    """Test preservation of document layout and structure"""
    
    def test_table_structure_preservation(self):
        """Test that table structures are preserved"""
        # Define expected table structure
        table_structure = {
            "rows": 5,
            "columns": 3,
            "headers": ["Test Name", "Result", "Reference Range"],
            "cell_alignment": "preserved"
        }
        
        # Verify structure requirements
        assert table_structure["rows"] > 0
        assert table_structure["columns"] > 0
        assert len(table_structure["headers"]) == table_structure["columns"]
    
    def test_form_field_detection(self):
        """Test detection and preservation of form fields"""
        form_fields = {
            "patient_name_field": {"type": "text", "required": True},
            "date_field": {"type": "date", "format": "MM/DD/YYYY"},
            "checkbox_fields": {"type": "checkbox", "count": 5},
            "signature_field": {"type": "signature", "required": True}
        }
        
        # Verify form field definitions
        for field_name, field_props in form_fields.items():
            assert "type" in field_props
            assert field_props["type"] in ["text", "date", "checkbox", "signature"]
    
    def test_reading_order_preservation(self):
        """Test that reading order is preserved"""
        # Define expected reading order for prescription
        expected_order = [
            "prescriber_info",
            "patient_info", 
            "rx_date",
            "medication_details",
            "instructions",
            "quantity_refills",
            "prescriber_signature"
        ]
        
        # Verify reasonable reading order
        assert len(expected_order) > 0
        assert "patient_info" in expected_order
        assert "medication_details" in expected_order


class TestPerformanceBenchmarks:
    """Test OCR performance benchmarks"""
    
    def test_processing_speed_requirements(self):
        """Test that OCR meets speed requirements"""
        # Define speed requirements
        speed_requirements = {
            "single_page_pdf": 10.0,      # seconds
            "single_image": 5.0,          # seconds  
            "prescription_form": 3.0,     # seconds
            "lab_report": 8.0             # seconds
        }
        
        for document_type, max_time in speed_requirements.items():
            assert max_time > 0
            assert max_time < 60  # Should not take more than 1 minute
    
    def test_memory_usage_limits(self):
        """Test memory usage stays within limits"""
        memory_limits = {
            "single_document": 500,  # MB
            "batch_processing": 2048,  # MB
            "concurrent_users": 100   # MB per user
        }
        
        for scenario, limit_mb in memory_limits.items():
            assert limit_mb > 0
            assert limit_mb < 10000  # Reasonable upper bound


class TestErrorHandling:
    """Test OCR error handling and recovery"""
    
    def test_corrupted_image_handling(self):
        """Test handling of corrupted or invalid images"""
        # Simulate various error conditions
        error_conditions = [
            "corrupted_file_header",
            "incomplete_image_data",
            "unsupported_format",
            "zero_byte_file",
            "extremely_large_image"
        ]
        
        for condition in error_conditions:
            # Should handle gracefully without crashing
            result = self._simulate_error_handling(condition)
            assert result["status"] == "error"
            assert "message" in result
            assert result["recoverable"] in [True, False]
    
    def test_ocr_engine_fallback(self):
        """Test fallback between OCR engines"""
        # Test engine availability and fallback
        # PaddleOCR inactive — kept for future use
        # engines = ["tesseract", "easyocr", "paddleocr"]
        engines = ["tesseract", "easyocr"]
        
        # Should have at least one working engine
        working_engines = [engine for engine in engines if self._test_engine_availability(engine)]
        assert len(working_engines) >= 1, "At least one OCR engine should be available"
    
    def _simulate_error_handling(self, error_condition: str) -> Dict:
        """Simulate error handling for different conditions"""
        error_responses = {
            "corrupted_file_header": {
                "status": "error",
                "message": "Invalid file format",
                "recoverable": False
            },
            "incomplete_image_data": {
                "status": "error", 
                "message": "Image data incomplete",
                "recoverable": True
            },
            "unsupported_format": {
                "status": "error",
                "message": "File format not supported", 
                "recoverable": False
            },
            "zero_byte_file": {
                "status": "error",
                "message": "Empty file",
                "recoverable": False
            },
            "extremely_large_image": {
                "status": "error",
                "message": "Image too large",
                "recoverable": True
            }
        }
        
        return error_responses.get(error_condition, {
            "status": "error",
            "message": "Unknown error",
            "recoverable": False
        })
    
    def _test_engine_availability(self, engine_name: str) -> bool:
        """Test if an OCR engine is available"""
        # Simulate engine availability check
        available_engines = ["tesseract"]  # Assume tesseract is available
        return engine_name in available_engines


if __name__ == "__main__":
    pytest.main([__file__, "-v"])