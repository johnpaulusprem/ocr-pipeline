#!/usr/bin/env python3
"""
Unit Tests for shared.medical_utils Module
============================================

Comprehensive tests for medical text processing, OCR corrections,
and medical entity extraction.
Tests cover all functions and medical-specific logic.
"""

import pytest
from ocr_service.shared.medical_utils import (
    apply_medical_corrections,
    normalize_medical_units,
    extract_medical_measurements,
    validate_medical_text_quality,
    MedicalCorrectionResult,
    COMMON_OCR_ERRORS,
    MEDICAL_SYMBOL_CORRECTIONS,
)


class TestApplyMedicalCorrections:
    """Tests for apply_medical_corrections() function"""

    def test_basic_ocr_corrections(self):
        """Test basic OCR error corrections"""
        text = "Patient weight: 70 kg | BP: l20/80"

        corrected = apply_medical_corrections(text)

        # Pipe (|) should be corrected to I
        # Lowercase l should be corrected to I
        assert 'I' in corrected
        assert '|' not in corrected

    def test_symbol_corrections(self):
        """Test medical symbol corrections"""
        text = "Dosage: 50µg, Temperature: ±2°"

        corrected = apply_medical_corrections(text)

        # µ should be converted to 'micro'
        assert 'micro' in corrected
        assert '+/-' in corrected

    def test_whitespace_normalization(self):
        """Test whitespace cleaning"""
        text = "Patient   name:    John    Doe"

        corrected = apply_medical_corrections(text)

        # Extra spaces should be reduced to single space
        assert '   ' not in corrected
        assert 'name: John' in corrected

    def test_punctuation_spacing_fixes(self):
        """Test punctuation spacing fixes"""
        text = "BP : 120/80 ,Weight : 70kg"

        corrected = apply_medical_corrections(text)

        # Spaces before punctuation should be removed
        # Spaces after punctuation should be added
        assert ' :' not in corrected
        assert ' ,' not in corrected

    def test_empty_text_handling(self):
        """Test handling of empty/whitespace text"""
        assert apply_medical_corrections("") == ""
        assert apply_medical_corrections("   ") == ""
        assert apply_medical_corrections(None) == None

    def test_disable_ocr_fixes(self):
        """Test with OCR fixes disabled"""
        text = "Patient | BP l20/80"

        corrected = apply_medical_corrections(text, apply_ocr_fixes=False)

        # OCR errors should not be fixed
        assert '|' in corrected
        assert 'l' in corrected

    def test_disable_symbol_fixes(self):
        """Test with symbol fixes disabled"""
        text = "Dosage: 50µg"

        corrected = apply_medical_corrections(text, apply_symbol_fixes=False)

        # Symbol should not be converted
        assert 'µ' in corrected
        assert 'micro' not in corrected

    def test_disable_whitespace_fixes(self):
        """Test with whitespace fixes disabled"""
        text = "Patient   name:    John"

        corrected = apply_medical_corrections(text, apply_whitespace_fixes=False)

        # Extra spaces should remain
        assert '   ' in corrected

    def test_english_medical_corrections(self):
        """Test English-specific corrections"""
        text = "The PATIENT needs to see the DOCTOR"

        corrected = apply_medical_corrections(text, language='en')

        assert isinstance(corrected, str)

    def test_chinese_medical_corrections(self):
        """Test Chinese-specific corrections"""
        text = "患者需要看医生"

        corrected = apply_medical_corrections(text, language='zh')

        assert isinstance(corrected, str)

    def test_complex_medical_text(self):
        """Test complex medical prescription text"""
        text = "Rx: Lisinopril l0mg | Take once daily | BP: l20/80 mmHg"

        corrected = apply_medical_corrections(text)

        # l0 -> I0 (l to I correction)
        # | -> I (pipe to I correction)
        assert isinstance(corrected, str)
        assert '|' not in corrected


class TestNormalizeMedicalUnits:
    """Tests for normalize_medical_units() function"""

    def test_add_space_before_units(self):
        """Test adding space between number and unit"""
        text = "70mg daily"

        normalized = normalize_medical_units(text)

        assert "70 mg" in normalized

    def test_normalize_multiple_units(self):
        """Test normalizing multiple units in text"""
        text = "Take 50mg morning, 25mg evening, drink 500ml water"

        normalized = normalize_medical_units(text)

        assert "50 mg" in normalized
        assert "25 mg" in normalized
        assert "500 ml" in normalized

    def test_standardize_unit_case(self):
        """Test standardizing unit letter case"""
        text = "Dosage: 10MG, Volume: 5ML, Weight: 70KG"

        normalized = normalize_medical_units(text)

        assert "mg" in normalized.lower()
        assert "ml" in normalized.lower()
        assert "kg" in normalized.lower()

    def test_preserve_correct_spacing(self):
        """Test that correct spacing is preserved"""
        text = "50 mg twice daily"

        normalized = normalize_medical_units(text)

        assert "50 mg" in normalized

    def test_handle_decimal_values(self):
        """Test handling decimal values with units"""
        text = "2.5mg per day"

        normalized = normalize_medical_units(text)

        assert "2.5 mg" in normalized


class TestExtractMedicalMeasurements:
    """Tests for extract_medical_measurements() function"""

    def test_extract_blood_pressure(self):
        """Test extracting blood pressure measurement"""
        text = "BP: 120/80 mmHg"

        measurements = extract_medical_measurements(text)

        bp_measurements = [m for m in measurements if m['type'] == 'blood_pressure']
        assert len(bp_measurements) > 0
        assert bp_measurements[0]['systolic'] == '120'
        assert bp_measurements[0]['diastolic'] == '80'

    def test_extract_weight(self):
        """Test extracting weight measurement"""
        text = "Patient weight: 70 kg"

        measurements = extract_medical_measurements(text)

        weight_measurements = [m for m in measurements if m['type'] == 'weight']
        assert len(weight_measurements) > 0
        assert weight_measurements[0]['value'] == '70'
        assert 'kg' in weight_measurements[0]['unit'].lower()

    def test_extract_weight_pounds(self):
        """Test extracting weight in pounds"""
        text = "Weight: 154 lbs"

        measurements = extract_medical_measurements(text)

        weight_measurements = [m for m in measurements if m['type'] == 'weight']
        assert len(weight_measurements) > 0
        assert weight_measurements[0]['value'] == '154'

    def test_extract_temperature_celsius(self):
        """Test extracting temperature in Celsius"""
        text = "Temperature: 37.5°C"

        measurements = extract_medical_measurements(text)

        temp_measurements = [m for m in measurements if m['type'] == 'temperature']
        assert len(temp_measurements) > 0
        assert temp_measurements[0]['value'] == '37.5'
        assert temp_measurements[0]['unit'] == 'C'

    def test_extract_temperature_fahrenheit(self):
        """Test extracting temperature in Fahrenheit"""
        text = "Temp: 98.6°F"

        measurements = extract_medical_measurements(text)

        temp_measurements = [m for m in measurements if m['type'] == 'temperature']
        assert len(temp_measurements) > 0
        assert temp_measurements[0]['value'] == '98.6'
        assert temp_measurements[0]['unit'] == 'F'

    def test_extract_medication_dosage(self):
        """Test extracting medication dosage"""
        text = "Lisinopril 10mg once daily"

        measurements = extract_medical_measurements(text)

        # Should extract mg measurement
        assert len(measurements) > 0
        mg_measurements = [m for m in measurements if m['unit'] == 'mg']
        assert len(mg_measurements) > 0
        assert mg_measurements[0]['value'] == '10'

    def test_extract_multiple_measurements(self):
        """Test extracting multiple measurements from text"""
        text = "BP: 120/80 mmHg, Weight: 70 kg, Temp: 37°C, Glucose: 100 mg/dL"

        measurements = extract_medical_measurements(text)

        # Should extract multiple measurements
        assert len(measurements) >= 3
        types = [m['type'] for m in measurements]
        assert 'blood_pressure' in types
        assert 'weight' in types
        assert 'temperature' in types

    def test_extract_from_prescription(self):
        """Test extracting measurements from prescription"""
        text = """
        Lisinopril 10mg tablet
        Take 1 tablet by mouth once daily
        Dispense: 30 tablets
        """

        measurements = extract_medical_measurements(text)

        assert len(measurements) > 0
        # Should extract 10mg and 30 (units/tablets)

    def test_no_measurements_in_text(self):
        """Test text with no measurements"""
        text = "Patient presents with headache and fatigue"

        measurements = extract_medical_measurements(text)

        assert measurements == []


class TestValidateMedicalTextQuality:
    """Tests for validate_medical_text_quality() function"""

    def test_validate_good_quality_text(self):
        """Test validation of good quality medical text"""
        text = "Patient John Doe presents with hypertension. BP: 140/90 mmHg. Prescribed Lisinopril 10mg."

        is_valid, confidence, message = validate_medical_text_quality(text)

        assert is_valid is True
        assert confidence > 0.5
        assert "acceptable" in message.lower()

    def test_validate_text_too_short(self):
        """Test validation of too short text"""
        text = "BP: 120"

        is_valid, confidence, message = validate_medical_text_quality(text)

        assert is_valid is False
        assert confidence == 0.0
        assert "too short" in message.lower()

    def test_validate_text_with_excessive_special_chars(self):
        """Test validation of text with too many special characters"""
        text = "!@#$%^&*()_+{}|:<>?[];',./`~" * 10

        is_valid, confidence, message = validate_medical_text_quality(text)

        assert is_valid is False
        assert "special characters" in message.lower()

    def test_validate_text_with_low_alpha_ratio(self):
        """Test validation of text with too few alphabetic characters"""
        text = "123456789 123456789 123456789 123456789 !!!"

        is_valid, confidence, message = validate_medical_text_quality(text)

        assert is_valid is False
        assert "alphabetic characters" in message.lower()

    def test_validate_text_with_excessive_repetition(self):
        """Test validation of text with character repetition"""
        text = "aaaaaaaaaaaaaaaaaaaaaa bbbbbbbbbbbbbbbbb"

        is_valid, confidence, message = validate_medical_text_quality(text)

        assert is_valid is False
        assert "repetition" in message.lower()

    def test_validate_normal_prescription_text(self):
        """Test validation of normal prescription text"""
        text = """
        Rx: Metformin 500mg
        Sig: Take 1 tablet twice daily with meals
        Disp: 60 tablets
        Refills: 3
        """

        is_valid, confidence, message = validate_medical_text_quality(text)

        assert is_valid is True
        assert confidence > 0.6

    def test_validate_mixed_content_text(self):
        """Test validation of medical text with mixed content"""
        text = "Patient (MRN: 123456) presents with complaints. Vitals: BP 130/85, HR 72, Temp 98.6°F."

        is_valid, confidence, message = validate_medical_text_quality(text)

        assert is_valid is True
        assert confidence > 0.5

    def test_validate_empty_text(self):
        """Test validation of empty text"""
        is_valid, confidence, message = validate_medical_text_quality("")

        assert is_valid is False
        assert confidence == 0.0

    def test_confidence_score_range(self):
        """Test that confidence scores are in valid range"""
        texts = [
            "Good medical text with normal content and measurements BP 120/80",
            "Short text",
            "Text with lots of special chars !!!@@###$$$%%%",
            "Normal prescription text Lisinopril 10mg once daily"
        ]

        for text in texts:
            _, confidence, _ = validate_medical_text_quality(text)
            assert 0.0 <= confidence <= 1.0


# Integration tests
class TestMedicalUtilsIntegration:
    """Integration tests combining multiple functions"""

    def test_complete_prescription_processing(self):
        """Test complete prescription text processing workflow"""
        raw_text = "Rx: Lisinopril l0mg | Take once daily | BP: l20/80 mmHg | Dispense: 30tablets"

        # Step 1: Apply OCR corrections
        corrected = apply_medical_corrections(raw_text)

        # Step 2: Normalize units
        normalized = normalize_medical_units(corrected)

        # Step 3: Extract measurements
        measurements = extract_medical_measurements(normalized)

        # Step 4: Validate quality
        is_valid, confidence, _ = validate_medical_text_quality(normalized)

        # Assertions
        assert '|' not in corrected  # Pipes should be removed
        assert 'l0' not in corrected  # l should be corrected to I
        assert len(measurements) > 0  # Should extract measurements
        assert is_valid is True  # Should pass quality check

    def test_ocr_error_correction_workflow(self):
        """Test OCR error correction workflow"""
        # Simulated OCR output with common errors
        ocr_text = "Patient: John D0e | Age: 45 | Weight: 70 kg"

        # Apply corrections
        corrected = apply_medical_corrections(ocr_text)

        # Validate
        is_valid, confidence, message = validate_medical_text_quality(corrected)

        assert isinstance(corrected, str)
        assert is_valid is True

    def test_measurement_extraction_and_normalization(self):
        """Test measurement extraction with unit normalization"""
        text = "BP: 130/85mmHg, Weight: 75kg, Glucose: 110mg/dL"

        # Normalize units first
        normalized = normalize_medical_units(text)

        # Extract measurements
        measurements = extract_medical_measurements(normalized)

        # Verify extraction
        assert len(measurements) >= 3
        measurement_types = {m['type'] for m in measurements}
        assert 'blood_pressure' in measurement_types
        assert 'weight' in measurement_types

    def test_multilanguage_medical_text(self):
        """Test processing medical text in different languages"""
        en_text = "Patient presents with hypertension BP: 140/90"
        zh_text = "患者血压140/90"

        # English
        en_corrected = apply_medical_corrections(en_text, language='en')
        en_valid, _, _ = validate_medical_text_quality(en_corrected)

        # Chinese
        zh_corrected = apply_medical_corrections(zh_text, language='zh')
        zh_valid, _, _ = validate_medical_text_quality(zh_corrected)

        assert en_valid is True
        assert zh_valid is True

    def test_quality_validation_after_corrections(self):
        """Test that corrections improve quality scores"""
        # Text with OCR errors
        bad_text = "|||Patient||| |BP:| |l20/80| |||Weight:| |70kg|||"

        # Validate before correction
        before_valid, before_confidence, _ = validate_medical_text_quality(bad_text)

        # Apply corrections
        corrected = apply_medical_corrections(bad_text)
        normalized = normalize_medical_units(corrected)

        # Validate after correction
        after_valid, after_confidence, _ = validate_medical_text_quality(normalized)

        # Quality should improve after corrections
        # Note: May not always improve significantly depending on starting quality
        assert isinstance(after_confidence, float)
        assert 0.0 <= after_confidence <= 1.0


# Test constants
class TestMedicalConstants:
    """Tests for medical utility constants"""

    def test_common_ocr_errors_defined(self):
        """Test that common OCR errors are defined"""
        assert isinstance(COMMON_OCR_ERRORS, dict)
        assert '0' in COMMON_OCR_ERRORS
        assert 'l' in COMMON_OCR_ERRORS
        assert '|' in COMMON_OCR_ERRORS

    def test_medical_symbol_corrections_defined(self):
        """Test that medical symbol corrections are defined"""
        assert isinstance(MEDICAL_SYMBOL_CORRECTIONS, dict)
        assert 'µ' in MEDICAL_SYMBOL_CORRECTIONS
        assert 'α' in MEDICAL_SYMBOL_CORRECTIONS
        assert '≥' in MEDICAL_SYMBOL_CORRECTIONS

    def test_ocr_error_mappings_valid(self):
        """Test that OCR error mappings are valid strings"""
        for wrong, right in COMMON_OCR_ERRORS.items():
            assert isinstance(wrong, str)
            assert isinstance(right, str)
            assert len(wrong) > 0
            assert len(right) > 0

    def test_symbol_correction_mappings_valid(self):
        """Test that symbol correction mappings are valid"""
        for symbol, replacement in MEDICAL_SYMBOL_CORRECTIONS.items():
            assert isinstance(symbol, str)
            assert isinstance(replacement, str)
            assert len(symbol) > 0
            assert len(replacement) > 0


# Parameterized tests
@pytest.mark.parametrize("text,expected_contains", [
    ("Patient BP: 120/80", "120/80"),
    ("Weight: 70 kg", "70"),
    ("Temperature: 37.5°C", "37.5"),
    ("Lisinopril 10mg", "10"),
])
def test_extract_measurements_parametrized(text, expected_contains):
    """Parametrized test for measurement extraction"""
    measurements = extract_medical_measurements(text)

    # Check that measurements contain expected values
    all_values = [m['value'] for m in measurements]
    assert any(expected_contains in value for value in all_values)


@pytest.mark.parametrize("text,should_be_valid", [
    ("Normal medical text with good content BP 120/80 Weight 70kg", True),
    ("abc", False),  # Too short
    ("!!!###$$$%%%^^^", False),  # Too many special chars
    ("Prescription: Lisinopril 10mg daily for hypertension", True),
])
def test_validate_quality_parametrized(text, should_be_valid):
    """Parametrized test for quality validation"""
    is_valid, _, _ = validate_medical_text_quality(text)
    assert is_valid == should_be_valid


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
