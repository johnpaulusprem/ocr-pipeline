import pytest

class TestValidatorInterface:
    def test_interface_has_validate(self):
        from ocr_pipeline.validator.base import DocumentValidator
        assert hasattr(DocumentValidator, "validate")

    def test_cannot_instantiate_base(self):
        from ocr_pipeline.validator.base import DocumentValidator
        with pytest.raises(TypeError):
            DocumentValidator()

class TestMedicalValidator:
    @pytest.fixture
    def validator_config(self):
        return {
            "medical_keywords": [
                "patient", "diagnosis", "prescription", "rx", "medication", "dosage",
                "mg", "lab", "report", "hemoglobin", "wbc", "platelet", "blood",
            ],
            "doc_type_patterns": {
                "prescription": ["rx", "prescription", "medication", "dosage", "mg"],
                "lab_report": ["lab", "report", "hemoglobin", "wbc", "platelet", "blood"],
            },
            "min_keyword_score": 0.3,
            "keywords_for_match": 5,
        }

    def test_medical_text_is_target(self, validator_config):
        from ocr_pipeline.validator.medical import MedicalValidator
        v = MedicalValidator(config=validator_config)
        result = v.validate(image=None, text="Patient Name: John Doe. Diagnosis: Hypertension. Rx: Amlodipine 5mg")
        assert result["is_target"] is True
        assert result["confidence"] > 0.5

    def test_non_medical_text(self, validator_config):
        from ocr_pipeline.validator.medical import MedicalValidator
        v = MedicalValidator(config=validator_config)
        result = v.validate(image=None, text="Invoice #12345. Item: Widget. Quantity: 100. Total: $500")
        assert result["is_target"] is False

    def test_returns_doc_type(self, validator_config):
        from ocr_pipeline.validator.medical import MedicalValidator
        v = MedicalValidator(config=validator_config)
        result = v.validate(image=None, text="Lab Report. Patient: Jane. Hemoglobin: 12.5 g/dL. WBC: 7000. Platelet: 250000")
        assert result["is_target"] is True
        assert result["doc_type"] in ("lab_report", "unknown_medical")

    def test_no_text_returns_not_target(self, validator_config):
        from ocr_pipeline.validator.medical import MedicalValidator
        v = MedicalValidator(config=validator_config)
        result = v.validate(image=None, text=None)
        assert result["is_target"] is False

    def test_empty_config_still_works(self):
        from ocr_pipeline.validator.medical import MedicalValidator
        v = MedicalValidator(config={})
        result = v.validate(image=None, text="anything")
        assert "is_target" in result
