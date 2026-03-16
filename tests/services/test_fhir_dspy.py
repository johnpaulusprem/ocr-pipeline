import pytest
import json


class TestAssertions:
    def test_valid_json_passes(self):
        from fhir_service.dspy_modules.assertions import validate_json
        assert validate_json('{"key": "value"}') is True

    def test_valid_json_fails(self):
        from fhir_service.dspy_modules.assertions import validate_json
        assert validate_json('not json') is False

    def test_matches_schema_passes(self):
        from fhir_service.dspy_modules.assertions import matches_schema
        output = json.dumps({"hiType": "Prescription", "smartData": {"medications": []}, "pii": {}})
        template = {"hiType": "", "smartData": {"medications": []}, "pii": {}}
        assert matches_schema(output, template) is True

    def test_matches_schema_missing_key(self):
        from fhir_service.dspy_modules.assertions import matches_schema
        output = json.dumps({"hiType": "Prescription"})
        template = {"hiType": "", "smartData": {}, "pii": {}}
        assert matches_schema(output, template) is False

    def test_valid_hi_type(self):
        from fhir_service.dspy_modules.assertions import valid_hi_type
        assert valid_hi_type("Prescription") is True
        assert valid_hi_type("Diagnostic Report") is True
        assert valid_hi_type("InvalidType") is False

    def test_non_empty_pii_good(self):
        from fhir_service.dspy_modules.assertions import non_empty_pii
        good = json.dumps({"pii": {"document": [{"Patient": {"Name": "John"}}]}})
        assert non_empty_pii(good) is True

    def test_non_empty_pii_empty(self):
        from fhir_service.dspy_modules.assertions import non_empty_pii
        empty = json.dumps({"pii": {"document": [{"Patient": {"Name": ""}}]}})
        assert non_empty_pii(empty) is False

    def test_medications_have_name_good(self):
        from fhir_service.dspy_modules.assertions import medications_have_name
        good = json.dumps({"smartData": {"medications": [{"name": "Paracetamol"}]}})
        assert medications_have_name(good) is True

    def test_medications_have_name_missing(self):
        from fhir_service.dspy_modules.assertions import medications_have_name
        bad = json.dumps({"smartData": {"medications": [{"name": ""}]}})
        assert medications_have_name(bad) is False

    def test_lab_values_have_units_good(self):
        from fhir_service.dspy_modules.assertions import lab_values_have_units
        good = json.dumps({"smartData": {"labVitals": [{"name": "Hb", "value": "12.5", "unit": "g/dL"}]}})
        assert lab_values_have_units(good) is True

    def test_no_medications_is_valid(self):
        from fhir_service.dspy_modules.assertions import medications_have_name
        assert medications_have_name(json.dumps({"smartData": {}})) is True


class TestSignatures:
    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("dspy"),
        reason="dspy not installed"
    )
    def test_classify_signature_exists(self):
        from fhir_service.dspy_modules.signatures import ClassifyHIType
        assert hasattr(ClassifyHIType, '__doc__')

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("dspy"),
        reason="dspy not installed"
    )
    def test_extract_signature_exists(self):
        from fhir_service.dspy_modules.signatures import ExtractToTemplate
        assert hasattr(ExtractToTemplate, '__doc__')
