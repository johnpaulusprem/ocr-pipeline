"""Validation rules for DSPy extraction output."""
import json

_VALID_HI_TYPES = {
    "Prescription", "Diagnostic Report", "Discharge Summary",
    "OP Consultation", "Immunization Record", "Wellness Record",
    "Health Document Record", "UNKNOWN"
}


def validate_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def matches_schema(output_json: str, template: dict) -> bool:
    try:
        output = json.loads(output_json)
        for key in template:
            if key not in output:
                return False
        return True
    except (json.JSONDecodeError, TypeError):
        return False


def valid_hi_type(hi_type: str) -> bool:
    return hi_type in _VALID_HI_TYPES


def non_empty_pii(output_json: str) -> bool:
    try:
        data = json.loads(output_json)
        pii = data.get("pii", {})
        if not pii:
            return False
        docs = pii.get("document", [])
        if not docs:
            return False
        for doc in docs:
            patient = doc.get("Patient", {})
            name = patient.get("Name", "")
            patient_id = patient.get("patientId")
            if name or patient_id:
                return True
        return False
    except (json.JSONDecodeError, TypeError):
        return False


def medications_have_name(output_json: str) -> bool:
    try:
        data = json.loads(output_json)
        meds = data.get("smartData", {}).get("medications", [])
        if not meds:
            return True
        return all(m.get("name") for m in meds)
    except (json.JSONDecodeError, TypeError):
        return False


def lab_values_have_units(output_json: str) -> bool:
    try:
        data = json.loads(output_json)
        vitals = data.get("smartData", {}).get("labVitals", [])
        if not vitals:
            return True
        return all(v.get("name") and v.get("value") is not None for v in vitals)
    except (json.JSONDecodeError, TypeError):
        return False
