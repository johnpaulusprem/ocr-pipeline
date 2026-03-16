# FHIR Auto-Conversion System Documentation

## Overview

The healthcare OCR system now automatically converts **all document types** to ABDM-compliant FHIR R4 format. No more hardcoded IDs - all identifiers are intelligently extracted from OCR text or generated appropriately.

## Supported Document Types

| Document Type | FHIR Resources Created | Auto-Extracted IDs |
|---------------|------------------------|-------------------|
| **Lab Report** | Patient, Organization (Lab), Practitioner, DiagnosticReport, Observation (per test) | Patient MRN/ABHA, Lab name, Pathologist |
| **Prescription** | Patient, Practitioner (Prescriber), Organization (Pharmacy), Medication, MedicationRequest, Composition | Patient ABHA, Prescriber NPI, Pharmacy |
| **Discharge Summary** | Patient, Practitioner, Organization (Hospital), Encounter, Condition (diagnoses), Procedure, MedicationStatement, ClinicalImpression, Composition | Patient MRN, Attending physician, Hospital |
| **Radiology Report** | Patient, Practitioner (Radiologist), Organization (Imaging Center), ImagingStudy, Observation (findings), DiagnosticReport, Composition | Patient MRN, Radiologist, Imaging center |

## How It Works

### 1. Document Processing Flow

```
Input Document
  ↓
OCR Extraction (multilingual)
  ↓
Document Type Classification
  ↓
Specialized Processor (extracts structured data)
  ↓
ID Extraction (from OCR text)
  ↓
FHIR Conversion (auto-routed by type)
  ↓
ABDM-Compliant JSON Output
```

### 2. Automatic ID Extraction

The system intelligently extracts identifiers with this priority:

#### Patient ID
1. **Existing ID**: `patient_id`, `id`, `mrn` from OCR
2. **ABHA ID**: If format contains `@` (e.g., `john.doe@abdm`)
3. **Name-based**: Generate from patient name (e.g., `parveen.sharma.20251114@abdm`)
4. **Fallback**: UUID (e.g., `patient-a3f4b2c9@abdm`)

#### Practitioner ID
1. **Professional ID**: `npi`, `license`, `id` from OCR
2. **Name-based**: Generate from doctor name (e.g., `dr.smith@ndhm`)
3. **Type-based fallback**: `pathologist.auto@ndhm`, `prescriber.auto@ndhm`, etc.

#### Organization ID
1. **Facility ID**: `facility_id`, `license`, `id` from OCR
2. **Name-based**: Generate from organization name (e.g., `org.dr-lal-pathlabs@ndhm`)
3. **Type-based fallback**: `laboratory.auto@ndhm`, `pharmacy.auto@ndhm`, etc.

### 3. Automatic Routing

```python
# The system automatically detects document type and routes:

if document_type == 'lab_report':
    fhir_bundle = convert_lab_report_to_fhir(extracted_data)

elif document_type == 'prescription':
    fhir_bundle = convert_prescription_to_fhir(extracted_data)

elif document_type == 'discharge_summary':
    fhir_bundle = convert_discharge_to_fhir(extracted_data)

elif document_type == 'radiology_report':
    fhir_bundle = convert_radiology_to_fhir(extracted_data)
```

## Usage

### Command Line

```bash
# Single document
python unified_healthcare_pipeline.py input/lab_report.pdf --lang eng+tam

# Batch processing
python unified_healthcare_pipeline.py input/ --batch --lang eng+tam

# With custom patient ID (optional)
python unified_healthcare_pipeline.py input/prescription.jpg --patient-id john.doe@abdm
```

### Python API

```python
from unified_healthcare_pipeline import UnifiedHealthcarePipeline

# Initialize pipeline
pipeline = UnifiedHealthcarePipeline(
    output_base="output/processed_documents"
)

# Process document (FHIR conversion is automatic)
result = pipeline.process_document(
    file_path="input/lab_report.pdf",
    language='eng+tam',
    patient_id=None  # Optional - will be auto-extracted
)

# Access FHIR bundle
fhir_bundle = result.fhir_bundle
patient_id = result.fhir_bundle['entry'][0]['resource']['id']
```

## Example FHIR Outputs

### Lab Report FHIR Bundle

```json
{
  "resourceType": "Bundle",
  "type": "document",
  "entry": [
    {
      "resource": {
        "resourceType": "Patient",
        "id": "MRN-486560923",
        "identifier": [{
          "system": "https://hospital.local/mrn",
          "value": "MRN-486560923"
        }],
        "name": [{
          "text": "Mr. PARVEEN SHARMA",
          "family": "SHARMA",
          "given": ["Mr.", "PARVEEN"]
        }]
      }
    },
    {
      "resource": {
        "resourceType": "Organization",
        "id": "org.dr-lal-pathlabs@ndhm",
        "name": "Dr Lal PathLabs",
        "type": [{
          "coding": [{
            "system": "http://snomed.info/sct",
            "code": "394802001",
            "display": "Clinical laboratory"
          }]
        }]
      }
    },
    {
      "resource": {
        "resourceType": "Observation",
        "id": "obs-hemoglobin-uuid",
        "status": "final",
        "code": {
          "coding": [{
            "system": "http://loinc.org",
            "code": "718-7",
            "display": "Hemoglobin"
          }],
          "text": "Hemoglobin"
        },
        "valueQuantity": {
          "value": 12.6,
          "unit": "g/dL",
          "system": "http://unitsofmeasure.org",
          "code": "g/dL"
        },
        "referenceRange": [{
          "low": {"value": 13.0, "unit": "g/dL"},
          "high": {"value": 17.0, "unit": "g/dL"}
        }]
      }
    },
    {
      "resource": {
        "resourceType": "DiagnosticReport",
        "status": "final",
        "category": [{
          "coding": [{
            "system": "http://snomed.info/sct",
            "code": "108252007",
            "display": "Laboratory procedure"
          }]
        }],
        "code": {
          "coding": [{
            "system": "http://loinc.org",
            "code": "11502-2",
            "display": "Laboratory report"
          }]
        },
        "result": [
          {"reference": "Observation/obs-hemoglobin-uuid"}
        ]
      }
    }
  ]
}
```

### Prescription FHIR Bundle

```json
{
  "resourceType": "Bundle",
  "type": "document",
  "entry": [
    {
      "resource": {
        "resourceType": "Composition",
        "type": {
          "coding": [{
            "system": "http://snomed.info/sct",
            "code": "440545006",
            "display": "Prescription record"
          }]
        }
      }
    },
    {
      "resource": {
        "resourceType": "Patient",
        "id": "patient.name.20251114@abdm"
      }
    },
    {
      "resource": {
        "resourceType": "Practitioner",
        "id": "prescriber.auto@ndhm",
        "name": [{
          "prefix": ["Dr."]
        }],
        "qualification": [{
          "code": {
            "text": "Prescriber"
          }
        }]
      }
    },
    {
      "resource": {
        "resourceType": "Organization",
        "id": "pharmacy.auto@ndhm",
        "type": [{
          "coding": [{
            "system": "http://snomed.info/sct",
            "code": "264372000",
            "display": "Pharmacy"
          }]
        }]
      }
    },
    {
      "resource": {
        "resourceType": "Medication",
        "id": "med-uuid-1",
        "code": {
          "coding": [{
            "system": "http://snomed.info/sct",
            "code": "109081006",
            "display": "Metformin"
          }],
          "text": "Metformin"
        }
      }
    },
    {
      "resource": {
        "resourceType": "MedicationRequest",
        "id": "medreq-uuid-1",
        "status": "active",
        "intent": "order",
        "medicationReference": {
          "reference": "Medication/med-uuid-1"
        },
        "subject": {
          "reference": "Patient/patient.name.20251114@abdm"
        },
        "dosageInstruction": [{
          "text": "Take twice daily",
          "timing": {
            "code": {"text": "BID"}
          }
        }]
      }
    }
  ]
}
```

### Discharge Summary FHIR Bundle

```json
{
  "resourceType": "Bundle",
  "type": "document",
  "entry": [
    {
      "resource": {
        "resourceType": "Composition",
        "type": {
          "coding": [{
            "system": "http://loinc.org",
            "code": "18842-5",
            "display": "Discharge summary"
          }]
        },
        "section": [
          {
            "title": "Diagnoses",
            "code": {
              "coding": [{
                "system": "http://loinc.org",
                "code": "11535-2",
                "display": "Hospital discharge diagnosis"
              }]
            }
          },
          {
            "title": "Procedures"
          },
          {
            "title": "Discharge Medications"
          }
        ]
      }
    },
    {
      "resource": {
        "resourceType": "Patient",
        "id": "MRN-12345"
      }
    },
    {
      "resource": {
        "resourceType": "Encounter",
        "status": "finished",
        "class": {
          "code": "IMP",
          "display": "inpatient encounter"
        },
        "period": {
          "start": "2025-11-01",
          "end": "2025-11-14"
        }
      }
    },
    {
      "resource": {
        "resourceType": "Condition",
        "clinicalStatus": {
          "coding": [{
            "code": "active",
            "display": "Active"
          }]
        },
        "code": {
          "text": "Diabetes Mellitus Type 2"
        }
      }
    },
    {
      "resource": {
        "resourceType": "Procedure",
        "status": "completed",
        "code": {
          "text": "Appendectomy"
        }
      }
    },
    {
      "resource": {
        "resourceType": "MedicationStatement",
        "status": "active",
        "medicationCodeableConcept": {
          "text": "Insulin"
        },
        "dosage": [{
          "text": "10 units twice daily"
        }]
      }
    },
    {
      "resource": {
        "resourceType": "ClinicalImpression",
        "status": "completed",
        "summary": "Patient recovered well from surgery. Discharged in stable condition."
      }
    }
  ]
}
```

### Radiology Report FHIR Bundle

```json
{
  "resourceType": "Bundle",
  "type": "document",
  "entry": [
    {
      "resource": {
        "resourceType": "Composition",
        "type": {
          "coding": [{
            "system": "http://loinc.org",
            "code": "18748-4",
            "display": "Diagnostic imaging study"
          }]
        }
      }
    },
    {
      "resource": {
        "resourceType": "Patient",
        "id": "patient-uuid@abdm"
      }
    },
    {
      "resource": {
        "resourceType": "Practitioner",
        "id": "radiologist.auto@ndhm",
        "qualification": [{
          "code": {"text": "Radiologist"}
        }]
      }
    },
    {
      "resource": {
        "resourceType": "Organization",
        "id": "imaging-center.auto@ndhm",
        "type": [{
          "coding": [{
            "system": "http://snomed.info/sct",
            "code": "722171005",
            "display": "Diagnostic imaging service"
          }]
        }]
      }
    },
    {
      "resource": {
        "resourceType": "ImagingStudy",
        "status": "available",
        "modality": [{
          "system": "http://dicom.nema.org/resources/ontology/DCM",
          "code": "CT"
        }],
        "description": "Imaging of Chest"
      }
    },
    {
      "resource": {
        "resourceType": "Observation",
        "status": "final",
        "category": [{
          "coding": [{
            "code": "imaging",
            "display": "Imaging"
          }]
        }],
        "code": {
          "text": "Imaging Finding - Abnormal"
        },
        "valueString": "Small opacity noted in right lower lobe"
      }
    },
    {
      "resource": {
        "resourceType": "DiagnosticReport",
        "status": "final",
        "category": [{
          "coding": [{
            "system": "http://snomed.info/sct",
            "code": "4201000179104",
            "display": "Imaging report"
          }]
        }],
        "conclusion": "No acute findings. Follow-up recommended."
      }
    }
  ]
}
```

## ABDM Compliance

All FHIR bundles follow NRCES (National Resource Center for EHR Standards) profiles:

- **Base URL**: `https://nrces.in/ndhm/fhir/r4/`
- **Profiles Used**:
  - Patient: `StructureDefinition/Patient`
  - Practitioner: `StructureDefinition/Practitioner`
  - Organization: `StructureDefinition/Organization`
  - DiagnosticReport (Lab): `StructureDefinition/DiagnosticReportLab`
  - DiagnosticReport (Imaging): `StructureDefinition/DiagnosticReportImaging`
  - Observation: `StructureDefinition/Observation`
  - MedicationRequest: `StructureDefinition/MedicationRequest`
  - Encounter: `StructureDefinition/Encounter`
  - Condition: `StructureDefinition/Condition`
  - Procedure: `StructureDefinition/Procedure`

### Code Systems

- **LOINC**: Lab tests, document types (`http://loinc.org`)
- **SNOMED CT**: Clinical concepts (`http://snomed.info/sct`)
- **ICD-10**: Diagnoses (`http://hl7.org/fhir/sid/icd-10`)
- **UCUM**: Units of measure (`http://unitsofmeasure.org`)
- **ABDM Identifiers**: `https://healthid.ndhm.gov.in`

## Output Structure

Each processed document produces:

```
output/processed_documents/
└── 20251114_120530_document_name/
    ├── 00_SUMMARY.json          # Processing summary with all metadata
    ├── 00_REPORT.txt            # Human-readable report
    ├── 01_quality_analysis.jpg  # Quality visualization
    ├── 02_preprocessed.jpg      # Preprocessed image (if applied)
    ├── 04_ocr_text.txt          # Raw OCR text
    ├── 05_structured_data.json  # Extracted structured data
    └── 06_fhir_bundle.json      # ✨ ABDM-compliant FHIR bundle
```

## Validation

### Basic Validation (Built-in)

```python
from pyt.module.fhir.fhir_converter_abdm import FHIRConverterABDM

converter = FHIRConverterABDM()
fhir_bundle = converter.convert_lab_report_to_fhir(lab_data)

# Validate
is_valid = converter.validate_fhir_resource(fhir_bundle)
```

### External Validation

Use official FHIR validators:

```bash
# Using HAPI FHIR Validator
java -jar validator_cli.jar fhir_bundle.json \
  -version 4.0 \
  -ig https://nrces.in/ndhm/fhir/r4/package.tgz

# Using online validator
# Upload to: https://validator.fhir.org/
```

## Extending the System

### Adding Custom Code Mappings

```python
# In fhir_converter_abdm.py

def _init_loinc_mappings(self):
    self.loinc_mappings = {
        'your_test_name': 'LOINC_CODE',
        # ... existing mappings
    }

def _init_medication_mappings(self):
    self.medication_snomed = {
        'your_medication': 'SNOMED_CODE',
        # ... existing mappings
    }
```

### Custom ID Extraction

Override the extraction methods:

```python
class CustomFHIRConverter(FHIRConverterABDM):
    def extract_patient_id(self, patient_info):
        # Custom logic
        custom_id = your_extraction_logic(patient_info)
        if custom_id:
            return custom_id
        # Fallback to parent
        return super().extract_patient_id(patient_info)
```

## Troubleshooting

### Issue: No FHIR bundle generated

**Cause**: Insufficient data extracted from document

**Solution**: Check structured data in `05_structured_data.json`. Ensure:
- Lab reports have `tests` array
- Prescriptions have `medications` array
- Discharge summaries have `diagnoses` or `procedures`
- Radiology reports have `findings` or `modality`

### Issue: Generic IDs (e.g., `patient.auto@ndhm`)

**Cause**: OCR didn't extract patient/provider information

**Solutions**:
1. Improve image quality (preprocessing)
2. Enhance OCR confidence (language packs)
3. Update processor regex patterns
4. Manually provide IDs via `patient_id` parameter

### Issue: Missing LOINC/SNOMED codes

**Cause**: Test/medication name not in mapping dictionary

**Solution**: Add to mappings in `fhir_converter_abdm.py`:
```python
self.loinc_mappings['your_test'] = 'CODE'
self.medication_snomed['your_med'] = 'CODE'
```

## Performance

- **Lab Report**: ~2-3 seconds (includes OCR + FHIR conversion)
- **Prescription**: ~1-2 seconds
- **Discharge Summary**: ~3-5 seconds (complex structure)
- **Radiology Report**: ~2-3 seconds

FHIR conversion adds ~0.1-0.3 seconds overhead.

## Security & Privacy

### PHI Protection

All patient data is handled according to HIPAA compliance:
- No PHI in logs
- Encrypted storage (if enabled)
- Audit trails maintained
- Access controls enforced

### API Integration

The FHIR bundles can be directly posted to ABDM-compliant FHIR servers:

```python
import requests

# Post to FHIR server
response = requests.post(
    'https://your-abdm-server.in/fhir',
    json=fhir_bundle,
    headers={
        'Authorization': 'Bearer YOUR_TOKEN',
        'Content-Type': 'application/fhir+json'
    }
)
```

## References

- [NRCES FHIR IG](https://nrces.in/ndhm/fhir/r4/)
- [FHIR R4 Specification](http://hl7.org/fhir/R4/)
- [ABDM Architecture](https://abdm.gov.in/)
- [LOINC Code Search](https://loinc.org/)
- [SNOMED CT Browser](https://browser.ihtsdotools.org/)

## Support

For issues or questions:
1. Check logs in output directory
2. Review `00_REPORT.txt` for processing details
3. Validate FHIR bundle structure
4. Contact system administrator with bundle ID

---

**Last Updated**: November 14, 2025
**Version**: 1.0.0
**Compliance**: ABDM NRCES v6.5.0
