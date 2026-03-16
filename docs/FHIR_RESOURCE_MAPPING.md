# FHIR Resource Mapping Reference

Quick reference for OCR data → FHIR resource mappings

## Lab Report → FHIR

### Input (from LabReportProcessor)
```python
{
  "patient_info": {
    "name": "Mr. PARVEEN SHARMA",
    "patient_id": "486560923",
    "age": "45",
    "gender": "M"
  },
  "lab_info": {
    "lab_name": "Dr Lal PathLabs",
    "address": "123 Medical Lane",
    "phone": "+91-xxx"
  },
  "dates": {
    "collection": "18/7/2025 10:03:00AM"
  },
  "tests": [
    {
      "name": "Hemoglobin",
      "value": "12.60",
      "unit": "g/dL",
      "reference_range": "13.0-17.0",
      "status": "low"
    }
  ]
}
```

### Output FHIR Resources
1. **Patient** - Demographics
2. **Organization** - Laboratory
3. **Practitioner** - Pathologist
4. **Observation** (per test) - Lab results with LOINC codes
5. **DiagnosticReport** - Links all observations

---

## Prescription → FHIR

### Input (from PrescriptionProcessor)
```python
{
  "patient_info": {
    "name": "John Doe",
    "id": "12345"
  },
  "prescriber_info": {
    "name": "Dr. Smith",
    "npi": "NPI123456"
  },
  "medications": [
    {
      "name": "Metformin",
      "dosage": "500mg",
      "frequency": "twice daily",
      "duration": "30 days",
      "quantity": 60
    }
  ]
}
```

### Output FHIR Resources
1. **Composition** - Prescription document (required first entry)
2. **Patient** - Demographics
3. **Practitioner** - Prescriber
4. **Organization** - Pharmacy/Clinic
5. **Medication** (per drug) - Drug info with SNOMED codes
6. **MedicationRequest** (per drug) - Prescription order with dosage

---

## Discharge Summary → FHIR

### Input (from DischargeProcessor)
```python
{
  "patient_info": {
    "name": "Jane Smith",
    "mrn": "MRN-67890"
  },
  "providers": {
    "attending": "Dr. Johnson",
    "resident": "Dr. Lee"
  },
  "hospital_info": {
    "name": "City Hospital",
    "id": "HOSP-001"
  },
  "dates": {
    "admission_date": "2025-11-01",
    "discharge_date": "2025-11-14"
  },
  "diagnoses": {
    "discharge": ["Diabetes Mellitus Type 2"],
    "primary": ["Hyperglycemia"],
    "secondary": ["Hypertension"]
  },
  "procedures": [
    {"name": "Blood sugar monitoring", "date": "2025-11-02"}
  ],
  "medications": [
    {"name": "Insulin", "dosage": "10 units", "frequency": "twice daily"}
  ],
  "patient_condition": "Stable",
  "sections": {
    "hospital_course": "Patient admitted with...",
    "discharge_instructions": "Continue medications..."
  }
}
```

### Output FHIR Resources
1. **Composition** - Discharge document (required first entry)
2. **Patient** - Demographics
3. **Practitioner** - Attending physician
4. **Organization** - Hospital
5. **Encounter** - Hospital admission with dates
6. **Condition** (per diagnosis) - Diagnoses with ICD-10 codes
7. **Procedure** (per procedure) - Procedures performed
8. **MedicationStatement** (per med) - Discharge medications
9. **ClinicalImpression** - Summary of hospital course

---

## Radiology Report → FHIR

### Input (from RadiologyProcessor)
```python
{
  "patient_info": {
    "name": "Bob Wilson",
    "id": "RAD-456"
  },
  "providers": {
    "radiologist": "Dr. Chen"
  },
  "facility_info": {
    "name": "Imaging Center",
    "address": "456 Scan Street"
  },
  "modality": "CT",
  "imaging_details": {
    "body_part": "Chest",
    "technique": "Contrast-enhanced"
  },
  "findings": {
    "normal_findings": ["Clear lung fields"],
    "abnormal_findings": ["Small opacity in right lower lobe"],
    "masses_lesions": []
  },
  "impression_summary": "No acute findings. Follow-up recommended."
}
```

### Output FHIR Resources
1. **Composition** - Radiology document (required first entry)
2. **Patient** - Demographics
3. **Practitioner** - Radiologist
4. **Organization** - Imaging center
5. **ImagingStudy** - Imaging details with modality (CT/MRI/X-ray codes)
6. **Observation** (per finding) - Imaging findings
7. **DiagnosticReport** - Report with impression

---

## Common Code Systems

### LOINC (Laboratory Tests & Documents)
| Test Name | LOINC Code | Description |
|-----------|------------|-------------|
| Hemoglobin | 718-7 | Hemoglobin [Mass/volume] in Blood |
| WBC | 6690-2 | Leukocytes [#/volume] in Blood |
| Glucose | 2345-7 | Glucose [Mass/volume] in Serum/Plasma |
| TSH | 3016-3 | Thyrotropin [Units/volume] in Serum/Plasma |
| HbA1c | 4548-4 | Hemoglobin A1c/Hemoglobin.total in Blood |
| CBC | 58410-2 | Complete blood count (hemogram) panel |
| Lab Report | 11502-2 | Laboratory report |
| Discharge Summary | 18842-5 | Discharge summary |
| Radiology Report | 18748-4 | Diagnostic imaging study |

### SNOMED CT (Clinical Concepts)
| Concept | SNOMED Code | Type |
|---------|-------------|------|
| Clinical laboratory | 394802001 | Organization |
| Pharmacy | 264372000 | Organization |
| Hospital | 22232009 | Organization |
| Imaging service | 722171005 | Organization |
| Laboratory procedure | 108252007 | Procedure |
| Imaging report | 4201000179104 | Report |
| Prescription record | 440545006 | Document |
| Metformin | 109081006 | Medication |
| Aspirin | 387458008 | Medication |
| Paracetamol | 387517004 | Medication |

### UCUM (Units of Measure)
| Unit | UCUM Code | Usage |
|------|-----------|-------|
| grams per deciliter | g/dL | Hemoglobin, protein |
| milligrams per deciliter | mg/dL | Glucose, cholesterol |
| cells per microliter | /uL | Cell counts |
| units per liter | U/L | Enzyme levels |
| days | d | Duration |
| tablets | {tablet} | Quantity |

---

## ID Generation Patterns

### Patient IDs
```
Format Options:
- MRN-{number}                    # Medical Record Number
- {name}.{timestamp}@abdm         # Name-based ABHA
- patient-{uuid}@abdm             # Fallback UUID
```

### Practitioner IDs
```
Format Options:
- DR-{npi/license}                # Professional ID
- dr.{name}@ndhm                  # Name-based
- {role}.auto@ndhm                # Type-based fallback
  Examples:
    - pathologist.auto@ndhm
    - prescriber.auto@ndhm
    - radiologist.auto@ndhm
    - attending.auto@ndhm
```

### Organization IDs
```
Format Options:
- ORG-{facility_id}               # Facility ID
- org.{name}@ndhm                 # Name-based
- {type}.auto@ndhm                # Type-based fallback
  Examples:
    - laboratory.auto@ndhm
    - pharmacy.auto@ndhm
    - hospital.auto@ndhm
    - imaging-center.auto@ndhm
```

---

## FHIR Bundle Structure

### Document Bundle (All Types)
```json
{
  "resourceType": "Bundle",
  "type": "document",
  "id": "uuid",
  "timestamp": "ISO-8601",
  "entry": [
    {
      "fullUrl": "https://ndhm.in/fhir/Composition/{id}",
      "resource": {
        "resourceType": "Composition",
        "// First entry (required for document bundles)"
      }
    },
    {
      "fullUrl": "https://ndhm.in/fhir/Patient/{id}",
      "resource": {
        "resourceType": "Patient",
        "// Always included"
      }
    },
    "// Additional resources..."
  ]
}
```

---

## Validation Checklist

### Required Fields per Resource

#### Patient
- ✅ `resourceType`: "Patient"
- ✅ `id`: Unique identifier
- ✅ `identifier`: At least one identifier
- ⚠️ `name`: Optional but recommended
- ⚠️ `gender`: Optional
- ⚠️ `birthDate`: Optional

#### Practitioner
- ✅ `resourceType`: "Practitioner"
- ✅ `id`: Unique identifier
- ✅ `identifier`: At least one identifier
- ⚠️ `name`: Optional but recommended
- ⚠️ `qualification`: Optional

#### Organization
- ✅ `resourceType`: "Organization"
- ✅ `id`: Unique identifier
- ✅ `identifier`: At least one identifier
- ⚠️ `name`: Optional but recommended
- ⚠️ `type`: Optional but recommended
- ⚠️ `address`: Optional
- ⚠️ `telecom`: Optional

#### Observation (Lab)
- ✅ `resourceType`: "Observation"
- ✅ `id`: Unique identifier
- ✅ `status`: "final", "preliminary", etc.
- ✅ `code`: What was measured (with LOINC)
- ✅ `subject`: Reference to Patient
- ✅ `effectiveDateTime`: When observed
- ⚠️ `value[x]`: Result value (Quantity, String, etc.)
- ⚠️ `referenceRange`: Normal range
- ⚠️ `interpretation`: High/Low/Normal

#### DiagnosticReport
- ✅ `resourceType`: "DiagnosticReport"
- ✅ `id`: Unique identifier
- ✅ `status`: "final", "preliminary", etc.
- ✅ `code`: Type of report (with LOINC)
- ✅ `subject`: Reference to Patient
- ⚠️ `result`: References to Observations
- ⚠️ `conclusion`: Impression/summary
- ⚠️ `issued`: When report was issued

#### Medication
- ✅ `resourceType`: "Medication"
- ✅ `id`: Unique identifier
- ✅ `code`: Medication name (with SNOMED/RxNorm)
- ⚠️ `form`: Tablet, liquid, etc.

#### MedicationRequest
- ✅ `resourceType`: "MedicationRequest"
- ✅ `id`: Unique identifier
- ✅ `status`: "active", "completed", etc.
- ✅ `intent`: "order", "plan", etc.
- ✅ `medicationReference`: Reference to Medication
- ✅ `subject`: Reference to Patient
- ✅ `requester`: Reference to Practitioner
- ⚠️ `dosageInstruction`: How to take medication
- ⚠️ `dispenseRequest`: Quantity to dispense

---

## Quick Tips

### Improving ID Extraction
1. **Better OCR**: Use high-quality images (300+ DPI)
2. **Processor Updates**: Enhance regex patterns in processors
3. **Custom Mappings**: Add facility-specific ID formats

### Improving Code Mapping
1. **Add to Dictionaries**: Update LOINC/SNOMED mappings
2. **Fuzzy Matching**: Implement similarity matching for test names
3. **External APIs**: Query terminology servers for codes

### Debugging
```python
# Check what was extracted
with open('05_structured_data.json') as f:
    data = json.load(f)
    print("Patient:", data.get('patient_info'))
    print("Tests:", data.get('tests'))

# Check FHIR bundle
with open('06_fhir_bundle.json') as f:
    bundle = json.load(f)
    for entry in bundle['entry']:
        resource = entry['resource']
        print(f"{resource['resourceType']}: {resource['id']}")
```

---

**Reference Version**: 1.0.0
**FHIR Version**: R4
**ABDM Compliance**: NRCES v6.5.0
