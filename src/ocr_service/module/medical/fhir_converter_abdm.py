"""
FHIR R4 Converter for ABDM (Ayushman Bharat Digital Mission) - India
Converts OCR extracted healthcare data to ABDM-compliant FHIR R4 format

Based on NRCES FHIR Implementation Guide v6.5.0
Reference: https://nrces.in/ndhm/fhir/r4/

Supports:
- Lab Reports → DiagnosticReport + Observations
- Prescriptions → MedicationRequest + Medication
- Discharge Summaries → ClinicalImpression + Encounter + Condition + Procedure
- Radiology Reports → ImagingStudy + Observation + DiagnosticReport
"""

import uuid
import re
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)

class FHIRConverterABDM:
    """
    Convert OCR extracted healthcare documents to ABDM-compliant FHIR R4 format
    Supports: Lab Reports, Prescriptions, Discharge Summaries, Radiology Reports
    """

    def __init__(self):
        self.base_url = "https://ndhm.in/fhir"  # Base URL for ABDM FHIR server
        self._init_code_systems()
        self._init_loinc_mappings()
        self._init_medication_mappings()

    def _init_code_systems(self):
        """Initialize code systems used in ABDM"""
        self.code_systems = {
            'loinc': 'http://loinc.org',
            'snomed': 'http://snomed.info/sct',
            'icd10': 'http://hl7.org/fhir/sid/icd-10',
            'rxnorm': 'http://www.nlm.nih.gov/research/umls/rxnorm',
            'ucum': 'http://unitsofmeasure.org',
            'abdm_identifier': 'https://healthid.ndhm.gov.in',
            'facility_identifier': 'https://facility.ndhm.gov.in',
            'practitioner_identifier': 'https://doctor.ndhm.gov.in'
        }

    def _init_loinc_mappings(self):
        """Initialize common test LOINC code mappings"""
        self.loinc_mappings = {
            # Hematology
            'hemoglobin': '718-7',
            'hb': '718-7',
            'rbc': '789-8',
            'wbc': '6690-2',
            'platelet': '777-3',
            'hematocrit': '4544-3',
            'mcv': '787-2',
            'mch': '785-6',
            'mchc': '786-4',

            # Chemistry
            'glucose': '2345-7',
            'creatinine': '2160-0',
            'bun': '3094-0',
            'urea': '3094-0',
            'sodium': '2951-2',
            'potassium': '2823-3',
            'chloride': '2075-0',
            'calcium': '17861-6',

            # Liver Function
            'sgot': '1920-8',
            'ast': '1920-8',
            'sgpt': '1742-6',
            'alt': '1742-6',
            'bilirubin total': '1975-2',
            'bilirubin direct': '1968-7',
            'alkaline phosphatase': '6768-6',
            'alp': '6768-6',

            # Lipid Panel
            'cholesterol': '2093-3',
            'triglyceride': '2571-8',
            'hdl': '2085-9',
            'ldl': '2089-1',
            'vldl': '13457-7',

            # Thyroid
            'tsh': '3016-3',
            't3': '3051-0',
            't4': '3053-6',
            'free t3': '3050-2',
            'free t4': '3052-8',

            # Diabetes
            'hba1c': '4548-4',
            'fasting glucose': '1558-6',

            # Vitamins
            'vitamin d': '1989-3',
            'vitamin b12': '2132-9',

            # Panels
            'lipid panel': '24331-1',
            'cbc': '58410-2',
            'metabolic panel': '24323-8',
            'liver function test': '24325-3',
            'kidney function test': '24362-6'
        }

    def _init_medication_mappings(self):
        """Initialize common medication SNOMED codes"""
        self.medication_snomed = {
            'metformin': '109081006',
            'lisinopril': '386873009',
            'atorvastatin': '373444002',
            'omeprazole': '387137007',
            'aspirin': '387458008',
            'ibuprofen': '387207008',
            'paracetamol': '387517004',
            'acetaminophen': '387517004',
            'levothyroxine': '126202002'
        }

    # ========================================================================
    # ID EXTRACTION UTILITIES
    # ========================================================================

    def extract_patient_id(self, patient_info: Dict[str, Any]) -> str:
        """
        Extract or generate patient identifier
        Priority: patient_id > ABHA ID > generate from name
        """
        # Try to find existing ID
        patient_id = patient_info.get('patient_id') or patient_info.get('id') or patient_info.get('mrn')

        if patient_id:
            # Clean and validate
            patient_id = str(patient_id).strip()
            # If it looks like an ABHA ID (contains @), return as-is
            if '@' in patient_id:
                return patient_id
            # Otherwise, format as MRN
            return f"MRN-{patient_id}"

        # Generate from name if available
        name = patient_info.get('name', '')
        if name:
            # Clean name: lowercase, replace spaces with dots
            clean_name = name.lower().strip()
            clean_name = re.sub(r'[^a-z\s]', '', clean_name)  # Remove non-letters
            clean_name = clean_name.replace(' ', '.')
            # Add timestamp for uniqueness
            timestamp = datetime.now().strftime('%Y%m%d')
            return f"{clean_name}.{timestamp}@abdm"

        # Last resort: generate UUID
        return f"patient-{str(uuid.uuid4())[:8]}@abdm"

    def extract_practitioner_id(self, provider_info: Dict[str, Any], doc_type: str = 'doctor') -> str:
        """
        Extract or generate practitioner identifier
        Priority: NPI > name-based ID > generated ID
        """
        # Try to find existing ID
        practitioner_id = provider_info.get('npi') or provider_info.get('id') or provider_info.get('license')

        if practitioner_id:
            return f"DR-{str(practitioner_id).strip()}"

        # Generate from name if available
        name = provider_info.get('name', '') or provider_info.get('attending', '') or provider_info.get('prescriber', '')
        if name:
            # Clean name
            clean_name = name.lower().strip()
            clean_name = re.sub(r'[^a-z\s]', '', clean_name)
            clean_name = clean_name.replace(' ', '.')
            clean_name = clean_name.replace('dr.', '').replace('doctor', '').strip('.')
            return f"dr.{clean_name}@ndhm"

        # Generate generic ID based on document type
        type_prefix = {
            'lab_report': 'pathologist',
            'prescription': 'prescriber',
            'discharge_summary': 'attending',
            'radiology_report': 'radiologist'
        }.get(doc_type, 'doctor')

        return f"{type_prefix}.auto@ndhm"

    def extract_organization_id(self, org_info: Dict[str, Any], doc_type: str = 'hospital') -> str:
        """
        Extract or generate organization identifier
        Priority: facility_id > name-based ID > generated ID
        """
        # Try to find existing ID
        org_id = org_info.get('id') or org_info.get('facility_id') or org_info.get('license')

        if org_id:
            return f"ORG-{str(org_id).strip()}"

        # Generate from name if available
        name = org_info.get('name', '') or org_info.get('lab_name', '') or org_info.get('hospital_name', '')
        if name:
            # Clean name
            clean_name = name.lower().strip()
            clean_name = re.sub(r'[^a-z\s]', '', clean_name)
            clean_name = clean_name.replace(' ', '-')
            # Truncate to reasonable length
            clean_name = clean_name[:30]
            return f"org.{clean_name}@ndhm"

        # Generate generic ID based on document type
        type_prefix = {
            'lab_report': 'laboratory',
            'prescription': 'pharmacy',
            'discharge_summary': 'hospital',
            'radiology_report': 'imaging-center'
        }.get(doc_type, 'healthcare-facility')

        return f"{type_prefix}.auto@ndhm"

    # ========================================================================
    # LAB REPORT CONVERSION (EXISTING - ENHANCED)
    # ========================================================================

    def convert_lab_report_to_fhir(
        self,
        lab_data: Dict[str, Any],
        patient_id: Optional[str] = None,
        practitioner_id: Optional[str] = None,
        organization_id: Optional[str] = None,
        document_base64: Optional[str] = None,
        content_type: str = "application/pdf",
        filename: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Convert lab report data to ABDM-compliant FHIR Bundle

        ABDM Structure:
        - entry[0]: Composition (subject=Patient, author=Practitioner, section[]=DocumentReference)
        - entry[1]: Patient
        - entry[2]: Practitioner
        - Remaining: Organization, DiagnosticReport, Observations, DocumentReference

        Args:
            lab_data: Structured lab report data from LabReportProcessor
            patient_id: Patient identifier (auto-extracted if not provided)
            practitioner_id: Practitioner identifier (auto-extracted if not provided)
            organization_id: Laboratory organization identifier (auto-extracted if not provided)
            document_base64: Base64 encoded original document bytes
            content_type: MIME type of the document (default: application/pdf)
            filename: Original filename of the document

        Returns:
            FHIR Bundle containing Composition, DiagnosticReport, Observations, Patient, etc.
        """
        try:
            # Auto-extract IDs if not provided
            if not patient_id:
                patient_id = self.extract_patient_id(lab_data.get('patient_info', {}))

            # Always extract provider_info for use in practitioner creation
            provider_info = lab_data.get('provider_info', {}) or lab_data.get('doctor_info', {})

            if not practitioner_id:
                practitioner_id = self.extract_practitioner_id(provider_info, 'lab_report')

            if not organization_id:
                organization_id = self.extract_organization_id(lab_data.get('lab_info', {}), 'lab_report')

            # Generate IDs
            bundle_id = str(uuid.uuid4())
            composition_id = str(uuid.uuid4())
            report_id = str(uuid.uuid4())
            document_ref_id = str(uuid.uuid4())

            # Create bundle
            bundle = self._create_bundle(bundle_id)

            # Create Patient resource
            patient = self._create_patient(lab_data.get('patient_info', {}), patient_id)

            # Create Practitioner resource
            practitioner = self._create_practitioner(practitioner_id, name=provider_info.get('name'))

            # Create Organization resource (Lab)
            organization = self._create_organization(
                lab_data.get('lab_info', {}),
                organization_id,
                org_type='laboratory'
            )

            # Create Observation resources for each test
            observation_refs = []
            observations = []
            for idx, test in enumerate(lab_data.get('tests', [])):
                observation = self._create_observation(
                    test,
                    patient['id'],
                    organization['id'],
                    idx
                )
                observations.append(observation)
                observation_refs.append({'reference': f"Observation/{observation['id']}"})

            # Create DiagnosticReport
            diagnostic_report = self._create_diagnostic_report(
                lab_data,
                report_id,
                patient['id'],
                organization['id'],
                practitioner['id'],
                observation_refs
            )

            # Create DocumentReference for the report (with attached document bytes)
            document_reference = self._create_document_reference(
                document_ref_id,
                patient['id'],
                practitioner['id'],
                organization['id'],
                'lab_report',
                lab_data,
                document_base64=document_base64,
                content_type=content_type,
                filename=filename
            )

            # Create Composition (MUST be entry[0] per ABDM spec)
            composition = self._create_lab_composition(
                composition_id,
                patient['id'],
                practitioner['id'],
                organization['id'],
                report_id,
                document_ref_id,
                observation_refs,
                lab_data
            )

            # === BUILD BUNDLE IN CORRECT ORDER ===
            # entry[0]: Composition
            bundle['entry'].append(self._create_bundle_entry(composition, f"Composition/{composition['id']}"))

            # entry[1]: Patient (subject)
            bundle['entry'].append(self._create_bundle_entry(patient, f"Patient/{patient['id']}"))

            # entry[2]: Practitioner (author)
            bundle['entry'].append(self._create_bundle_entry(practitioner, f"Practitioner/{practitioner['id']}"))

            # entry[3]: Organization
            bundle['entry'].append(self._create_bundle_entry(organization, f"Organization/{organization['id']}"))

            # entry[4]: DocumentReference
            bundle['entry'].append(self._create_bundle_entry(document_reference, f"DocumentReference/{document_ref_id}"))

            # entry[5]: DiagnosticReport
            bundle['entry'].append(self._create_bundle_entry(diagnostic_report, f"DiagnosticReport/{report_id}"))

            # Remaining entries: Observations
            for observation in observations:
                bundle['entry'].append(self._create_bundle_entry(observation, f"Observation/{observation['id']}"))

            logger.info(f"Created ABDM-compliant lab report FHIR bundle with {len(bundle['entry'])} entries")
            return bundle

        except Exception as e:
            logger.error(f"Lab report FHIR conversion error: {e}")
            return self._create_error_bundle(str(e))

    # ========================================================================
    # PRESCRIPTION CONVERSION (NEW)
    # ========================================================================

    def convert_prescription_to_fhir(
        self,
        prescription_data: Dict[str, Any],
        patient_id: Optional[str] = None,
        practitioner_id: Optional[str] = None,
        organization_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Convert prescription data to FHIR MedicationRequest Bundle

        Args:
            prescription_data: Structured prescription data from PrescriptionProcessor
            patient_id: Patient identifier (auto-extracted if not provided)
            practitioner_id: Prescriber identifier (auto-extracted if not provided)
            organization_id: Pharmacy/clinic identifier (auto-extracted if not provided)

        Returns:
            FHIR Bundle containing MedicationRequest, Medication, Patient, etc.
        """
        try:
            # Auto-extract IDs
            if not patient_id:
                patient_id = self.extract_patient_id(prescription_data.get('patient_info', {}))

            if not practitioner_id:
                practitioner_id = self.extract_practitioner_id(
                    prescription_data.get('prescriber_info', {}),
                    'prescription'
                )

            if not organization_id:
                organization_id = self.extract_organization_id(
                    prescription_data.get('pharmacy_info', {}),
                    'prescription'
                )

            # Generate bundle ID
            bundle_id = str(uuid.uuid4())

            # Create bundle
            bundle = self._create_bundle(bundle_id)

            # Create Patient resource
            patient = self._create_patient(prescription_data.get('patient_info', {}), patient_id)
            bundle['entry'].append(self._create_bundle_entry(patient, f"Patient/{patient['id']}"))

            # Create Practitioner resource (Prescriber)
            prescriber_info = prescription_data.get('prescriber_info', {})
            practitioner = self._create_practitioner(
                practitioner_id,
                name=prescriber_info.get('name'),
                qualification='Prescriber'
            )
            bundle['entry'].append(self._create_bundle_entry(practitioner, f"Practitioner/{practitioner['id']}"))

            # Create Organization resource (Pharmacy/Clinic)
            organization = self._create_organization(
                prescription_data.get('pharmacy_info', {}),
                organization_id,
                org_type='pharmacy'
            )
            bundle['entry'].append(self._create_bundle_entry(organization, f"Organization/{organization['id']}"))

            # Create MedicationRequest and Medication resources for each medication
            medications = prescription_data.get('medications', [])
            for idx, med_data in enumerate(medications):
                # Create Medication resource
                medication = self._create_medication(med_data, idx)
                medication_id = f"Medication/{medication['id']}"
                bundle['entry'].append(self._create_bundle_entry(medication, medication_id))

                # Create MedicationRequest resource
                medication_request = self._create_medication_request(
                    med_data,
                    patient['id'],
                    practitioner['id'],
                    medication['id'],
                    idx
                )
                medication_request_id = f"MedicationRequest/{medication_request['id']}"
                bundle['entry'].append(self._create_bundle_entry(medication_request, medication_request_id))

            # Create Composition resource (prescription document)
            composition = self._create_prescription_composition(
                prescription_data,
                bundle_id,
                patient['id'],
                practitioner['id'],
                bundle['entry']
            )
            # Insert at beginning (FHIR document requirement)
            bundle['entry'].insert(0, self._create_bundle_entry(composition, f"Composition/{composition['id']}"))

            logger.info(f"Created prescription FHIR bundle with {len(bundle['entry'])} entries")
            return bundle

        except Exception as e:
            logger.error(f"Prescription FHIR conversion error: {e}")
            return self._create_error_bundle(str(e))

    # ========================================================================
    # DISCHARGE SUMMARY CONVERSION (NEW)
    # ========================================================================

    def convert_discharge_to_fhir(
        self,
        discharge_data: Dict[str, Any],
        patient_id: Optional[str] = None,
        practitioner_id: Optional[str] = None,
        organization_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Convert discharge summary to FHIR Bundle

        Args:
            discharge_data: Structured discharge data from DischargeProcessor
            patient_id: Patient identifier (auto-extracted if not provided)
            practitioner_id: Attending physician identifier (auto-extracted if not provided)
            organization_id: Hospital identifier (auto-extracted if not provided)

        Returns:
            FHIR Bundle containing Encounter, Condition, Procedure, etc.
        """
        try:
            # Auto-extract IDs
            if not patient_id:
                patient_id = self.extract_patient_id(discharge_data.get('patient_info', {}))

            if not practitioner_id:
                providers = discharge_data.get('providers', {})
                practitioner_id = self.extract_practitioner_id(providers, 'discharge_summary')

            if not organization_id:
                organization_id = self.extract_organization_id(
                    discharge_data.get('hospital_info', {}),
                    'discharge_summary'
                )

            # Generate bundle ID
            bundle_id = str(uuid.uuid4())
            encounter_id = str(uuid.uuid4())

            # Create bundle
            bundle = self._create_bundle(bundle_id)

            # Create Patient resource
            patient = self._create_patient(discharge_data.get('patient_info', {}), patient_id)
            bundle['entry'].append(self._create_bundle_entry(patient, f"Patient/{patient['id']}"))

            # Create Practitioner resource (Attending)
            providers = discharge_data.get('providers', {})
            practitioner = self._create_practitioner(
                practitioner_id,
                name=providers.get('attending') or providers.get('resident'),
                qualification='Attending Physician'
            )
            bundle['entry'].append(self._create_bundle_entry(practitioner, f"Practitioner/{practitioner['id']}"))

            # Create Organization resource (Hospital)
            organization = self._create_organization(
                discharge_data.get('hospital_info', {}),
                organization_id,
                org_type='hospital'
            )
            bundle['entry'].append(self._create_bundle_entry(organization, f"Organization/{organization['id']}"))

            # Create Encounter resource (Hospital admission)
            encounter = self._create_encounter(
                discharge_data,
                encounter_id,
                patient['id'],
                practitioner['id'],
                organization['id']
            )
            bundle['entry'].append(self._create_bundle_entry(encounter, f"Encounter/{encounter['id']}"))

            # Create Condition resources (Diagnoses)
            diagnoses = discharge_data.get('diagnoses', {})
            for diag_list in [diagnoses.get('discharge', []), diagnoses.get('primary', []), diagnoses.get('secondary', [])]:
                for idx, diagnosis_text in enumerate(diag_list):
                    if diagnosis_text and len(diagnosis_text) > 3:
                        condition = self._create_condition(
                            diagnosis_text,
                            patient['id'],
                            encounter['id'],
                            idx
                        )
                        bundle['entry'].append(self._create_bundle_entry(condition, f"Condition/{condition['id']}"))

            # Create Procedure resources
            for idx, procedure_data in enumerate(discharge_data.get('procedures', [])):
                procedure = self._create_procedure(
                    procedure_data,
                    patient['id'],
                    encounter['id'],
                    practitioner['id'],
                    idx
                )
                bundle['entry'].append(self._create_bundle_entry(procedure, f"Procedure/{procedure['id']}"))

            # Create MedicationStatement resources (Discharge medications)
            for idx, med_data in enumerate(discharge_data.get('medications', [])):
                med_statement = self._create_medication_statement(
                    med_data,
                    patient['id'],
                    idx
                )
                bundle['entry'].append(self._create_bundle_entry(med_statement, f"MedicationStatement/{med_statement['id']}"))

            # Create ClinicalImpression resource (Summary)
            clinical_impression = self._create_clinical_impression(
                discharge_data,
                patient['id'],
                encounter['id'],
                practitioner['id']
            )
            bundle['entry'].append(self._create_bundle_entry(clinical_impression, f"ClinicalImpression/{clinical_impression['id']}"))

            # Create Composition resource (discharge document)
            composition = self._create_discharge_composition(
                discharge_data,
                bundle_id,
                patient['id'],
                practitioner['id'],
                encounter['id'],
                bundle['entry']
            )
            # Insert at beginning
            bundle['entry'].insert(0, self._create_bundle_entry(composition, f"Composition/{composition['id']}"))

            logger.info(f"Created discharge summary FHIR bundle with {len(bundle['entry'])} entries")
            return bundle

        except Exception as e:
            logger.error(f"Discharge summary FHIR conversion error: {e}")
            return self._create_error_bundle(str(e))

    # ========================================================================
    # RADIOLOGY REPORT CONVERSION (NEW)
    # ========================================================================

    def convert_radiology_to_fhir(
        self,
        radiology_data: Dict[str, Any],
        patient_id: Optional[str] = None,
        practitioner_id: Optional[str] = None,
        organization_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Convert radiology report to FHIR Bundle

        Args:
            radiology_data: Structured radiology data from RadiologyProcessor
            patient_id: Patient identifier (auto-extracted if not provided)
            practitioner_id: Radiologist identifier (auto-extracted if not provided)
            organization_id: Imaging center identifier (auto-extracted if not provided)

        Returns:
            FHIR Bundle containing ImagingStudy, Observation, DiagnosticReport, etc.
        """
        try:
            # Auto-extract IDs
            if not patient_id:
                patient_id = self.extract_patient_id(radiology_data.get('patient_info', {}))

            if not practitioner_id:
                providers = radiology_data.get('providers', {})
                practitioner_id = self.extract_practitioner_id(providers, 'radiology_report')

            if not organization_id:
                organization_id = self.extract_organization_id(
                    radiology_data.get('facility_info', {}),
                    'radiology_report'
                )

            # Generate IDs
            bundle_id = str(uuid.uuid4())
            imaging_study_id = str(uuid.uuid4())
            report_id = str(uuid.uuid4())

            # Create bundle
            bundle = self._create_bundle(bundle_id)

            # Create Patient resource
            patient = self._create_patient(radiology_data.get('patient_info', {}), patient_id)
            bundle['entry'].append(self._create_bundle_entry(patient, f"Patient/{patient['id']}"))

            # Create Practitioner resource (Radiologist)
            providers = radiology_data.get('providers', {})
            practitioner = self._create_practitioner(
                practitioner_id,
                name=providers.get('radiologist'),
                qualification='Radiologist'
            )
            bundle['entry'].append(self._create_bundle_entry(practitioner, f"Practitioner/{practitioner['id']}"))

            # Create Organization resource (Imaging center)
            organization = self._create_organization(
                radiology_data.get('facility_info', {}),
                organization_id,
                org_type='imaging_center'
            )
            bundle['entry'].append(self._create_bundle_entry(organization, f"Organization/{organization['id']}"))

            # Create ImagingStudy resource
            imaging_study = self._create_imaging_study(
                radiology_data,
                imaging_study_id,
                patient['id']
            )
            bundle['entry'].append(self._create_bundle_entry(imaging_study, f"ImagingStudy/{imaging_study['id']}"))

            # Create Observation resources for findings
            observation_refs = []
            findings = radiology_data.get('findings', {})

            # Abnormal findings
            for idx, finding_text in enumerate(findings.get('abnormal_findings', [])):
                observation = self._create_radiology_observation(
                    finding_text,
                    patient['id'],
                    imaging_study['id'],
                    'abnormal',
                    idx
                )
                observation_id = f"Observation/{observation['id']}"
                bundle['entry'].append(self._create_bundle_entry(observation, observation_id))
                observation_refs.append({'reference': observation_id})

            # Masses/lesions
            for idx, finding_text in enumerate(findings.get('masses_lesions', [])):
                observation = self._create_radiology_observation(
                    finding_text,
                    patient['id'],
                    imaging_study['id'],
                    'mass_lesion',
                    idx + 100  # Offset to avoid ID collisions
                )
                observation_id = f"Observation/{observation['id']}"
                bundle['entry'].append(self._create_bundle_entry(observation, observation_id))
                observation_refs.append({'reference': observation_id})

            # Create DiagnosticReport for radiology
            diagnostic_report = self._create_radiology_diagnostic_report(
                radiology_data,
                report_id,
                patient['id'],
                practitioner['id'],
                organization['id'],
                imaging_study['id'],
                observation_refs
            )
            bundle['entry'].append(self._create_bundle_entry(diagnostic_report, f"DiagnosticReport/{report_id}"))

            # Create Composition resource (radiology document)
            composition = self._create_radiology_composition(
                radiology_data,
                bundle_id,
                patient['id'],
                practitioner['id'],
                bundle['entry']
            )
            # Insert at beginning
            bundle['entry'].insert(0, self._create_bundle_entry(composition, f"Composition/{composition['id']}"))

            logger.info(f"Created radiology report FHIR bundle with {len(bundle['entry'])} entries")
            return bundle

        except Exception as e:
            logger.error(f"Radiology report FHIR conversion error: {e}")
            return self._create_error_bundle(str(e))

    # ========================================================================
    # RESOURCE CREATION HELPERS
    # ========================================================================

    def _create_bundle(self, bundle_id: str) -> Dict[str, Any]:
        """Create FHIR Bundle structure"""
        return {
            'resourceType': 'Bundle',
            'id': bundle_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/DocumentBundle'
                ]
            },
            'identifier': {
                'system': 'https://ndhm.in',
                'value': bundle_id
            },
            'type': 'document',
            'timestamp': datetime.utcnow().isoformat() + 'Z',
            'entry': []
        }

    def _create_patient(self, patient_info: Dict[str, Any], patient_id: str) -> Dict[str, Any]:
        """Create FHIR Patient resource"""
        patient = {
            'resourceType': 'Patient',
            'id': patient_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/Patient'
                ]
            },
            'identifier': []
        }

        # Add ABHA identifier if available
        if '@' in patient_id or 'abha' in patient_id.lower():
            patient['identifier'].append({
                'type': {
                    'coding': [{
                        'system': 'http://terminology.hl7.org/CodeSystem/v2-0203',
                        'code': 'MR',
                        'display': 'Medical record number'
                    }]
                },
                'system': self.code_systems['abdm_identifier'],
                'value': patient_id
            })
        else:
            # Regular MRN
            patient['identifier'].append({
                'system': 'https://hospital.local/mrn',
                'value': patient_id
            })

        # Add patient name
        name = patient_info.get('name', 'Unknown Patient')
        if name and name != 'Unknown Patient':
            patient['name'] = [{
                'text': name,
                'family': name.split()[-1] if ' ' in name else name,
                'given': name.split()[:-1] if ' ' in name else [name]
            }]

        # Add gender
        gender_map = {'male': 'male', 'female': 'female', 'm': 'male', 'f': 'female'}
        gender = patient_info.get('gender', '').lower()
        if gender in gender_map:
            patient['gender'] = gender_map[gender]

        # Add age (as birthDate approximation)
        age = patient_info.get('age')
        if age:
            try:
                age_int = int(age)
                birth_year = datetime.now().year - age_int
                patient['birthDate'] = f"{birth_year}-01-01"
            except ValueError:
                pass

        return patient

    def _create_organization(
        self,
        org_info: Dict[str, Any],
        org_id: str,
        org_type: str = 'hospital'
    ) -> Dict[str, Any]:
        """Create FHIR Organization resource"""
        # Map org_type to SNOMED codes
        org_type_codes = {
            'laboratory': ('394802001', 'Clinical laboratory'),
            'pharmacy': ('264372000', 'Pharmacy'),
            'hospital': ('22232009', 'Hospital'),
            'imaging_center': ('722171005', 'Diagnostic imaging service')
        }

        snomed_code, display = org_type_codes.get(org_type, ('257622000', 'Healthcare facility'))

        organization = {
            'resourceType': 'Organization',
            'id': org_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/Organization'
                ]
            },
            'identifier': [{
                'system': self.code_systems['facility_identifier'],
                'value': org_id
            }],
            'type': [{
                'coding': [{
                    'system': self.code_systems['snomed'],
                    'code': snomed_code,
                    'display': display
                }]
            }]
        }

        # Add organization name
        name = org_info.get('name') or org_info.get('lab_name') or org_info.get('hospital_name', 'Healthcare Facility')
        if name:
            organization['name'] = name

        # Add address
        address = org_info.get('address')
        if address:
            organization['address'] = [{
                'text': address,
                'type': 'physical'
            }]

        # Add phone
        phone = org_info.get('phone')
        if phone:
            organization['telecom'] = [{
                'system': 'phone',
                'value': phone,
                'use': 'work'
            }]

        return organization

    def _create_practitioner(
        self,
        practitioner_id: str,
        name: Optional[str] = None,
        qualification: Optional[str] = None
    ) -> Dict[str, Any]:
        """Create FHIR Practitioner resource"""
        practitioner = {
            'resourceType': 'Practitioner',
            'id': practitioner_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/Practitioner'
                ]
            },
            'identifier': [{
                'system': self.code_systems['practitioner_identifier'],
                'value': practitioner_id
            }]
        }

        # Add name if provided
        if name:
            practitioner['name'] = [{
                'text': name,
                'family': name.split()[-1] if ' ' in name else name,
                'given': name.split()[:-1] if ' ' in name else [name],
                'prefix': ['Dr.']
            }]

        # Add qualification if provided
        if qualification:
            practitioner['qualification'] = [{
                'code': {
                    'coding': [{
                        'system': 'http://terminology.hl7.org/CodeSystem/v2-0360',
                        'code': 'MD',
                        'display': qualification
                    }],
                    'text': qualification
                }
            }]

        return practitioner

    def _create_observation(
        self,
        test: Dict[str, Any],
        patient_id: str,
        org_id: str,
        index: int
    ) -> Dict[str, Any]:
        """Create FHIR Observation resource for lab test"""
        obs_id = str(uuid.uuid4())
        test_name = test.get('name', '').lower()

        # Try to find LOINC code
        loinc_code = None
        for key, code in self.loinc_mappings.items():
            if key in test_name:
                loinc_code = code
                break

        observation = {
            'resourceType': 'Observation',
            'id': obs_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/Observation'
                ]
            },
            'status': 'final',
            'code': {
                'coding': [],
                'text': test.get('name', 'Unknown Test')
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'performer': [{
                'reference': f"Organization/{org_id}"
            }],
            'effectiveDateTime': datetime.utcnow().isoformat() + 'Z'
        }

        # Add LOINC code if found
        if loinc_code:
            observation['code']['coding'].append({
                'system': self.code_systems['loinc'],
                'code': loinc_code,
                'display': test.get('name', 'Unknown Test')
            })

        # Add value
        test_value = test.get('value', '')
        test_unit = test.get('unit', '')

        try:
            # Try numeric value
            numeric_value = float(str(test_value).replace('<', '').replace('>', ''))
            observation['valueQuantity'] = {
                'value': numeric_value,
                'unit': test_unit,
                'system': self.code_systems['ucum'],
                'code': test_unit
            }
        except (ValueError, AttributeError):
            # Use string value
            observation['valueString'] = str(test_value)

        # Add reference range
        reference = test.get('reference_range', '')
        if reference and '-' in str(reference):
            try:
                parts = str(reference).split('-')
                low = float(parts[0].strip().replace('<', '').replace('>', ''))
                high = float(parts[1].strip().replace('<', '').replace('>', ''))

                observation['referenceRange'] = [{
                    'low': {
                        'value': low,
                        'unit': test_unit,
                        'system': self.code_systems['ucum'],
                        'code': test_unit
                    },
                    'high': {
                        'value': high,
                        'unit': test_unit,
                        'system': self.code_systems['ucum'],
                        'code': test_unit
                    }
                }]
            except (ValueError, IndexError):
                pass

        # Add interpretation (Normal/High/Low)
        status = test.get('status', '').lower()
        if status in ['high', 'low', 'normal']:
            interpretation_code = {
                'high': 'H',
                'low': 'L',
                'normal': 'N'
            }[status]

            observation['interpretation'] = [{
                'coding': [{
                    'system': 'http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation',
                    'code': interpretation_code,
                    'display': status.capitalize()
                }]
            }]

        return observation

    def _create_diagnostic_report(
        self,
        lab_data: Dict[str, Any],
        report_id: str,
        patient_id: str,
        org_id: str,
        practitioner_id: str,
        observation_refs: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """Create FHIR DiagnosticReport resource for lab"""
        diagnostic_report = {
            'resourceType': 'DiagnosticReport',
            'id': report_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportLab'
                ]
            },
            'status': 'final',
            'category': [{
                'coding': [{
                    'system': self.code_systems['snomed'],
                    'code': '108252007',
                    'display': 'Laboratory procedure'
                }]
            }],
            'code': {
                'coding': [{
                    'system': self.code_systems['loinc'],
                    'code': '11502-2',
                    'display': 'Laboratory report'
                }],
                'text': 'Laboratory Report'
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'performer': [{
                'reference': f"Organization/{org_id}"
            }],
            'result': observation_refs
        }

        # Add results interpreter (practitioner)
        if practitioner_id:
            diagnostic_report['resultsInterpreter'] = [{
                'reference': f"Practitioner/{practitioner_id}"
            }]

        # Add issued date
        collection_date = lab_data.get('dates', {}).get('collection')
        if collection_date:
            diagnostic_report['issued'] = collection_date
        else:
            diagnostic_report['issued'] = datetime.utcnow().isoformat() + 'Z'

        # Add conclusion/comments
        comments = lab_data.get('comments', [])
        if comments:
            diagnostic_report['conclusion'] = '\n'.join(comments)

        return diagnostic_report

    def _create_medication(self, med_data: Any, index: int) -> Dict[str, Any]:
        """Create FHIR Medication resource"""
        # Handle both dict and Medication dataclass
        if hasattr(med_data, 'name'):
            med_name = med_data.name
            dosage = getattr(med_data, 'dosage', None)
        else:
            med_name = med_data.get('name', 'Unknown Medication')
            dosage = med_data.get('dosage')

        med_id = str(uuid.uuid4())

        medication = {
            'resourceType': 'Medication',
            'id': med_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/Medication'
                ]
            },
            'code': {
                'coding': [],
                'text': med_name
            }
        }

        # Try to find SNOMED code
        med_name_lower = med_name.lower()
        for key, code in self.medication_snomed.items():
            if key in med_name_lower:
                medication['code']['coding'].append({
                    'system': self.code_systems['snomed'],
                    'code': code,
                    'display': med_name
                })
                break

        # Add form if available
        if dosage:
            medication['form'] = {
                'text': str(dosage)
            }

        return medication

    def _create_medication_request(
        self,
        med_data: Any,
        patient_id: str,
        practitioner_id: str,
        medication_id: str,
        index: int
    ) -> Dict[str, Any]:
        """Create FHIR MedicationRequest resource"""
        # Handle both dict and Medication dataclass
        if hasattr(med_data, 'name'):
            frequency = getattr(med_data, 'frequency', None)
            duration = getattr(med_data, 'duration', None)
            instructions = getattr(med_data, 'instructions', None)
            quantity = getattr(med_data, 'quantity', None)
        else:
            frequency = med_data.get('frequency')
            duration = med_data.get('duration')
            instructions = med_data.get('instructions')
            quantity = med_data.get('quantity')

        request_id = str(uuid.uuid4())

        medication_request = {
            'resourceType': 'MedicationRequest',
            'id': request_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/MedicationRequest'
                ]
            },
            'status': 'active',
            'intent': 'order',
            'medicationReference': {
                'reference': f"Medication/{medication_id}"
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'requester': {
                'reference': f"Practitioner/{practitioner_id}"
            },
            'authoredOn': datetime.utcnow().isoformat() + 'Z'
        }

        # Add dosage instructions
        if frequency or duration or instructions:
            dosage_instruction = {}

            if instructions:
                dosage_instruction['text'] = str(instructions)

            if frequency:
                dosage_instruction['timing'] = {
                    'code': {
                        'text': str(frequency)
                    }
                }

            if duration:
                dosage_instruction['duration'] = {
                    'text': str(duration)
                }

            medication_request['dosageInstruction'] = [dosage_instruction]

        # Add dispense request
        if quantity:
            medication_request['dispenseRequest'] = {
                'quantity': {
                    'value': int(quantity) if isinstance(quantity, (int, str)) and str(quantity).isdigit() else 30,
                    'unit': 'tablet'
                }
            }

        return medication_request

    def _create_prescription_composition(
        self,
        prescription_data: Dict[str, Any],
        composition_id: str,
        patient_id: str,
        practitioner_id: str,
        bundle_entries: List[Dict]
    ) -> Dict[str, Any]:
        """Create FHIR Composition resource for prescription"""
        composition = {
            'resourceType': 'Composition',
            'id': composition_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/PrescriptionRecord'
                ]
            },
            'status': 'final',
            'type': {
                'coding': [{
                    'system': self.code_systems['snomed'],
                    'code': '440545006',
                    'display': 'Prescription record'
                }],
                'text': 'Prescription'
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'date': datetime.utcnow().isoformat() + 'Z',
            'author': [{
                'reference': f"Practitioner/{practitioner_id}"
            }],
            'title': 'Prescription Record',
            'section': [{
                'title': 'Medications',
                'code': {
                    'coding': [{
                        'system': self.code_systems['snomed'],
                        'code': '10160-0',
                        'display': 'Medication List'
                    }]
                },
                'entry': [
                    {'reference': entry['fullUrl']}
                    for entry in bundle_entries
                    if 'MedicationRequest' in entry['fullUrl']
                ]
            }]
        }

        return composition

    def _create_encounter(
        self,
        discharge_data: Dict[str, Any],
        encounter_id: str,
        patient_id: str,
        practitioner_id: str,
        organization_id: str
    ) -> Dict[str, Any]:
        """Create FHIR Encounter resource for hospital admission"""
        encounter = {
            'resourceType': 'Encounter',
            'id': encounter_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/Encounter'
                ]
            },
            'status': 'finished',
            'class': {
                'system': 'http://terminology.hl7.org/CodeSystem/v3-ActCode',
                'code': 'IMP',
                'display': 'inpatient encounter'
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'participant': [{
                'individual': {
                    'reference': f"Practitioner/{practitioner_id}"
                }
            }],
            'serviceProvider': {
                'reference': f"Organization/{organization_id}"
            }
        }

        # Add period (admission and discharge dates)
        dates = discharge_data.get('dates', {})
        admission_date = dates.get('admission_date')
        discharge_date = dates.get('discharge_date')

        if admission_date or discharge_date:
            encounter['period'] = {}
            if admission_date:
                encounter['period']['start'] = admission_date
            if discharge_date:
                encounter['period']['end'] = discharge_date

        # Add length of stay
        length_of_stay = discharge_data.get('length_of_stay')
        if length_of_stay:
            encounter['length'] = {
                'value': length_of_stay,
                'unit': 'days',
                'system': self.code_systems['ucum'],
                'code': 'd'
            }

        return encounter

    def _create_condition(
        self,
        diagnosis_text: str,
        patient_id: str,
        encounter_id: str,
        index: int
    ) -> Dict[str, Any]:
        """Create FHIR Condition resource for diagnosis"""
        condition_id = str(uuid.uuid4())

        condition = {
            'resourceType': 'Condition',
            'id': condition_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/Condition'
                ]
            },
            'clinicalStatus': {
                'coding': [{
                    'system': 'http://terminology.hl7.org/CodeSystem/condition-clinical',
                    'code': 'active',
                    'display': 'Active'
                }]
            },
            'code': {
                'text': diagnosis_text
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'encounter': {
                'reference': f"Encounter/{encounter_id}"
            },
            'recordedDate': datetime.utcnow().isoformat() + 'Z'
        }

        # Try to extract ICD-10 code if present
        icd_match = re.search(r'\b([A-Z]\d{2}(?:\.\d+)?)\b', diagnosis_text)
        if icd_match:
            condition['code']['coding'] = [{
                'system': self.code_systems['icd10'],
                'code': icd_match.group(1),
                'display': diagnosis_text
            }]

        return condition

    def _create_procedure(
        self,
        procedure_data: Dict[str, Any],
        patient_id: str,
        encounter_id: str,
        practitioner_id: str,
        index: int
    ) -> Dict[str, Any]:
        """Create FHIR Procedure resource"""
        procedure_id = str(uuid.uuid4())

        # Handle both dict and string formats
        if isinstance(procedure_data, dict):
            procedure_name = procedure_data.get('name', 'Unknown Procedure')
            procedure_date = procedure_data.get('date')
        else:
            procedure_name = str(procedure_data)
            procedure_date = None

        procedure = {
            'resourceType': 'Procedure',
            'id': procedure_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/Procedure'
                ]
            },
            'status': 'completed',
            'code': {
                'text': procedure_name
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'encounter': {
                'reference': f"Encounter/{encounter_id}"
            },
            'performer': [{
                'actor': {
                    'reference': f"Practitioner/{practitioner_id}"
                }
            }]
        }

        # Add performed date if available
        if procedure_date:
            procedure['performedDateTime'] = procedure_date
        else:
            procedure['performedDateTime'] = datetime.utcnow().isoformat() + 'Z'

        return procedure

    def _create_medication_statement(
        self,
        med_data: Dict[str, Any],
        patient_id: str,
        index: int
    ) -> Dict[str, Any]:
        """Create FHIR MedicationStatement resource for discharge medications"""
        statement_id = str(uuid.uuid4())

        med_name = med_data.get('name', 'Unknown Medication')
        dosage = med_data.get('dosage', '')
        frequency = med_data.get('frequency', '')

        statement = {
            'resourceType': 'MedicationStatement',
            'id': statement_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/MedicationStatement'
                ]
            },
            'status': 'active',
            'medicationCodeableConcept': {
                'text': med_name
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'dateAsserted': datetime.utcnow().isoformat() + 'Z'
        }

        # Add dosage
        if dosage or frequency:
            statement['dosage'] = [{
                'text': f"{dosage} {frequency}".strip()
            }]

        return statement

    def _create_clinical_impression(
        self,
        discharge_data: Dict[str, Any],
        patient_id: str,
        encounter_id: str,
        practitioner_id: str
    ) -> Dict[str, Any]:
        """Create FHIR ClinicalImpression resource for discharge summary"""
        impression_id = str(uuid.uuid4())

        impression = {
            'resourceType': 'ClinicalImpression',
            'id': impression_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/ClinicalImpression'
                ]
            },
            'status': 'completed',
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'encounter': {
                'reference': f"Encounter/{encounter_id}"
            },
            'assessor': {
                'reference': f"Practitioner/{practitioner_id}"
            },
            'date': datetime.utcnow().isoformat() + 'Z'
        }

        # Add summary from sections
        summary_parts = []

        sections = discharge_data.get('sections', {})
        if 'hospital_course' in sections:
            summary_parts.append(f"Hospital Course: {sections['hospital_course'][:200]}")

        patient_condition = discharge_data.get('patient_condition')
        if patient_condition:
            summary_parts.append(f"Discharge Condition: {patient_condition}")

        if summary_parts:
            impression['summary'] = '. '.join(summary_parts)

        return impression

    def _create_discharge_composition(
        self,
        discharge_data: Dict[str, Any],
        composition_id: str,
        patient_id: str,
        practitioner_id: str,
        encounter_id: str,
        bundle_entries: List[Dict]
    ) -> Dict[str, Any]:
        """Create FHIR Composition resource for discharge summary"""
        composition = {
            'resourceType': 'Composition',
            'id': composition_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/DischargeSummaryRecord'
                ]
            },
            'status': 'final',
            'type': {
                'coding': [{
                    'system': self.code_systems['loinc'],
                    'code': '18842-5',
                    'display': 'Discharge summary'
                }],
                'text': 'Discharge Summary'
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'encounter': {
                'reference': f"Encounter/{encounter_id}"
            },
            'date': datetime.utcnow().isoformat() + 'Z',
            'author': [{
                'reference': f"Practitioner/{practitioner_id}"
            }],
            'title': 'Discharge Summary',
            'section': []
        }

        # Add diagnosis section
        composition['section'].append({
            'title': 'Diagnoses',
            'code': {
                'coding': [{
                    'system': self.code_systems['loinc'],
                    'code': '11535-2',
                    'display': 'Hospital discharge diagnosis'
                }]
            },
            'entry': [
                {'reference': entry['fullUrl']}
                for entry in bundle_entries
                if 'Condition' in entry['fullUrl']
            ]
        })

        # Add procedure section
        composition['section'].append({
            'title': 'Procedures',
            'code': {
                'coding': [{
                    'system': self.code_systems['loinc'],
                    'code': '29554-3',
                    'display': 'Procedure'
                }]
            },
            'entry': [
                {'reference': entry['fullUrl']}
                for entry in bundle_entries
                if 'Procedure' in entry['fullUrl']
            ]
        })

        # Add medications section
        composition['section'].append({
            'title': 'Discharge Medications',
            'code': {
                'coding': [{
                    'system': self.code_systems['loinc'],
                    'code': '10183-2',
                    'display': 'Hospital discharge medications'
                }]
            },
            'entry': [
                {'reference': entry['fullUrl']}
                for entry in bundle_entries
                if 'MedicationStatement' in entry['fullUrl']
            ]
        })

        return composition

    def _create_imaging_study(
        self,
        radiology_data: Dict[str, Any],
        study_id: str,
        patient_id: str
    ) -> Dict[str, Any]:
        """Create FHIR ImagingStudy resource"""
        imaging_study = {
            'resourceType': 'ImagingStudy',
            'id': study_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/ImagingStudy'
                ]
            },
            'status': 'available',
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'started': datetime.utcnow().isoformat() + 'Z'
        }

        # Add modality
        modality = radiology_data.get('modality', 'OT')
        modality_codes = {
            'ct': 'CT',
            'mri': 'MR',
            'xray': 'DX',
            'ultrasound': 'US',
            'pet': 'PT',
            'mammography': 'MG'
        }
        imaging_study['modality'] = [{
            'system': 'http://dicom.nema.org/resources/ontology/DCM',
            'code': modality_codes.get(modality, 'OT')
        }]

        # Add body site
        imaging_details = radiology_data.get('imaging_details', {})
        body_part = imaging_details.get('body_part')
        if body_part:
            imaging_study['description'] = f"Imaging of {body_part}"

        return imaging_study

    def _create_radiology_observation(
        self,
        finding_text: str,
        patient_id: str,
        imaging_study_id: str,
        finding_type: str,
        index: int
    ) -> Dict[str, Any]:
        """Create FHIR Observation resource for radiology finding"""
        obs_id = str(uuid.uuid4())

        observation = {
            'resourceType': 'Observation',
            'id': obs_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/Observation'
                ]
            },
            'status': 'final',
            'code': {
                'text': f"Imaging Finding - {finding_type.replace('_', ' ').title()}"
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'effectiveDateTime': datetime.utcnow().isoformat() + 'Z',
            'valueString': finding_text,
            'derivedFrom': [{
                'reference': f"ImagingStudy/{imaging_study_id}"
            }]
        }

        # Add category
        observation['category'] = [{
            'coding': [{
                'system': 'http://terminology.hl7.org/CodeSystem/observation-category',
                'code': 'imaging',
                'display': 'Imaging'
            }]
        }]

        return observation

    def _create_radiology_diagnostic_report(
        self,
        radiology_data: Dict[str, Any],
        report_id: str,
        patient_id: str,
        practitioner_id: str,
        organization_id: str,
        imaging_study_id: str,
        observation_refs: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        """Create FHIR DiagnosticReport resource for radiology"""
        diagnostic_report = {
            'resourceType': 'DiagnosticReport',
            'id': report_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportImaging'
                ]
            },
            'status': 'final',
            'category': [{
                'coding': [{
                    'system': self.code_systems['snomed'],
                    'code': '4201000179104',
                    'display': 'Imaging report'
                }]
            }],
            'code': {
                'text': 'Radiology Report'
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'performer': [{
                'reference': f"Organization/{organization_id}"
            }],
            'resultsInterpreter': [{
                'reference': f"Practitioner/{practitioner_id}"
            }],
            'imagingStudy': [{
                'reference': f"ImagingStudy/{imaging_study_id}"
            }],
            'result': observation_refs,
            'issued': datetime.utcnow().isoformat() + 'Z'
        }

        # Add conclusion/impression
        impression = radiology_data.get('impression_summary') or radiology_data.get('sections', {}).get('impression', '')
        if impression:
            diagnostic_report['conclusion'] = impression

        return diagnostic_report

    def _create_radiology_composition(
        self,
        radiology_data: Dict[str, Any],
        composition_id: str,
        patient_id: str,
        practitioner_id: str,
        bundle_entries: List[Dict]
    ) -> Dict[str, Any]:
        """Create FHIR Composition resource for radiology report"""
        composition = {
            'resourceType': 'Composition',
            'id': composition_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportRecord'
                ]
            },
            'status': 'final',
            'type': {
                'coding': [{
                    'system': self.code_systems['loinc'],
                    'code': '18748-4',
                    'display': 'Diagnostic imaging study'
                }],
                'text': 'Radiology Report'
            },
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'date': datetime.utcnow().isoformat() + 'Z',
            'author': [{
                'reference': f"Practitioner/{practitioner_id}"
            }],
            'title': 'Radiology Report',
            'section': [{
                'title': 'Imaging Findings',
                'code': {
                    'coding': [{
                        'system': self.code_systems['loinc'],
                        'code': '59776-5',
                        'display': 'Findings'
                    }]
                },
                'entry': [
                    {'reference': entry['fullUrl']}
                    for entry in bundle_entries
                    if 'Observation' in entry['fullUrl']
                ]
            }]
        }

        return composition

    def _create_lab_composition(
        self,
        composition_id: str,
        patient_id: str,
        practitioner_id: str,
        organization_id: str,
        diagnostic_report_id: str,
        document_ref_id: str,
        observation_refs: List[Dict[str, str]],
        lab_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Create ABDM-compliant FHIR Composition resource for lab report

        ABDM Requirements:
        - Composition MUST be entry[0]
        - subject: Patient reference
        - author: Practitioner reference
        - section[]: Contains DocumentReference entries for the report type
        """
        composition = {
            'resourceType': 'Composition',
            'id': composition_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/DiagnosticReportRecord'
                ]
            },
            'identifier': {
                'system': 'https://ndhm.in/composition',
                'value': composition_id
            },
            'status': 'final',
            'type': {
                'coding': [{
                    'system': self.code_systems['loinc'],
                    'code': '11502-2',
                    'display': 'Laboratory report'
                }],
                'text': 'Laboratory Report'
            },
            # subject: Patient reference
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'date': datetime.utcnow().isoformat() + 'Z',
            # author: Practitioner reference
            'author': [{
                'reference': f"Practitioner/{practitioner_id}"
            }],
            'title': 'Diagnostic Report - Lab',
            'custodian': {
                'reference': f"Organization/{organization_id}"
            },
            # section[]: Contains report type entries with DocumentReference
            'section': [
                {
                    'title': 'Lab Report',
                    'code': {
                        'coding': [{
                            'system': self.code_systems['loinc'],
                            'code': '11502-2',
                            'display': 'Laboratory report'
                        }]
                    },
                    # DocumentReference entry for the report
                    'entry': [
                        {'reference': f"DocumentReference/{document_ref_id}"}
                    ]
                },
                {
                    'title': 'Diagnostic Report',
                    'code': {
                        'coding': [{
                            'system': self.code_systems['snomed'],
                            'code': '721981007',
                            'display': 'Diagnostic report'
                        }]
                    },
                    'entry': [
                        {'reference': f"DiagnosticReport/{diagnostic_report_id}"}
                    ]
                },
                {
                    'title': 'Lab Results',
                    'code': {
                        'coding': [{
                            'system': self.code_systems['loinc'],
                            'code': '26436-6',
                            'display': 'Laboratory studies'
                        }]
                    },
                    'entry': observation_refs
                }
            ]
        }

        return composition

    def _create_document_reference(
        self,
        doc_ref_id: str,
        patient_id: str,
        practitioner_id: str,
        organization_id: str,
        doc_type: str,
        data: Dict[str, Any],
        document_base64: Optional[str] = None,
        content_type: str = "application/pdf",
        filename: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Create FHIR DocumentReference resource for ABDM compliance

        DocumentReference provides metadata about the document and links to the actual content.
        The original uploaded document is attached as base64 encoded data.

        Args:
            doc_ref_id: Unique ID for the DocumentReference
            patient_id: Patient reference ID
            practitioner_id: Practitioner reference ID
            organization_id: Organization reference ID
            doc_type: Type of document (lab_report, prescription, etc.)
            data: Extracted data dictionary
            document_base64: Base64 encoded original document bytes
            content_type: MIME type of the document (default: application/pdf)
            filename: Original filename of the document
        """
        # Map document types to LOINC codes
        doc_type_codes = {
            'lab_report': ('11502-2', 'Laboratory report'),
            'prescription': ('57833-6', 'Prescription'),
            'discharge_summary': ('18842-5', 'Discharge summary'),
            'radiology_report': ('18748-4', 'Diagnostic imaging study'),
            'medical_certificate': ('47420-5', 'Functional status assessment')
        }

        loinc_code, display = doc_type_codes.get(doc_type, ('34133-9', 'Summary of episode note'))

        # Build the attachment object
        attachment = {
            'contentType': content_type,
            'language': 'en-IN',
            'title': filename or display,
            'creation': datetime.utcnow().isoformat() + 'Z'
        }

        # Attach the original document as base64 encoded data
        if document_base64:
            attachment['data'] = document_base64
            # Calculate size from base64 (approximate)
            attachment['size'] = len(document_base64) * 3 // 4

        document_reference = {
            'resourceType': 'DocumentReference',
            'id': doc_ref_id,
            'meta': {
                'versionId': '1',
                'lastUpdated': datetime.utcnow().isoformat() + 'Z',
                'profile': [
                    'https://nrces.in/ndhm/fhir/r4/StructureDefinition/DocumentReference'
                ]
            },
            'identifier': [{
                'system': 'https://ndhm.in/document',
                'value': doc_ref_id
            }],
            'status': 'current',
            'docStatus': 'final',
            'type': {
                'coding': [{
                    'system': self.code_systems['loinc'],
                    'code': loinc_code,
                    'display': display
                }],
                'text': display
            },
            'category': [{
                'coding': [{
                    'system': 'http://hl7.org/fhir/ValueSet/document-classcodes',
                    'code': 'clinical-note',
                    'display': 'Clinical Note'
                }]
            }],
            'subject': {
                'reference': f"Patient/{patient_id}"
            },
            'date': datetime.utcnow().isoformat() + 'Z',
            'author': [{
                'reference': f"Practitioner/{practitioner_id}"
            }],
            'custodian': {
                'reference': f"Organization/{organization_id}"
            },
            'content': [{
                'attachment': attachment
            }],
            'context': {
                'facilityType': {
                    'coding': [{
                        'system': self.code_systems['snomed'],
                        'code': '394802001',
                        'display': 'Clinical laboratory'
                    }]
                },
                'practiceSetting': {
                    'coding': [{
                        'system': self.code_systems['snomed'],
                        'code': '394596001',
                        'display': 'Laboratory medicine'
                    }]
                }
            }
        }

        # Add description based on document type
        if doc_type == 'lab_report':
            lab_info = data.get('lab_info', {})
            lab_name = lab_info.get('name', 'Clinical Laboratory')
            test_count = len(data.get('tests', []))
            document_reference['description'] = f"Laboratory report from {lab_name} with {test_count} tests"

        return document_reference

    def _create_bundle_entry(self, resource: Dict[str, Any], full_url: str) -> Dict[str, Any]:
        """Create bundle entry for a resource"""
        return {
            'fullUrl': f"{self.base_url}/{full_url}",
            'resource': resource
        }

    def _create_error_bundle(self, error_message: str) -> Dict[str, Any]:
        """Create error bundle"""
        return {
            'resourceType': 'OperationOutcome',
            'issue': [{
                'severity': 'error',
                'code': 'processing',
                'diagnostics': error_message
            }]
        }

    def validate_fhir_resource(self, resource: Dict[str, Any]) -> bool:
        """
        Validate FHIR resource structure (basic validation)

        Args:
            resource: FHIR resource to validate

        Returns:
            True if valid, False otherwise
        """
        try:
            # Check required fields
            if 'resourceType' not in resource:
                logger.error("Missing resourceType")
                return False

            if 'id' not in resource:
                logger.error("Missing id")
                return False

            logger.info(f"Resource {resource['resourceType']} validated successfully")
            return True

        except Exception as e:
            logger.error(f"Validation error: {e}")
            return False
