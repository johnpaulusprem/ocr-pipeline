#!/usr/bin/env python3
"""
Prescription Parser

Advanced prescription document parsing with medical terminology extraction,
dosage analysis, and structured data output for healthcare systems.
"""

import re
import logging
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime
import spacy
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Medication:
    """Structured medication information"""
    name: str
    strength: str
    dosage_form: str
    quantity: str
    directions: str
    refills: int
    generic_name: Optional[str] = None
    ndc_number: Optional[str] = None
    confidence: float = 0.0


@dataclass
class Prescriber:
    """Prescriber information"""
    name: str
    npi: Optional[str] = None
    dea_number: Optional[str] = None
    phone: Optional[str] = None
    address: Optional[str] = None
    specialty: Optional[str] = None


@dataclass
class Patient:
    """Patient information"""
    name: str
    date_of_birth: Optional[str] = None
    address: Optional[str] = None
    phone: Optional[str] = None
    gender: Optional[str] = None
    mrn: Optional[str] = None


@dataclass
class PrescriptionData:
    """Complete prescription data structure"""
    prescription_id: Optional[str]
    date_prescribed: str
    patient: Patient
    prescriber: Prescriber
    medications: List[Medication]
    pharmacy_info: Optional[Dict[str, str]] = None
    insurance_info: Optional[Dict[str, str]] = None
    notes: Optional[str] = None
    confidence_score: float = 0.0
    extracted_from: str = ""


class PrescriptionParser:
    """Advanced prescription document parser"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.logger = logging.getLogger(__name__)
        
        # Initialize NLP model
        self.nlp = None
        self._load_nlp_model()
        
        # Common medication patterns
        self.medication_patterns = [
            r'(\w+(?:\s+\w+)*)\s+(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|units?)\s*(?:tablets?|capsules?|ml)?',
            r'(\w+(?:\s+\w+)*)\s+(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|units?)',
            r'(\w+)\s+(\d+(?:/\d+)?)\s*(mg|mcg|g)',
        ]
        
        # Prescription ID patterns
        self.rx_id_patterns = [
            r'(?:Rx|RX|Prescription)\s*(?:#|No\.?|Number)?\s*:?\s*([A-Z0-9]{6,15})',
            r'\b([A-Z]{2,3}\d{8,12})\b',
            r'(?:Script|Scrip)\s*(?:#|No\.?)?\s*:?\s*([A-Z0-9]{6,12})'
        ]
        
        # Date patterns
        self.date_patterns = [
            r'(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})',
            r'(\d{2,4}[/\-]\d{1,2}[/\-]\d{1,2})',
            r'((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{2,4})'
        ]
        
        # Common medical abbreviations
        self.medical_abbreviations = {
            'qd': 'once daily',
            'bid': 'twice daily', 
            'tid': 'three times daily',
            'qid': 'four times daily',
            'q4h': 'every 4 hours',
            'q6h': 'every 6 hours', 
            'q8h': 'every 8 hours',
            'q12h': 'every 12 hours',
            'prn': 'as needed',
            'ac': 'before meals',
            'pc': 'after meals',
            'hs': 'at bedtime',
            'po': 'by mouth',
            'iv': 'intravenous',
            'im': 'intramuscular',
            'sq': 'subcutaneous',
            'sl': 'sublingual'
        }
    
    def _load_nlp_model(self):
        """Load NLP model for text processing"""
        try:
            # Try to load medical NLP model
            self.nlp = spacy.load("en_core_sci_sm")
            self.logger.info("Loaded medical NLP model")
        except OSError:
            try:
                # Fallback to standard English model
                self.nlp = spacy.load("en_core_web_sm")
                self.logger.info("Loaded standard English NLP model")
            except OSError:
                self.logger.warning("No spaCy model available, using basic parsing")
                self.nlp = None
    
    def parse_prescription(self, text: str) -> PrescriptionData:
        """Parse prescription text and extract structured data"""
        self.logger.info("Starting prescription parsing")
        
        # Clean and preprocess text
        cleaned_text = self._preprocess_text(text)
        
        # Extract components
        prescription_id = self._extract_prescription_id(cleaned_text)
        date_prescribed = self._extract_date(cleaned_text)
        patient_info = self._extract_patient_info(cleaned_text)
        prescriber_info = self._extract_prescriber_info(cleaned_text)
        medications = self._extract_medications(cleaned_text)
        pharmacy_info = self._extract_pharmacy_info(cleaned_text)
        notes = self._extract_notes(cleaned_text)
        
        # Calculate overall confidence
        confidence = self._calculate_confidence(
            prescription_id, patient_info, prescriber_info, medications
        )
        
        prescription_data = PrescriptionData(
            prescription_id=prescription_id,
            date_prescribed=date_prescribed or datetime.now().strftime("%m/%d/%Y"),
            patient=patient_info,
            prescriber=prescriber_info,
            medications=medications,
            pharmacy_info=pharmacy_info,
            notes=notes,
            confidence_score=confidence,
            extracted_from=text[:100] + "..." if len(text) > 100 else text
        )
        
        self.logger.info(f"Prescription parsing completed with confidence: {confidence:.2f}")
        return prescription_data
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess prescription text"""
        # Remove extra whitespace
        from ...shared.text_utils import normalize_text
        text = normalize_text(text, remove_extra_spaces=True)
        
        # Fix common OCR errors in medical text
        ocr_corrections = {
            r'\b0(?=\d)': 'O',  # Zero to O in some contexts
            r'\bI(?=\d)': '1',  # I to 1 in numbers
            r'\b5(?=[a-zA-Z])': 'S',  # 5 to S in words
            r'\bmq\b': 'mg',  # common OCR error
            r'\brnl\b': 'ml',  # common OCR error
        }
        
        for pattern, replacement in ocr_corrections.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def _extract_prescription_id(self, text: str) -> Optional[str]:
        """Extract prescription ID/number"""
        for pattern in self.rx_id_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None
    
    def _extract_date(self, text: str) -> Optional[str]:
        """Extract prescription date"""
        for pattern in self.date_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None
    
    def _extract_patient_info(self, text: str) -> Patient:
        """Extract patient information"""
        # Patient name patterns
        name_patterns = [
            r'(?:Patient|Name):\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'(?:For|Patient):\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'^([A-Z][a-z]+\s+[A-Z][a-z]+)',  # Name at beginning
        ]
        
        name = None
        for pattern in name_patterns:
            match = re.search(pattern, text, re.MULTILINE)
            if match:
                name = match.group(1).strip()
                break
        
        # Date of birth
        dob_pattern = r'(?:DOB|Date of Birth):\s*(\d{1,2}[/\-]\d{1,2}[/\-]\d{2,4})'
        dob_match = re.search(dob_pattern, text, re.IGNORECASE)
        dob = dob_match.group(1) if dob_match else None
        
        # MRN (Medical Record Number)
        mrn_pattern = r'(?:MRN|Medical Record):\s*([A-Z0-9]{6,15})'
        mrn_match = re.search(mrn_pattern, text, re.IGNORECASE)
        mrn = mrn_match.group(1) if mrn_match else None
        
        # Gender
        gender_pattern = r'(?:Gender|Sex):\s*(Male|Female|M|F)'
        gender_match = re.search(gender_pattern, text, re.IGNORECASE)
        gender = gender_match.group(1) if gender_match else None
        
        return Patient(
            name=name or "Unknown Patient",
            date_of_birth=dob,
            mrn=mrn,
            gender=gender
        )
    
    def _extract_prescriber_info(self, text: str) -> Prescriber:
        """Extract prescriber information"""
        # Doctor name patterns
        doctor_patterns = [
            r'(?:Dr\.?|Doctor|Physician):\s*([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
            r'([A-Z][a-z]+\s+[A-Z][a-z]+),?\s*M\.?D\.?',
            r'Dr\.?\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)',
        ]
        
        name = None
        for pattern in doctor_patterns:
            match = re.search(pattern, text)
            if match:
                name = match.group(1).strip()
                break
        
        # NPI number
        npi_pattern = r'(?:NPI|National Provider):\s*(\d{10})'
        npi_match = re.search(npi_pattern, text, re.IGNORECASE)
        npi = npi_match.group(1) if npi_match else None
        
        # DEA number
        dea_pattern = r'(?:DEA|Drug Enforcement):\s*([A-Z]{2}\d{7})'
        dea_match = re.search(dea_pattern, text, re.IGNORECASE)
        dea = dea_match.group(1) if dea_match else None
        
        return Prescriber(
            name=name or "Unknown Prescriber",
            npi=npi,
            dea_number=dea
        )
    
    def _extract_medications(self, text: str) -> List[Medication]:
        """Extract medication information"""
        medications = []
        
        # Split text into potential medication blocks
        medication_blocks = self._identify_medication_blocks(text)
        
        for block in medication_blocks:
            medication = self._parse_medication_block(block)
            if medication:
                medications.append(medication)
        
        return medications
    
    def _identify_medication_blocks(self, text: str) -> List[str]:
        """Identify text blocks that likely contain medication information"""
        # Split by common separators
        lines = text.split('\n')
        blocks = []
        current_block = ""
        
        for line in lines:
            line = line.strip()
            if not line:
                if current_block:
                    blocks.append(current_block)
                    current_block = ""
                continue
            
            # Check if line looks like medication info
            if self._looks_like_medication(line):
                current_block += line + " "
            elif current_block:
                # Continue building current block
                current_block += line + " "
            else:
                # Start new block if it looks promising
                if any(word in line.lower() for word in ['take', 'tablet', 'capsule', 'mg', 'ml']):
                    current_block = line + " "
        
        if current_block:
            blocks.append(current_block)
        
        return blocks
    
    def _looks_like_medication(self, line: str) -> bool:
        """Check if a line looks like medication information"""
        medication_indicators = [
            'mg', 'mcg', 'ml', 'tablet', 'capsule', 'take', 'daily', 'twice',
            'morning', 'evening', 'bedtime', 'meal', 'refill'
        ]
        
        line_lower = line.lower()
        return any(indicator in line_lower for indicator in medication_indicators)
    
    def _parse_medication_block(self, block: str) -> Optional[Medication]:
        """Parse a medication block into structured data"""
        block = block.strip()
        if not block:
            return None
        
        # Try different medication patterns
        for pattern in self.medication_patterns:
            match = re.search(pattern, block, re.IGNORECASE)
            if match:
                name = match.group(1).strip()
                strength = f"{match.group(2)}{match.group(3)}"
                break
        else:
            # Fallback: extract first word as medication name
            words = block.split()
            name = words[0] if words else "Unknown Medication"
            strength = "Unknown"
        
        # Extract quantity
        qty_pattern = r'(?:Qty|Quantity):\s*(\d+)'
        qty_match = re.search(qty_pattern, block, re.IGNORECASE)
        quantity = qty_match.group(1) if qty_match else "30"  # Default
        
        # Extract directions
        directions = self._extract_directions(block)
        
        # Extract refills
        refill_pattern = r'(?:Refills?):\s*(\d+)'
        refill_match = re.search(refill_pattern, block, re.IGNORECASE)
        refills = int(refill_match.group(1)) if refill_match else 0
        
        # Determine dosage form
        dosage_form = self._determine_dosage_form(block)
        
        return Medication(
            name=name,
            strength=strength,
            dosage_form=dosage_form,
            quantity=quantity,
            directions=directions,
            refills=refills,
            confidence=0.8  # Base confidence
        )
    
    def _extract_directions(self, text: str) -> str:
        """Extract medication directions/instructions"""
        # Common direction patterns
        direction_patterns = [
            r'(?:Take|Use)\s+([^.]+)',
            r'(?:Directions?|Instructions?):\s*([^.]+)',
            r'(?:Sig|SIG):\s*([^.]+)'
        ]
        
        for pattern in direction_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                directions = match.group(1).strip()
                # Expand abbreviations
                for abbr, expansion in self.medical_abbreviations.items():
                    directions = re.sub(r'\b' + abbr + r'\b', expansion, directions, flags=re.IGNORECASE)
                return directions
        
        return "As directed"
    
    def _determine_dosage_form(self, text: str) -> str:
        """Determine medication dosage form"""
        forms = {
            'tablet': ['tablet', 'tab'],
            'capsule': ['capsule', 'cap'],
            'liquid': ['liquid', 'ml', 'solution'],
            'injection': ['injection', 'inj', 'vial'],
            'cream': ['cream', 'ointment', 'gel'],
            'inhaler': ['inhaler', 'puff']
        }
        
        text_lower = text.lower()
        for form, keywords in forms.items():
            if any(keyword in text_lower for keyword in keywords):
                return form
        
        return "tablet"  # Default
    
    def _extract_pharmacy_info(self, text: str) -> Optional[Dict[str, str]]:
        """Extract pharmacy information"""
        pharmacy_pattern = r'(?:Pharmacy|Dispensed by):\s*([^,\n]+)'
        match = re.search(pharmacy_pattern, text, re.IGNORECASE)
        
        if match:
            return {"name": match.group(1).strip()}
        
        return None
    
    def _extract_notes(self, text: str) -> Optional[str]:
        """Extract additional notes or comments"""
        note_patterns = [
            r'(?:Notes?|Comments?):\s*([^\n]+)',
            r'(?:Special Instructions?):\s*([^\n]+)'
        ]
        
        for pattern in note_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        
        return None
    
    def _calculate_confidence(self, prescription_id: Optional[str], 
                            patient: Patient, prescriber: Prescriber,
                            medications: List[Medication]) -> float:
        """Calculate overall confidence score"""
        confidence = 0.0
        
        # Prescription ID present
        if prescription_id:
            confidence += 0.2
        
        # Patient information completeness
        patient_score = 0.0
        if patient.name and patient.name != "Unknown Patient":
            patient_score += 0.5
        if patient.date_of_birth:
            patient_score += 0.3
        if patient.mrn:
            patient_score += 0.2
        confidence += patient_score * 0.3
        
        # Prescriber information
        prescriber_score = 0.0
        if prescriber.name and prescriber.name != "Unknown Prescriber":
            prescriber_score += 0.6
        if prescriber.npi:
            prescriber_score += 0.2
        if prescriber.dea_number:
            prescriber_score += 0.2
        confidence += prescriber_score * 0.2
        
        # Medications
        if medications:
            med_confidence = sum(med.confidence for med in medications) / len(medications)
            confidence += med_confidence * 0.3
        
        return min(confidence, 1.0)
    
    def to_dict(self, prescription_data: PrescriptionData) -> Dict[str, Any]:
        """Convert prescription data to dictionary"""
        return asdict(prescription_data)
    
    def to_fhir(self, prescription_data: PrescriptionData) -> Dict[str, Any]:
        """Convert prescription data to FHIR format"""
        # Simplified FHIR MedicationRequest format
        fhir_data = {
            "resourceType": "MedicationRequest",
            "id": prescription_data.prescription_id or "unknown",
            "status": "active",
            "intent": "order",
            "authoredOn": prescription_data.date_prescribed,
            "subject": {
                "display": prescription_data.patient.name
            },
            "requester": {
                "display": prescription_data.prescriber.name
            },
            "medicationCodeableConcept": {
                "text": ", ".join([med.name for med in prescription_data.medications])
            },
            "dosageInstruction": [
                {
                    "text": med.directions,
                    "doseAndRate": [{
                        "doseQuantity": {
                            "value": med.strength
                        }
                    }]
                }
                for med in prescription_data.medications
            ]
        }
        
        return fhir_data


if __name__ == "__main__":
    # Example usage
    parser = PrescriptionParser()
    
    sample_text = """
    Dr. John Smith, MD
    NPI: 1234567890
    DEA: BS1234567
    
    Patient: Jane Doe
    DOB: 01/15/1980
    MRN: MRN12345678
    
    Rx: 123456789
    Date: 12/15/2023
    
    Lisinopril 10mg tablets
    Take once daily
    Qty: 30
    Refills: 2
    
    Metformin 500mg tablets  
    Take twice daily with meals
    Qty: 60
    Refills: 5
    """
    
    result = parser.parse_prescription(sample_text)
    print("Parsed Prescription:")
    print(f"Patient: {result.patient.name}")
    print(f"Prescriber: {result.prescriber.name}")
    print(f"Medications: {len(result.medications)}")
    for med in result.medications:
        print(f"  - {med.name} {med.strength}: {med.directions}")
    print(f"Confidence: {result.confidence_score:.2f}")