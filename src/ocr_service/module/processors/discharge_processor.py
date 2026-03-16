"""
Specialized processor for discharge summary documents
"""

import re
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import logging

from ...core.models import EntityType

logger = logging.getLogger(__name__)

class DischargeProcessor:
    """Process discharge summary documents"""
    
    def __init__(self):
        self._init_discharge_patterns()
    
    def _init_discharge_patterns(self):
        """Initialize patterns for discharge summary data extraction"""
        
        # Section header patterns
        self.section_patterns = {
            'admission_diagnosis': r'(?:ADMISSION\s+DIAGNOSIS|ADMITTING\s+DIAGNOSIS)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'discharge_diagnosis': r'(?:DISCHARGE\s+DIAGNOSIS|FINAL\s+DIAGNOSIS)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'chief_complaint': r'(?:CHIEF\s+COMPLAINT|CC)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'history_present_illness': r'(?:HISTORY\s+OF\s+PRESENT\s+ILLNESS|HPI)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'hospital_course': r'(?:HOSPITAL\s+COURSE|CLINICAL\s+COURSE)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'procedures': r'(?:PROCEDURES?|OPERATIONS?)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'medications': r'(?:DISCHARGE\s+MEDICATIONS?|MEDICATIONS?\s+ON\s+DISCHARGE)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'follow_up': r'(?:FOLLOW\s*UP|FOLLOW[-\s]UP\s+INSTRUCTIONS?)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'allergies': r'(?:ALLERGIES?|KNOWN\s+ALLERGIES?)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'condition': r'(?:CONDITION\s+ON\s+DISCHARGE|DISCHARGE\s+CONDITION)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)'
        }
        
        # Vital signs patterns
        self.vital_patterns = {
            'temperature': r'(?:Temp|Temperature)\s*:?\s*(\d+\.?\d*)\s*°?[FC]?',
            'blood_pressure': r'(?:BP|Blood\s*Pressure)\s*:?\s*(\d+/\d+)',
            'heart_rate': r'(?:HR|Heart\s*Rate|Pulse)\s*:?\s*(\d+)',
            'respiratory_rate': r'(?:RR|Respiratory\s*Rate)\s*:?\s*(\d+)',
            'oxygen_saturation': r'(?:O2\s*Sat|Oxygen\s*Saturation|SpO2)\s*:?\s*(\d+)%?'
        }
        
        # Date patterns
        self.date_patterns = {
            'admission_date': r'(?:Admission\s+Date|Admit\s+Date|Date\s+of\s+Admission)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            'discharge_date': r'(?:Discharge\s+Date|Date\s+of\s+Discharge)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            'procedure_date': r'(?:Procedure\s+Date|Date\s+of\s+Procedure)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
        }
        
        # Provider patterns
        self.provider_patterns = {
            'attending': r'(?:Attending\s+Physician?|Attending)[:\s]*([A-Z][a-z]+(?:\s[A-Z][a-z]*)*,?\s*(?:MD|DO)?)',
            'resident': r'(?:Resident)[:\s]*([A-Z][a-z]+(?:\s[A-Z][a-z]*)*,?\s*(?:MD|DO)?)',
            'consultant': r'(?:Consultant)[:\s]*([A-Z][a-z]+(?:\s[A-Z][a-z]*)*,?\s*(?:MD|DO)?)'
        }
        
        # Diagnosis patterns
        self.diagnosis_patterns = {
            'primary': r'(?:Primary|1\.|Principal)\s*[:.]?\s*(.+?)(?:\n|2\.|Secondary|$)',
            'secondary': r'(?:Secondary|2\.)\s*[:.]?\s*(.+?)(?:\n|3\.|$)',
            'icd_code': r'\b([A-Z]\d{2}(?:\.\d+)?)\b'
        }
    
    def process(self, text: str, entities: Dict) -> Dict[str, Any]:
        """
        Process discharge summary text
        
        Args:
            text: OCR extracted text
            entities: Previously extracted entities
            
        Returns:
            Structured discharge summary data
        """
        result = {
            'sections': {},
            'diagnoses': {},
            'procedures': [],
            'medications': [],
            'vital_signs': {},
            'dates': {},
            'providers': {},
            'patient_condition': None,
            'follow_up_instructions': [],
            'allergies': [],
            'length_of_stay': None
        }
        
        # Extract sections
        result['sections'] = self._extract_sections(text)
        
        # Extract diagnoses
        result['diagnoses'] = self._extract_diagnoses(text, result['sections'])
        
        # Extract procedures
        result['procedures'] = self._extract_procedures(text, result['sections'])
        
        # Extract medications
        result['medications'] = self._extract_discharge_medications(text, result['sections'])
        
        # Extract vital signs
        result['vital_signs'] = self._extract_vital_signs(text)
        
        # Extract dates
        result['dates'] = self._extract_dates(text)
        
        # Extract providers
        result['providers'] = self._extract_providers(text)
        
        # Extract patient condition
        result['patient_condition'] = self._extract_condition(text, result['sections'])
        
        # Extract follow-up instructions
        result['follow_up_instructions'] = self._extract_followup(text, result['sections'])
        
        # Extract allergies
        result['allergies'] = self._extract_allergies(text, result['sections'])
        
        # Calculate length of stay
        result['length_of_stay'] = self._calculate_length_of_stay(result['dates'])
        
        return result
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """Extract major sections of the discharge summary"""
        sections = {}
        
        for section_name, pattern in self.section_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                content = match.group(1).strip()
                # Clean up content
                from ...shared.text_utils import normalize_text
                content = normalize_text(content, remove_extra_spaces=True)
                sections[section_name] = content
        
        return sections
    
    def _extract_diagnoses(self, text: str, sections: Dict[str, str]) -> Dict[str, List[str]]:
        """Extract diagnoses from discharge summary"""
        diagnoses = {
            'admission': [],
            'discharge': [],
            'primary': [],
            'secondary': [],
            'icd_codes': []
        }
        
        # Extract from specific diagnosis sections
        if 'admission_diagnosis' in sections:
            diagnoses['admission'] = self._parse_diagnosis_list(sections['admission_diagnosis'])
        
        if 'discharge_diagnosis' in sections:
            diagnoses['discharge'] = self._parse_diagnosis_list(sections['discharge_diagnosis'])
        
        # Extract primary and secondary diagnoses
        for diag_type, pattern in self.diagnosis_patterns.items():
            if diag_type == 'icd_code':
                codes = re.findall(pattern, text)
                diagnoses['icd_codes'] = codes
            else:
                match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
                if match:
                    diagnosis_text = match.group(1).strip()
                    diagnoses[diag_type].append(diagnosis_text)
        
        return diagnoses
    
    def _parse_diagnosis_list(self, diagnosis_text: str) -> List[str]:
        """Parse a list of diagnoses"""
        # Split on common separators
        separators = [r'\d+\.', r'-', r';', r'\n']
        diagnoses = [diagnosis_text]
        
        for separator in separators:
            new_diagnoses = []
            for diag in diagnoses:
                parts = re.split(separator, diag)
                new_diagnoses.extend(part.strip() for part in parts if part.strip())
            diagnoses = new_diagnoses
        
        # Clean up and filter
        clean_diagnoses = []
        for diag in diagnoses:
            diag = diag.strip()
            if len(diag) > 5 and not re.match(r'^\d+$', diag):
                clean_diagnoses.append(diag)
        
        return clean_diagnoses
    
    def _extract_procedures(self, text: str, sections: Dict[str, str]) -> List[Dict[str, Any]]:
        """Extract procedures performed during admission"""
        procedures = []
        
        # Look in procedures section
        if 'procedures' in sections:
            procedure_text = sections['procedures']
            procedure_list = self._parse_procedure_list(procedure_text)
            procedures.extend(procedure_list)
        
        # Look for procedure patterns in full text
        procedure_patterns = [
            r'(?:underwent|performed|procedure)\s+(.+?)(?:\.|$|\n)',
            r'(?:surgery|operation)\s*:?\s*(.+?)(?:\.|$|\n)',
            r'(?:intervention|treatment)\s*:?\s*(.+?)(?:\.|$|\n)'
        ]
        
        for pattern in procedure_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                procedure_name = match.group(1).strip()
                if len(procedure_name) > 5:
                    procedures.append({
                        'name': procedure_name,
                        'type': 'identified_from_text'
                    })
        
        return procedures
    
    def _parse_procedure_list(self, procedure_text: str) -> List[Dict[str, Any]]:
        """Parse list of procedures"""
        procedures = []
        
        # Split on common separators
        items = re.split(r'[\d+\.\-;]', procedure_text)
        
        for item in items:
            item = item.strip()
            if len(item) > 5:
                # Try to extract date if present
                date_match = re.search(r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', item)
                procedure_date = date_match.group(1) if date_match else None
                
                # Remove date from procedure name
                procedure_name = re.sub(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}', '', item).strip()
                
                procedures.append({
                    'name': procedure_name,
                    'date': procedure_date,
                    'type': 'from_procedure_section'
                })
        
        return procedures
    
    def _extract_discharge_medications(self, text: str, sections: Dict[str, str]) -> List[Dict[str, str]]:
        """Extract discharge medications"""
        medications = []
        
        # Look in medications section
        if 'medications' in sections:
            med_text = sections['medications']
            med_list = self._parse_medication_list(med_text)
            medications.extend(med_list)
        
        return medications
    
    def _parse_medication_list(self, med_text: str) -> List[Dict[str, str]]:
        """Parse list of medications"""
        medications = []
        
        # Split on common separators
        lines = med_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if len(line) > 3:
                # Remove numbering and bullets
                line = re.sub(r'^\d+\.?\s*', '', line)
                line = re.sub(r'^[-*•]\s*', '', line)
                
                if line:
                    # Try to parse medication components
                    med_info = self._parse_single_medication(line)
                    medications.append(med_info)
        
        return medications
    
    def _parse_single_medication(self, med_line: str) -> Dict[str, str]:
        """Parse a single medication line"""
        med_info = {
            'name': '',
            'dosage': '',
            'frequency': '',
            'instructions': med_line  # Keep original as fallback
        }
        
        # Extract medication name (usually first word(s))
        name_match = re.match(r'^([A-Za-z\s\-]+)', med_line)
        if name_match:
            med_info['name'] = name_match.group(1).strip()
        
        # Extract dosage
        dosage_match = re.search(r'(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|units?)', med_line, re.IGNORECASE)
        if dosage_match:
            med_info['dosage'] = f"{dosage_match.group(1)}{dosage_match.group(2)}"
        
        # Extract frequency
        frequency_patterns = [
            r'\b(once|twice|three times|four times)\s*(daily|day)\b',
            r'\b(bid|tid|qid|qd)\b',
            r'\b(every\s+\d+\s+hours?)\b'
        ]
        
        for pattern in frequency_patterns:
            freq_match = re.search(pattern, med_line, re.IGNORECASE)
            if freq_match:
                med_info['frequency'] = freq_match.group(0)
                break
        
        return med_info
    
    def _extract_vital_signs(self, text: str) -> Dict[str, str]:
        """Extract vital signs"""
        vital_signs = {}
        
        for vital_type, pattern in self.vital_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                vital_signs[vital_type] = match.group(1)
        
        return vital_signs
    
    def _extract_dates(self, text: str) -> Dict[str, str]:
        """Extract important dates"""
        dates = {}
        
        for date_type, pattern in self.date_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                dates[date_type] = match.group(1)
        
        return dates
    
    def _extract_providers(self, text: str) -> Dict[str, str]:
        """Extract healthcare providers"""
        providers = {}
        
        for provider_type, pattern in self.provider_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                providers[provider_type] = match.group(1).strip()
        
        return providers
    
    def _extract_condition(self, text: str, sections: Dict[str, str]) -> Optional[str]:
        """Extract patient condition on discharge"""
        # Look in condition section first
        if 'condition' in sections:
            return sections['condition']
        
        # Look for condition patterns
        condition_patterns = [
            r'(?:patient|condition)\s+(?:is|was)\s+(.+?)(?:\.|$|\n)',
            r'(?:stable|improved|unchanged|critical)\s+condition',
            r'condition\s*:?\s*(.+?)(?:\.|$|\n)'
        ]
        
        for pattern in condition_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                condition = match.group(1 if len(match.groups()) > 0 else 0).strip()
                if len(condition) > 3:
                    return condition
        
        return None
    
    def _extract_followup(self, text: str, sections: Dict[str, str]) -> List[str]:
        """Extract follow-up instructions"""
        followup_instructions = []
        
        # Look in follow-up section
        if 'follow_up' in sections:
            followup_text = sections['follow_up']
            instructions = self._parse_followup_list(followup_text)
            followup_instructions.extend(instructions)
        
        # Look for follow-up patterns in full text
        followup_patterns = [
            r'(?:follow\s*up|return)\s+(?:with|to)\s+(.+?)(?:\.|$|\n)',
            r'(?:appointment|visit)\s+(.+?)(?:\.|$|\n)',
            r'(?:see|contact)\s+(.+?)(?:in|within)\s+(.+?)(?:\.|$|\n)'
        ]
        
        for pattern in followup_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                instruction = match.group(0).strip()
                if len(instruction) > 10:
                    followup_instructions.append(instruction)
        
        return followup_instructions
    
    def _parse_followup_list(self, followup_text: str) -> List[str]:
        """Parse follow-up instructions list"""
        instructions = []
        
        # Split on common separators
        items = re.split(r'[\d+\.\-;]', followup_text)
        
        for item in items:
            item = item.strip()
            if len(item) > 10:
                instructions.append(item)
        
        return instructions
    
    def _extract_allergies(self, text: str, sections: Dict[str, str]) -> List[str]:
        """Extract patient allergies"""
        allergies = []
        
        # Look in allergies section
        if 'allergies' in sections:
            allergy_text = sections['allergies']
            allergy_list = self._parse_allergy_list(allergy_text)
            allergies.extend(allergy_list)
        
        return allergies
    
    def _parse_allergy_list(self, allergy_text: str) -> List[str]:
        """Parse list of allergies"""
        allergies = []
        
        # Handle "NKDA" or "No known allergies"
        if re.search(r'(?:nkda|no\s+known\s+(?:drug\s+)?allergies)', allergy_text, re.IGNORECASE):
            return ['No known drug allergies']
        
        # Split on common separators
        items = re.split(r'[,;]', allergy_text)
        
        for item in items:
            item = item.strip()
            if len(item) > 2:
                allergies.append(item)
        
        return allergies
    
    def _calculate_length_of_stay(self, dates: Dict[str, str]) -> Optional[int]:
        """Calculate length of stay in days"""
        if 'admission_date' in dates and 'discharge_date' in dates:
            try:
                admit_date = datetime.strptime(dates['admission_date'], '%m/%d/%Y')
                discharge_date = datetime.strptime(dates['discharge_date'], '%m/%d/%Y')
                
                length_of_stay = (discharge_date - admit_date).days
                return max(0, length_of_stay)  # Ensure non-negative
                
            except ValueError:
                # Try different date format
                try:
                    admit_date = datetime.strptime(dates['admission_date'], '%m/%d/%y')
                    discharge_date = datetime.strptime(dates['discharge_date'], '%m/%d/%y')
                    
                    length_of_stay = (discharge_date - admit_date).days
                    return max(0, length_of_stay)
                except ValueError as e:
                    logger.warning(f"Failed to parse discharge dates: {e}")
                    pass
        
        return None