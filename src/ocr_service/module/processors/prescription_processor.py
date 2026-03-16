"""
Specialized processor for prescription documents
"""

import re
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import logging

from ...core.models import Medication, EntityType

logger = logging.getLogger(__name__)

class PrescriptionProcessor:
    """Process prescription documents"""
    
    def __init__(self):
        self._init_prescription_patterns()
        self._init_medication_database()
    
    def _init_prescription_patterns(self):
        """Initialize patterns for prescription data extraction"""
        
        # Medication name patterns
        self.medication_patterns = {
            'generic_name': r'Generic[:\s]+([A-Za-z\s\-]+)',
            'brand_name': r'Brand[:\s]+([A-Za-z\s\-]+)', 
            'drug_name': r'(?:Drug|Medication)[:\s]+([A-Za-z\s\-]+)',
            'rx_name': r'^([A-Z][a-z]+(?:\s[A-Z][a-z]+)*)\s+\d'
        }
        
        # Dosage and strength patterns
        self.dosage_patterns = {
            'strength': r'(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|units?|iu)\b',
            'quantity': r'(?:Qty|Quantity|Disp|Dispense)[:\s#]*(\d+)',
            'day_supply': r'(?:Days?\s*Supply|Day\s*Supply)[:\s]*(\d+)',
            'refills': r'(?:Refill|Ref)[:\s]*(\d+)',
            'form': r'\b(tablet|capsule|liquid|cream|ointment|injection|inhaler|patch|drops?)s?\b'
        }
        
        # PATCH 4: Enhanced frequency/timing patterns for continuation lines
        self.sig_patterns = {
            'frequency': {
                'once_daily': r'\b(?:once|1x?|od)\s*(?:daily|day|qd|per\s*day)\b',
                'twice_daily': r'\b(?:twice|2x?|bd|bid)\s*(?:daily|day|per\s*day)\b',
                'three_times': r'\b(?:three\s*times|3x?|tid)\s*(?:daily|day|per\s*day)\b',
                'four_times': r'\b(?:four\s*times|4x?|qid)\s*(?:daily|day|per\s*day)\b',
                'every_hour': r'\b(?:every|q)\s*(\d+)\s*h(?:our)?s?\b',
                'as_needed': r'\b(?:as\s*needed|prn|sos|stat)\b',
                'at_bedtime': r'\b(?:at\s*bedtime|hs|qhs|bedtime)\b',
                'morning': r'\b(?:in\s*morning|qam|morning)\b',
                'evening': r'\b(?:in\s*evening|qpm|evening)\b'
            },
            'route': {
                'oral': r'\b(?:by\s*mouth|oral|po)\b',
                'topical': r'\b(?:apply|topical|topically)\b',
                'injection': r'\b(?:inject|injection|im|iv|sc)\b',
                'inhaled': r'\b(?:inhale|inhaled)\b',
                'rectal': r'\b(?:rectal|pr)\b',
                'eye_drops': r'\b(?:in\s*eye|ophthalmic)\b',
                'ear_drops': r'\b(?:in\s*ear|otic)\b'
            },
            'timing': {
                'with_food': r'\b(?:with\s*food|with\s*meals?|bf)\b',
                'without_food': r'\b(?:without\s*food|empty\s*stomach|af)\b',
                'before_meals': r'\b(?:before\s*(?:food|meals?)|ac|before\s*eating)\b',
                'after_meals': r'\b(?:after\s*(?:food|meals?)|pc|after\s*eating)\b',
                'bedtime': r'\b(?:at\s*bedtime|hs|before\s*bed)\b',
                'morning': r'\b(?:in\s*(?:the\s*)?morning|am|morning)\b',
                'afternoon': r'\b(?:in\s*(?:the\s*)?afternoon|afternoon)\b',
                'evening': r'\b(?:in\s*(?:the\s*)?evening|pm|evening)\b',
                'night': r'\b(?:at\s*night|night|bedtime)\b'
            },
            'duration': r'\b(?:for|x|continue\s*for)\s*(\d+)\s*(?:day|days|wk|wks|week|weeks|month|months)\b',
            'condition': r'\b(?:for|to\s*treat)\s*([a-zA-Z\s,]+?)(?:\.|$|,\s*[A-Z])'
        }
        
        # Prescriber information patterns
        self.prescriber_patterns = {
            'name': r'(?:Dr\.?\s*|Doctor\s*|Prescriber\s*:?\s*)([A-Z][a-z]+(?:\s+[A-Z][a-z]*)*)',
            'npi': r'(?:NPI\s*:?\s*)(\d{10})',
            'dea': r'(?:DEA\s*:?\s*)([A-Z]{2}\d{7})',
            'phone': r'(?:Phone|Tel)\s*:?\s*(\d{3}[-.]?\d{3}[-.]?\d{4})'
        }
        
        # Pharmacy information patterns
        self.pharmacy_patterns = {
            'name': r'(?:Pharmacy\s*:?\s*)([A-Za-z\s&\-\']+)',
            'address': r'(?:Address\s*:?\s*)([0-9\s\w\.,\-#]+)',
            'phone': r'(?:Pharmacy\s*Phone|Ph)\s*:?\s*(\d{3}[-.]?\d{3}[-.]?\d{4})'
        }
        
        # Date patterns
        self.date_patterns = {
            'prescribed': r'(?:Date\s*Prescribed|Rx\s*Date)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            'filled': r'(?:Date\s*Filled|Fill\s*Date)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            'written': r'(?:Written|Date)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
        }
    
    def _init_medication_database(self):
        """Initialize medication database for validation"""
        
        # PATCH 4: Frequency mapping for business calculations
        self.freq_map = {
            'od': 1, 'bd': 2, 'tid': 3, 'qid': 4,
            'once_daily': 1, 'twice_daily': 2, 'three_times': 3, 'four_times': 4,
            'qd': 1, 'bid': 2, 'qam': 1, 'qpm': 1,
            'hs': 1, 'qhs': 1, 'bedtime': 1,
            'prn': 'as_needed', 'sos': 'as_needed', 'stat': 'immediately'
        }
        
        # PATCH 4: Enhanced regex patterns for better medication detection
        self.freq_words = r'(?i)\b(od|bd|tid|qid|hs|qhs|qam|qpm|q\d+h|sos|stat|prn)\b'
        self.timing_words = r'(?i)\b(morning|afternoon|evening|night|before\s*food|after\s*food|bf|af|with\s*food|without\s*food|ac|pc|bedtime|hs)\b'
        self.dur_pattern = r'(?i)\b(?:for|x)\s*(\d+)\s*(day|days|wk|wks|week|weeks|month|months)\b'
        
        # Common medications with their typical strengths
        self.common_medications = {
            'metformin': ['500mg', '850mg', '1000mg'],
            'lisinopril': ['5mg', '10mg', '20mg', '40mg'],
            'atorvastatin': ['10mg', '20mg', '40mg', '80mg'],
            'omeprazole': ['20mg', '40mg'],
            'hydrochlorothiazide': ['12.5mg', '25mg', '50mg'],
            'acetaminophen': ['325mg', '500mg', '650mg'],
            'ibuprofen': ['200mg', '400mg', '600mg', '800mg'],
            'aspirin': ['81mg', '325mg'],
            'levothyroxine': ['25mcg', '50mcg', '75mcg', '100mcg', '125mcg'],
            'gabapentin': ['100mg', '300mg', '400mg', '600mg', '800mg']
        }
        
        # Drug interaction warnings (basic)
        self.interaction_warnings = {
            'warfarin': ['aspirin', 'ibuprofen', 'acetaminophen'],
            'metformin': ['alcohol'],
            'lisinopril': ['potassium']
        }
    
    def process(self, text: str, entities: Dict = None) -> Dict[str, Any]:
        """
        Process prescription text

        Args:
            text: OCR extracted text
            entities: Previously extracted entities (optional)

        Returns:
            Structured prescription data
        """
        if entities is None:
            entities = {}
        result = {
            'medications': [],
            'prescriber_info': {},
            'pharmacy_info': {},
            'patient_info': {},
            'dates': {},
            'instructions': {},
            'warnings': [],
            'validation_results': {}
        }
        
        # Extract medications with full details
        result['medications'] = self._extract_medications(text)
        
        # Extract prescriber information
        result['prescriber_info'] = self._extract_prescriber_info(text)
        
        # Extract pharmacy information
        result['pharmacy_info'] = self._extract_pharmacy_info(text)
        
        # Extract patient information
        result['patient_info'] = self._extract_patient_info(text)
        
        # Extract dates
        result['dates'] = self._extract_dates(text)
        
        # Extract special instructions
        result['instructions'] = self._extract_instructions(text)
        
        # Check for drug interactions and warnings
        result['warnings'] = self._check_warnings(result['medications'])
        
        # Validate prescription data
        result['validation_results'] = self._validate_prescription(result)
        
        return result
    
    def _extract_medications(self, text: str) -> List[Medication]:
        """Extract medication information"""
        medications = []
        
        # Split text into potential medication blocks
        medication_blocks = self._split_medications(text)
        
        for block in medication_blocks:
            medication = self._parse_medication_block(block)
            if medication and medication.name:
                medications.append(medication)
        
        return medications
    
    def _split_medications(self, text: str) -> List[str]:
        """Split text into individual medication blocks"""
        # Look for patterns that separate medications
        separators = [
            r'\n\s*\d+\.',  # Numbered list
            r'\n\s*-',      # Dashed list
            r'\n\s*\*',     # Bulleted list
            r'\n\s*Rx\s*#\d+',  # Prescription numbers
            r'\n(?=[A-Z][a-z]+\s+\d+(?:\.\d+)?\s*mg)'  # New medication starting
        ]
        
        blocks = [text]  # Start with full text
        
        for separator in separators:
            new_blocks = []
            for block in blocks:
                parts = re.split(separator, block)
                new_blocks.extend(part.strip() for part in parts if part.strip())
            blocks = new_blocks
        
        return blocks
    
    def _parse_medication_block(self, text: str) -> Optional[Medication]:
        """Parse a single medication block"""
        medication = Medication(name="")
        
        # Extract medication name
        name = self._extract_medication_name(text)
        if not name:
            return None
        
        medication.name = name
        
        # Extract dosage/strength
        medication.dosage = self._extract_dosage(text)
        
        # Extract quantity
        medication.quantity = self._extract_quantity(text)
        
        # Extract frequency
        medication.frequency = self._extract_frequency(text)
        
        # Extract route
        medication.route = self._extract_route(text)
        
        # Extract duration
        medication.duration = self._extract_duration(text)
        
        # Extract refills
        medication.refills = self._extract_refills(text)
        
        # Extract instructions/sig
        medication.instructions = self._extract_sig_instructions(text)
        
        return medication
    
    def _extract_medication_name(self, text: str) -> Optional[str]:
        """Extract medication name from text"""
        # Try various patterns to find medication name
        patterns = [
            r'^([A-Z][a-z]+(?:\s[A-Z][a-z]*)*)\s+\d',  # Name followed by number
            r'(?:Generic|Brand|Drug|Medication)\s*:?\s*([A-Za-z\s\-]+)',
            r'^([A-Za-z\s\-]+?)\s+(?:\d+(?:\.\d+)?)\s*(?:mg|mcg|g)',  # Name before strength
            r'^\s*([A-Z][A-Za-z\s\-]+?)(?:\s|$)',  # First capitalized word(s)
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text.strip(), re.MULTILINE)
            if match:
                name = match.group(1).strip()
                # Clean up the name
                from ...shared.text_utils import normalize_text
                name = normalize_text(name, remove_extra_spaces=True)
                if len(name) > 2 and not re.match(r'^\d+$', name):
                    return name
        
        return None
    
    def _extract_dosage(self, text: str) -> Optional[str]:
        """Extract medication dosage/strength"""
        pattern = r'(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|units?|iu)\b'
        match = re.search(pattern, text, re.IGNORECASE)
        
        if match:
            return f"{match.group(1)}{match.group(2)}"
        
        return None
    
    def _extract_quantity(self, text: str) -> Optional[int]:
        """Extract quantity to dispense"""
        patterns = [
            r'(?:Qty|Quantity|Disp|Dispense)\s*:?\s*#?(\d+)',
            r'#(\d+)',  # Just number with hash
            r'Quantity\s+(\d+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    return int(match.group(1))
                except ValueError:
                    continue
        
        return None
    
    def _extract_frequency(self, text: str) -> Optional[str]:
        """Extract dosing frequency"""
        for freq_name, pattern in self.sig_patterns['frequency'].items():
            if re.search(pattern, text, re.IGNORECASE):
                return freq_name.replace('_', ' ')
        
        return None
    
    def _extract_route(self, text: str) -> Optional[str]:
        """Extract route of administration"""
        for route_name, pattern in self.sig_patterns['route'].items():
            if re.search(pattern, text, re.IGNORECASE):
                return route_name
        
        return None
    
    def _extract_duration(self, text: str) -> Optional[str]:
        """Extract duration of treatment"""
        match = re.search(self.sig_patterns['duration'], text, re.IGNORECASE)
        if match:
            return match.group(0)
        
        return None
    
    def _extract_refills(self, text: str) -> Optional[int]:
        """Extract number of refills"""
        patterns = [
            r'(?:Refill|Ref)\s*:?\s*(\d+)',
            r'(\d+)\s*refills?',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    return int(match.group(1))
                except ValueError:
                    continue
        
        return None
    
    def _extract_sig_instructions(self, text: str) -> Optional[str]:
        """Extract sig (directions) instructions"""
        # Look for common sig instruction patterns
        sig_indicators = ['sig:', 'directions:', 'take', 'apply', 'use', 'inject']
        
        for indicator in sig_indicators:
            pattern = rf'{indicator}\s*(.+?)(?:\n|$|\.(?:\s|$))'
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                instructions = match.group(1).strip()
                if len(instructions) > 5:  # Reasonable length
                    return instructions
        
        return None
    
    def _extract_prescriber_info(self, text: str) -> Dict[str, str]:
        """Extract prescriber information"""
        prescriber_info = {}
        
        for info_type, pattern in self.prescriber_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                prescriber_info[info_type] = match.group(1).strip()
        
        return prescriber_info
    
    def _extract_pharmacy_info(self, text: str) -> Dict[str, str]:
        """Extract pharmacy information"""
        pharmacy_info = {}
        
        for info_type, pattern in self.pharmacy_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                pharmacy_info[info_type] = match.group(1).strip()
        
        return pharmacy_info
    
    def _extract_patient_info(self, text: str) -> Dict[str, str]:
        """Extract patient information"""
        patient_info = {}
        
        # Patient name
        name_patterns = [
            r'Patient\s*:?\s*([A-Z][a-z]+(?:\s[A-Z][a-z]*)*)',
            r'Name\s*:?\s*([A-Z][a-z]+(?:\s[A-Z][a-z]*)*)',
        ]
        
        for pattern in name_patterns:
            match = re.search(pattern, text)
            if match:
                patient_info['name'] = match.group(1).strip()
                break
        
        # DOB
        dob_pattern = r'(?:DOB|Date\s*of\s*Birth)\s*:?\s*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
        match = re.search(dob_pattern, text, re.IGNORECASE)
        if match:
            patient_info['dob'] = match.group(1)
        
        # Address
        address_pattern = r'(?:Address|Addr)\s*:?\s*([0-9\s\w\.,\-#]+?)(?:\n|$)'
        match = re.search(address_pattern, text, re.IGNORECASE)
        if match:
            patient_info['address'] = match.group(1).strip()
        
        return patient_info
    
    def _extract_dates(self, text: str) -> Dict[str, str]:
        """Extract prescription dates"""
        dates = {}
        
        for date_type, pattern in self.date_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                dates[date_type] = match.group(1)
        
        return dates
    
    def _extract_instructions(self, text: str) -> Dict[str, Any]:
        """Extract special instructions and conditions"""
        instructions = {
            'special_instructions': [],
            'conditions': [],
            'timing_instructions': [],
            'food_instructions': []
        }
        
        # Look for timing instructions
        for timing_type, pattern in self.sig_patterns['timing'].items():
            if re.search(pattern, text, re.IGNORECASE):
                instructions['timing_instructions'].append(timing_type.replace('_', ' '))
        
        # Look for conditions being treated
        condition_match = re.search(self.sig_patterns['condition'], text, re.IGNORECASE)
        if condition_match:
            instructions['conditions'].append(condition_match.group(1).strip())
        
        # Look for special instructions
        special_patterns = [
            r'(?:Special\s*Instructions?|Notes?)\s*:?\s*(.+?)(?:\n|$)',
            r'(?:Warning|Caution)\s*:?\s*(.+?)(?:\n|$)',
        ]
        
        for pattern in special_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                instructions['special_instructions'].append(match.group(1).strip())
        
        return instructions
    
    def _check_warnings(self, medications: List[Medication]) -> List[str]:
        """Check for drug interactions and warnings"""
        warnings = []
        
        # Get medication names for comparison
        med_names = [med.name.lower() for med in medications if med.name]
        
        # Check for interactions
        for med_name in med_names:
            if med_name in self.interaction_warnings:
                interacting_drugs = self.interaction_warnings[med_name]
                for other_med in med_names:
                    if any(drug in other_med for drug in interacting_drugs):
                        warnings.append(f"Potential interaction: {med_name} and {other_med}")
        
        # Check for duplicate medications
        seen_meds = set()
        for med_name in med_names:
            if med_name in seen_meds:
                warnings.append(f"Duplicate medication detected: {med_name}")
            seen_meds.add(med_name)
        
        return warnings
    
    def _validate_prescription(self, prescription_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate prescription data"""
        validation = {
            'valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Check if we have medications
        if not prescription_data['medications']:
            validation['errors'].append("No medications found")
            validation['valid'] = False
        
        # Validate each medication
        for i, medication in enumerate(prescription_data['medications']):
            med_validation = self._validate_medication(medication)
            if not med_validation['valid']:
                validation['errors'].extend([f"Medication {i+1}: {error}" for error in med_validation['errors']])
                validation['valid'] = False
            
            validation['warnings'].extend([f"Medication {i+1}: {warning}" for warning in med_validation['warnings']])
        
        # Check for required prescriber info
        if not prescription_data['prescriber_info'].get('name'):
            validation['warnings'].append("Prescriber name not found")
        
        # Check for dates
        if not prescription_data['dates']:
            validation['warnings'].append("No prescription dates found")
        
        return validation
    
    def _validate_medication(self, medication: Medication) -> Dict[str, Any]:
        """Validate a single medication"""
        validation = {
            'valid': True,
            'errors': [],
            'warnings': []
        }
        
        # Check medication name
        if not medication.name or len(medication.name.strip()) < 3:
            validation['errors'].append("Invalid or missing medication name")
            validation['valid'] = False
        
        # Check if medication is in common database
        if medication.name and medication.name.lower() not in self.common_medications:
            validation['warnings'].append(f"Medication '{medication.name}' not in common drug database")
        
        # Validate dosage
        if not medication.dosage:
            validation['warnings'].append("No dosage specified")
        
        # Validate quantity
        if medication.quantity and medication.quantity <= 0:
            validation['errors'].append("Invalid quantity")
            validation['valid'] = False
        
        # Validate refills
        if medication.refills and medication.refills < 0:
            validation['errors'].append("Invalid refill count")
            validation['valid'] = False
        
        return validation