"""
Specialized processor for radiology report documents
"""

import re
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import logging

from ...core.models import EntityType

logger = logging.getLogger(__name__)

class RadiologyProcessor:
    """Process radiology report documents"""
    
    def __init__(self):
        self._init_radiology_patterns()
        self._init_anatomy_terms()
    
    def _init_radiology_patterns(self):
        """Initialize patterns for radiology report extraction"""
        
        # Section patterns
        self.section_patterns = {
            'indication': r'(?:INDICATION|CLINICAL\s+INDICATION|REASON\s+FOR\s+EXAM)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'technique': r'(?:TECHNIQUE|PROTOCOL)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'findings': r'(?:FINDINGS|IMPRESSION|RESULTS)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'impression': r'(?:IMPRESSION|CONCLUSION|DIAGNOSIS)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'comparison': r'(?:COMPARISON|COMPARED\s+TO|PRIOR\s+STUDY)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)',
            'recommendation': r'(?:RECOMMENDATION|FOLLOW\s*UP|SUGGEST)[:\s]*(.+?)(?=\n\s*[A-Z][A-Z\s]*:|$)'
        }
        
        # Imaging modality patterns
        self.modality_patterns = {
            'ct': r'\b(?:CT|computed\s+tomography)\b',
            'mri': r'\b(?:MRI|magnetic\s+resonance\s+imaging)\b',
            'xray': r'\b(?:X-RAY|radiograph|plain\s+film)\b',
            'ultrasound': r'\b(?:ultrasound|US|sonography)\b',
            'mammography': r'\b(?:mammography|mammogram)\b',
            'pet': r'\b(?:PET|positron\s+emission\s+tomography)\b',
            'nuclear': r'\b(?:nuclear\s+medicine|scintigraphy)\b',
            'fluoroscopy': r'\bfluoroscopy\b'
        }
        
        # Contrast patterns
        self.contrast_patterns = {
            'with_contrast': r'\b(?:with\s+(?:IV\s+)?contrast|contrast\s+enhanced)\b',
            'without_contrast': r'\b(?:without\s+contrast|non-contrast|unenhanced)\b',
            'contrast_type': r'\b(gadolinium|iodine|barium|gastrografin)\b'
        }
        
        # Finding patterns
        self.finding_patterns = {
            'normal': r'\b(?:normal|unremarkable|within\s+normal\s+limits|WNL|no\s+acute)\b',
            'abnormal': r'\b(?:abnormal|pathologic|concerning|suspicious)\b',
            'mass': r'\b(?:mass|lesion|nodule|growth|tumor)\b',
            'fracture': r'\b(?:fracture|break|broken)\b',
            'fluid': r'\b(?:fluid|effusion|collection)\b',
            'inflammation': r'\b(?:inflammation|inflammatory|infection|infected)\b',
            'size_measurement': r'(\d+(?:\.\d+)?)\s*(?:x\s*\d+(?:\.\d+)?)?(?:\s*x\s*\d+(?:\.\d+)?)?)\s*(mm|cm|m)',
            'location_finding': r'(?:in\s+the|at\s+the|within\s+the)\s+([a-z\s]+)'
        }
        
        # Measurement patterns
        self.measurement_patterns = {
            'size': r'(?:measures?|sized?|dimensions?)\s+(\d+(?:\.\d+)?)\s*(?:x\s*(\d+(?:\.\d+)?))?(?:\s*x\s*(\d+(?:\.\d+)?))?\s*(mm|cm|m)',
            'distance': r'(\d+(?:\.\d+)?)\s*(mm|cm)\s+(?:from|to|away)',
            'volume': r'(\d+(?:\.\d+)?)\s*(ml|cc|liters?)'
        }
        
        # Date/time patterns
        self.datetime_patterns = {
            'exam_date': r'(?:Date|Exam\s+Date|Study\s+Date)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            'exam_time': r'(?:Time|Exam\s+Time)[:\s]*(\d{1,2}:\d{2}(?:\s*[AP]M)?)',
            'report_date': r'(?:Report\s+Date|Dictated)[:\s]*(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})'
        }
        
        # Provider patterns
        self.provider_patterns = {
            'radiologist': r'(?:Radiologist|Read\s+by|Interpreted\s+by)[:\s]*([A-Z][a-z]+(?:\s[A-Z][a-z]*)*,?\s*(?:MD|DO)?)',
            'technologist': r'(?:Technologist|Tech)[:\s]*([A-Z][a-z]+(?:\s[A-Z][a-z]*)*)',
            'referring_physician': r'(?:Referring\s+Physician?|Ordered\s+by)[:\s]*([A-Z][a-z]+(?:\s[A-Z][a-z]*)*,?\s*(?:MD|DO)?)'
        }
    
    def _init_anatomy_terms(self):
        """Initialize anatomical structure terms"""
        self.anatomy_regions = {
            'head_neck': ['brain', 'skull', 'neck', 'cervical', 'head', 'sinus', 'orbital', 'temporal'],
            'chest': ['chest', 'thorax', 'lung', 'heart', 'cardiac', 'pulmonary', 'mediastinal', 'pleural'],
            'abdomen': ['abdomen', 'abdominal', 'liver', 'kidney', 'pancreas', 'spleen', 'bowel', 'stomach'],
            'pelvis': ['pelvis', 'pelvic', 'bladder', 'prostate', 'uterus', 'ovaries', 'rectum'],
            'spine': ['spine', 'spinal', 'lumbar', 'thoracic', 'cervical', 'vertebra', 'disc'],
            'extremities': ['arm', 'leg', 'hand', 'foot', 'shoulder', 'hip', 'knee', 'ankle', 'wrist', 'elbow']
        }
        
        # Common findings by body part
        self.common_findings = {
            'lung': ['pneumonia', 'atelectasis', 'consolidation', 'nodule', 'mass', 'effusion'],
            'heart': ['cardiomegaly', 'pericardial', 'cardiac', 'coronary'],
            'bone': ['fracture', 'osteoarthritis', 'osteopenia', 'sclerosis', 'lucency'],
            'brain': ['infarct', 'hemorrhage', 'mass', 'atrophy', 'enhancement'],
            'liver': ['hepatomegaly', 'steatosis', 'cirrhosis', 'lesion'],
            'kidney': ['hydronephrosis', 'stone', 'cyst', 'mass']
        }
    
    def process(self, text: str, entities: Dict) -> Dict[str, Any]:
        """
        Process radiology report text
        
        Args:
            text: OCR extracted text
            entities: Previously extracted entities
            
        Returns:
            Structured radiology report data
        """
        result = {
            'sections': {},
            'imaging_details': {},
            'findings': {},
            'measurements': [],
            'anatomy_regions': [],
            'modality': None,
            'contrast_info': {},
            'dates': {},
            'providers': {},
            'patient_info': {},
            'recommendations': [],
            'comparison_studies': [],
            'impression_summary': None
        }
        
        # Extract sections
        result['sections'] = self._extract_sections(text)
        
        # Determine imaging modality
        result['modality'] = self._detect_modality(text)
        
        # Extract imaging details
        result['imaging_details'] = self._extract_imaging_details(text, result['modality'])
        
        # Extract contrast information
        result['contrast_info'] = self._extract_contrast_info(text)
        
        # Extract findings
        result['findings'] = self._extract_findings(text, result['sections'])
        
        # Extract measurements
        result['measurements'] = self._extract_measurements(text)
        
        # Identify anatomy regions
        result['anatomy_regions'] = self._identify_anatomy_regions(text)
        
        # Extract dates and times
        result['dates'] = self._extract_dates(text)
        
        # Extract providers
        result['providers'] = self._extract_providers(text)
        
        # Extract patient information
        result['patient_info'] = self._extract_patient_info(text)
        
        # Extract recommendations
        result['recommendations'] = self._extract_recommendations(text, result['sections'])
        
        # Extract comparison studies
        result['comparison_studies'] = self._extract_comparison_studies(text, result['sections'])
        
        # Generate impression summary
        result['impression_summary'] = self._generate_impression_summary(result)
        
        return result
    
    def _extract_sections(self, text: str) -> Dict[str, str]:
        """Extract major sections of the radiology report"""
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
    
    def _detect_modality(self, text: str) -> Optional[str]:
        """Detect the imaging modality used"""
        for modality, pattern in self.modality_patterns.items():
            if re.search(pattern, text, re.IGNORECASE):
                return modality
        
        return None
    
    def _extract_imaging_details(self, text: str, modality: Optional[str]) -> Dict[str, Any]:
        """Extract imaging-specific details"""
        details = {
            'modality': modality,
            'body_part': None,
            'plane': [],
            'technique_notes': []
        }
        
        # Extract body part being imaged
        body_part_patterns = [
            r'(?:CT|MRI|X-RAY)\s+(?:of\s+(?:the\s+)?)?([a-z\s]+?)(?:\s+(?:with|without)|$|\n)',
            r'([A-Za-z\s]+)\s+(?:CT|MRI|X-RAY)',
        ]
        
        for pattern in body_part_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                body_part = match.group(1).strip().lower()
                if len(body_part) > 2:
                    details['body_part'] = body_part
                    break
        
        # Extract imaging planes (for CT/MRI)
        if modality in ['ct', 'mri']:
            plane_patterns = [
                r'\b(axial|sagittal|coronal)\b',
                r'\b(T1|T2|FLAIR|DWI)\b'
            ]
            
            for pattern in plane_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                details['plane'].extend([match.lower() for match in matches])
        
        return details
    
    def _extract_contrast_info(self, text: str) -> Dict[str, Any]:
        """Extract contrast usage information"""
        contrast_info = {
            'used': False,
            'type': None,
            'timing': None,
            'amount': None
        }
        
        # Check if contrast was used
        if re.search(self.contrast_patterns['with_contrast'], text, re.IGNORECASE):
            contrast_info['used'] = True
        elif re.search(self.contrast_patterns['without_contrast'], text, re.IGNORECASE):
            contrast_info['used'] = False
        
        # Extract contrast type
        contrast_match = re.search(self.contrast_patterns['contrast_type'], text, re.IGNORECASE)
        if contrast_match:
            contrast_info['type'] = contrast_match.group(1).lower()
        
        # Extract contrast amount
        amount_pattern = r'(\d+(?:\.\d+)?)\s*(?:ml|cc|mL)\s*(?:of\s+)?(?:contrast|gadolinium|iodine)'
        amount_match = re.search(amount_pattern, text, re.IGNORECASE)
        if amount_match:
            contrast_info['amount'] = f"{amount_match.group(1)}ml"
        
        return contrast_info
    
    def _extract_findings(self, text: str, sections: Dict[str, str]) -> Dict[str, Any]:
        """Extract clinical findings"""
        findings = {
            'normal_findings': [],
            'abnormal_findings': [],
            'masses_lesions': [],
            'measurements': [],
            'severity_indicators': [],
            'finding_locations': []
        }
        
        # Use findings section if available, otherwise full text
        findings_text = sections.get('findings', text)
        
        # Extract normal findings
        if re.search(self.finding_patterns['normal'], findings_text, re.IGNORECASE):
            findings['normal_findings'].append("Study appears normal/unremarkable")
        
        # Extract abnormal findings
        abnormal_matches = re.finditer(self.finding_patterns['abnormal'], findings_text, re.IGNORECASE)
        for match in abnormal_matches:
            # Get context around the match
            start = max(0, match.start() - 50)
            end = min(len(findings_text), match.end() + 50)
            context = findings_text[start:end].strip()
            findings['abnormal_findings'].append(context)
        
        # Extract masses and lesions
        mass_matches = re.finditer(self.finding_patterns['mass'], findings_text, re.IGNORECASE)
        for match in mass_matches:
            start = max(0, match.start() - 30)
            end = min(len(findings_text), match.end() + 100)
            context = findings_text[start:end].strip()
            findings['masses_lesions'].append(context)
        
        # Extract fractures
        fracture_matches = re.finditer(self.finding_patterns['fracture'], findings_text, re.IGNORECASE)
        for match in fracture_matches:
            start = max(0, match.start() - 30)
            end = min(len(findings_text), match.end() + 50)
            context = findings_text[start:end].strip()
            findings['abnormal_findings'].append(f"Fracture: {context}")
        
        return findings
    
    def _extract_measurements(self, text: str) -> List[Dict[str, Any]]:
        """Extract measurements and dimensions"""
        measurements = []
        
        for measure_type, pattern in self.measurement_patterns.items():
            matches = re.finditer(pattern, text, re.IGNORECASE)
            
            for match in matches:
                measurement = {
                    'type': measure_type,
                    'value': match.group(1),
                    'unit': match.group(-1),  # Last group is usually the unit
                    'context': text[max(0, match.start()-20):match.end()+20].strip()
                }
                
                # Extract additional dimensions if present
                if len(match.groups()) > 2:
                    dimensions = [match.group(1)]
                    for i in range(2, len(match.groups())):
                        if match.group(i) and match.group(i).replace('.', '').isdigit():
                            dimensions.append(match.group(i))
                    
                    if len(dimensions) > 1:
                        measurement['dimensions'] = dimensions
                
                measurements.append(measurement)
        
        return measurements
    
    def _identify_anatomy_regions(self, text: str) -> List[str]:
        """Identify anatomical regions mentioned"""
        regions_found = []
        text_lower = text.lower()
        
        for region_name, terms in self.anatomy_regions.items():
            for term in terms:
                if term in text_lower:
                    if region_name not in regions_found:
                        regions_found.append(region_name)
                    break
        
        return regions_found
    
    def _extract_dates(self, text: str) -> Dict[str, str]:
        """Extract exam and report dates"""
        dates = {}
        
        for date_type, pattern in self.datetime_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                dates[date_type] = match.group(1)
        
        return dates
    
    def _extract_providers(self, text: str) -> Dict[str, str]:
        """Extract healthcare provider information"""
        providers = {}
        
        for provider_type, pattern in self.provider_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                providers[provider_type] = match.group(1).strip()
        
        return providers
    
    def _extract_patient_info(self, text: str) -> Dict[str, str]:
        """Extract patient information"""
        patient_info = {}
        
        # Patient ID/MRN
        mrn_pattern = r'(?:MRN|Medical\s+Record|Patient\s+ID)\s*:?\s*([A-Z0-9]+)'
        mrn_match = re.search(mrn_pattern, text, re.IGNORECASE)
        if mrn_match:
            patient_info['mrn'] = mrn_match.group(1)
        
        # Patient name (be careful with PHI)
        name_pattern = r'Patient\s*:?\s*([A-Z][a-z]+(?:\s[A-Z][a-z]*)*)'
        name_match = re.search(name_pattern, text)
        if name_match:
            patient_info['name'] = name_match.group(1).strip()
        
        # Age
        age_pattern = r'(?:Age|age)\s*:?\s*(\d{1,3})\s*(?:years?|y\.?o\.?|Y)'
        age_match = re.search(age_pattern, text, re.IGNORECASE)
        if age_match:
            patient_info['age'] = age_match.group(1)
        
        # Gender
        gender_pattern = r'\b(male|female|M|F)\b'
        gender_match = re.search(gender_pattern, text, re.IGNORECASE)
        if gender_match:
            gender = gender_match.group(1).upper()
            patient_info['gender'] = 'Male' if gender in ['M', 'MALE'] else 'Female'
        
        return patient_info
    
    def _extract_recommendations(self, text: str, sections: Dict[str, str]) -> List[str]:
        """Extract follow-up recommendations"""
        recommendations = []
        
        # Check recommendation section
        if 'recommendation' in sections:
            rec_text = sections['recommendation']
            rec_list = self._parse_recommendation_list(rec_text)
            recommendations.extend(rec_list)
        
        # Look for recommendation patterns in full text
        rec_patterns = [
            r'(?:recommend|suggest|advise)\s+(.+?)(?:\.|$|\n)',
            r'(?:follow\s*up|correlation)\s+(.+?)(?:\.|$|\n)',
            r'(?:consider|may\s+need)\s+(.+?)(?:\.|$|\n)'
        ]
        
        for pattern in rec_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                recommendation = match.group(1).strip()
                if len(recommendation) > 10:
                    recommendations.append(recommendation)
        
        return recommendations
    
    def _parse_recommendation_list(self, rec_text: str) -> List[str]:
        """Parse recommendation text into individual recommendations"""
        recommendations = []
        
        # Split on common separators
        items = re.split(r'[\d+\.\-;]', rec_text)
        
        for item in items:
            item = item.strip()
            if len(item) > 10:
                recommendations.append(item)
        
        return recommendations
    
    def _extract_comparison_studies(self, text: str, sections: Dict[str, str]) -> List[Dict[str, str]]:
        """Extract information about comparison studies"""
        comparisons = []
        
        # Check comparison section
        if 'comparison' in sections:
            comp_text = sections['comparison']
            comparisons.extend(self._parse_comparison_text(comp_text))
        
        # Look for comparison patterns
        comp_patterns = [
            r'(?:compared\s+to|comparison\s+with)\s+(.+?)(?:\.|$|\n)',
            r'(?:prior\s+study|previous\s+exam)\s+(?:from\s+)?(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})',
            r'(?:no\s+prior|no\s+comparison)\s+(?:study|exam)'
        ]
        
        for pattern in comp_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                comparison_info = {
                    'description': match.group(0).strip(),
                    'date': None
                }
                
                # Try to extract date if present
                date_match = re.search(r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', match.group(0))
                if date_match:
                    comparison_info['date'] = date_match.group(1)
                
                comparisons.append(comparison_info)
        
        return comparisons
    
    def _parse_comparison_text(self, comp_text: str) -> List[Dict[str, str]]:
        """Parse comparison text"""
        comparisons = []
        
        # Handle "no prior" cases
        if re.search(r'no\s+(?:prior|previous|comparison)', comp_text, re.IGNORECASE):
            comparisons.append({
                'description': 'No prior studies for comparison',
                'date': None
            })
        else:
            # Extract date if present
            date_match = re.search(r'(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})', comp_text)
            
            comparisons.append({
                'description': comp_text,
                'date': date_match.group(1) if date_match else None
            })
        
        return comparisons
    
    def _generate_impression_summary(self, result: Dict[str, Any]) -> Optional[str]:
        """Generate a summary of the impression"""
        impression_parts = []
        
        # Use impression section if available
        if 'impression' in result['sections']:
            return result['sections']['impression']
        
        # Generate summary from findings
        findings = result['findings']
        
        if findings['normal_findings']:
            impression_parts.append("Study appears normal")
        
        if findings['abnormal_findings']:
            impression_parts.append(f"{len(findings['abnormal_findings'])} abnormal finding(s) identified")
        
        if findings['masses_lesions']:
            impression_parts.append(f"{len(findings['masses_lesions'])} mass(es)/lesion(s) noted")
        
        if result['recommendations']:
            impression_parts.append("Follow-up recommendations provided")
        
        return '. '.join(impression_parts) if impression_parts else None