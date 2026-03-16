"""
Universal Medical Document Filters - Extended from Prescription Patch Pack
Handles: Prescriptions, Lab Reports, Discharge Summaries, Radiology, Pathology, Clinical Notes
"""

import re
from typing import List, Optional, Dict, Set
from enum import Enum

class DocumentType(Enum):
    PRESCRIPTION = "prescription"
    LAB_REPORT = "lab_report" 
    DISCHARGE_SUMMARY = "discharge"
    RADIOLOGY = "radiology"
    PATHOLOGY = "pathology"
    CLINICAL_NOTE = "clinical_note"
    UNKNOWN = "unknown"

# UNIVERSAL NOISE PATTERNS
PHONE_RE = re.compile(r'(^|\s)(\+?\d[\d\s\-]{7,}\d)\b')
EMAIL_RE = re.compile(r'[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
URL_RE = re.compile(r'\bhttps?://\S+|\bwww\.\S+')
BOILER_RE = re.compile(r'(?i)(website|print date|name\s*&\s*signature|patient is at liberty|terms|disclaimer|copyright|all rights reserved|page \d+ of \d+)')

# PRESCRIPTION PATTERNS (from original patch pack)
MED_FORM_RE = re.compile(r'(?i)^\s*(TAB|CAP|SYR(?:UP)?|SYRP|INJ|DROP|OINT|CREAM|GEL|SUSP|NASAL|EYE|EAR|LOZENGE|PATCH|SPRAY)\b[ .:-]*')
STRENGTH_RE = re.compile(r'(?i)\b\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b(?:\s*[+/]\s*\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b)*')
FREQ_RE = re.compile(r'(?i)\b(od|bd|tid|qid|hs|qhs|qam|qpm|q\d+h|sos|stat|prn|morning|afternoon|evening|night|before\s*food|after\s*food|bf|af|ac|pc|1/day|2/day|3/day|4/day|once|twice|thrice)\b')
DUR_RE = re.compile(r'(?i)\b(?:for|x|continue\s*for)\s*(\d+)\s*(day|days|wk|wks|week|weeks|month|months|yr|years)\b')

# LAB REPORT PATTERNS
LAB_TEST_RE = re.compile(r'(?i)\b(hemoglobin|hb|wbc|rbc|platelet|glucose|creatinine|urea|cholesterol|hdl|ldl|triglyceride|bilirubin|sgpt|sgot|alkaline phosphatase|tsh|t3|t4|hba1c|esr|crp)\b')
LAB_VALUE_RE = re.compile(r'\b(\d+(?:\.\d+)?)\s*(mg/dl|g/dl|mmol/l|u/l|iu/l|ng/ml|pg/ml|pmol/l|%|/cumm|cells/cumm|mm/hr)\b')
REFERENCE_RANGE_RE = re.compile(r'(?i)\b(?:ref|reference|normal)?\s*(?:range|values?)?\s*[:=-]?\s*(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)')

# RADIOLOGY PATTERNS  
RADIOLOGY_FINDING_RE = re.compile(r'(?i)\b(impression|findings?|conclusion|recommendation|technique|contrast|clinical history)\b\s*[:.-]?')
RADIOLOGY_ANATOMY_RE = re.compile(r'(?i)\b(lung|heart|liver|kidney|brain|spine|chest|abdomen|pelvis|head|neck|limb|joint|bone)\b')
RADIOLOGY_PATHOLOGY_RE = re.compile(r'(?i)\b(normal|abnormal|mass|lesion|nodule|consolidation|effusion|fracture|dislocation|stenosis|dilatation)\b')

# DISCHARGE SUMMARY PATTERNS
DISCHARGE_SECTION_RE = re.compile(r'(?i)^\s*(chief complaint|history of present illness|past medical history|medications|allergies|physical examination|assessment|plan|discharge medications|follow.?up)\b\s*[:.-]?')
DIAGNOSIS_RE = re.compile(r'(?i)\b(diagnosis|diagnoses|impression|assessment|condition)\b\s*[:.-]?\s*(.*?)(?=\n|$)')
ICD_CODE_RE = re.compile(r'\b([A-Z]\d{2}(?:\.\d{1,2})?)\b')  # ICD-10 codes

# CLINICAL NOTE PATTERNS
VITAL_SIGNS_RE = re.compile(r'(?i)\b(bp|blood pressure|pulse|hr|heart rate|temp|temperature|rr|respiratory rate|spo2|oxygen saturation)\b\s*[:=]?\s*(\d+(?:/\d+)?(?:\.\d+)?)')
SYMPTOM_RE = re.compile(r'(?i)\b(pain|fever|cough|headache|nausea|vomiting|diarrhea|constipation|dyspnea|chest pain|abdominal pain)\b')

# PATHOLOGY PATTERNS
SPECIMEN_RE = re.compile(r'(?i)\b(specimen|tissue|biopsy|cytology|histopathology)\b\s*[:.-]?\s*(.*?)(?=\n)')
PATHOLOGY_DIAGNOSIS_RE = re.compile(r'(?i)\b(microscopic|macroscopic|diagnosis|impression|conclusion)\b\s*[:.-]?')

def detect_document_type(text: str) -> DocumentType:
    """Automatically detect the type of medical document"""
    text_lower = text.lower()
    
    # Count pattern matches for each document type
    scores = {
        DocumentType.PRESCRIPTION: 0,
        DocumentType.LAB_REPORT: 0,
        DocumentType.DISCHARGE_SUMMARY: 0,
        DocumentType.RADIOLOGY: 0,
        DocumentType.PATHOLOGY: 0,
        DocumentType.CLINICAL_NOTE: 0
    }
    
    # Prescription indicators
    if len(MED_FORM_RE.findall(text)) > 2:
        scores[DocumentType.PRESCRIPTION] += 10
    if len(STRENGTH_RE.findall(text)) > 3:
        scores[DocumentType.PRESCRIPTION] += 5
    if len(FREQ_RE.findall(text)) > 2:
        scores[DocumentType.PRESCRIPTION] += 5
    
    # Lab report indicators
    if len(LAB_TEST_RE.findall(text)) > 3:
        scores[DocumentType.LAB_REPORT] += 10
    if len(LAB_VALUE_RE.findall(text)) > 5:
        scores[DocumentType.LAB_REPORT] += 8
    if len(REFERENCE_RANGE_RE.findall(text)) > 2:
        scores[DocumentType.LAB_REPORT] += 5
    
    # Radiology indicators
    if len(RADIOLOGY_FINDING_RE.findall(text)) > 1:
        scores[DocumentType.RADIOLOGY] += 8
    if len(RADIOLOGY_ANATOMY_RE.findall(text)) > 3:
        scores[DocumentType.RADIOLOGY] += 6
    if 'x-ray' in text_lower or 'ct scan' in text_lower or 'mri' in text_lower:
        scores[DocumentType.RADIOLOGY] += 10
    
    # Discharge summary indicators  
    if len(DISCHARGE_SECTION_RE.findall(text)) > 2:
        scores[DocumentType.DISCHARGE_SUMMARY] += 10
    if 'discharge' in text_lower and ('medications' in text_lower or 'follow up' in text_lower):
        scores[DocumentType.DISCHARGE_SUMMARY] += 8
    
    # Pathology indicators
    if len(SPECIMEN_RE.findall(text)) > 0:
        scores[DocumentType.PATHOLOGY] += 8
    if 'histopathology' in text_lower or 'biopsy' in text_lower:
        scores[DocumentType.PATHOLOGY] += 10
    
    # Clinical note indicators
    if len(VITAL_SIGNS_RE.findall(text)) > 2:
        scores[DocumentType.CLINICAL_NOTE] += 6
    if len(SYMPTOM_RE.findall(text)) > 3:
        scores[DocumentType.CLINICAL_NOTE] += 4
    
    # Return the highest scoring type
    best_type = max(scores, key=scores.get)
    return best_type if scores[best_type] > 3 else DocumentType.UNKNOWN

def is_universal_noise(line: str) -> bool:
    """Universal noise detection for all medical documents"""
    ln = (line or '').strip()
    if not ln or len(ln) < 3:
        return True
    
    # Contact information and boilerplate
    if PHONE_RE.search(ln) or EMAIL_RE.search(ln) or URL_RE.search(ln):
        return True
    if BOILER_RE.search(ln):
        return True
    
    # High-digit/low-alpha ratio → phone blocks/IDs/registration numbers
    digits = sum(c.isdigit() for c in ln)
    alphas = sum(c.isalpha() for c in ln)
    if digits >= 6 and (alphas == 0 or digits / max(alphas, 1) > 3):
        return True
    
    # Medical registration patterns
    if re.search(r'(?i)\b(reg\.?\s*no|license\s*no|registration)\b.*\d{5,}', ln):
        return True
    
    # Date/time stamps only
    if re.search(r'^\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s*$', ln):
        return True
    
    return False

def normalize_universal(line: str) -> str:
    """Universal text normalization for medical text"""
    # Handle unicode quotation marks and dashes
    s = (line or '').replace("'", "'").replace('"', '"').replace('"', '"')
    s = s.replace('–', '-').replace('—', '-').replace('-', '-')
    
    # Normalize whitespace
    s = re.sub(r'[\s\t]+', ' ', s).strip()
    
    # Fix common OCR errors in medical context
    if STRENGTH_RE.search(s):
        # Fix plus signs in strength expressions (common OCR error: + → t)
        s = re.sub(r'(\d+\s*)t(\s*\d+)', r'\1+\2', s)
        # Fix mg/mcg confusions
        s = re.sub(r'\b(\d+)\s*mcg?\b', lambda m: f"{m.group(1)}mg", s)
    
    return s

def extract_universal_blocks(lines: List[str], doc_type: DocumentType = None) -> Dict[str, List[List[str]]]:
    """Extract blocks based on document type"""
    
    if doc_type is None:
        doc_type = detect_document_type('\n'.join(lines))
    
    result = {
        'document_type': doc_type.value,
        'blocks': []
    }
    
    clean_lines = []
    for line in lines:
        if not is_universal_noise(line):
            clean_lines.append(normalize_universal(line))
    
    if doc_type == DocumentType.PRESCRIPTION:
        result['blocks'] = extract_medication_blocks(clean_lines)
        result['block_type'] = 'medications'
    elif doc_type == DocumentType.LAB_REPORT:
        result['blocks'] = extract_lab_test_blocks(clean_lines)  
        result['block_type'] = 'lab_tests'
    elif doc_type == DocumentType.RADIOLOGY:
        result['blocks'] = extract_radiology_blocks(clean_lines)
        result['block_type'] = 'radiology_sections'
    elif doc_type == DocumentType.DISCHARGE_SUMMARY:
        result['blocks'] = extract_discharge_blocks(clean_lines)
        result['block_type'] = 'discharge_sections'
    else:
        # Generic section-based extraction for unknown types
        result['blocks'] = extract_generic_blocks(clean_lines)
        result['block_type'] = 'generic_sections'
    
    return result

def extract_medication_blocks(lines: List[str]) -> List[List[str]]:
    """Extract medication blocks (from original patch pack)"""
    blocks = []
    current: Optional[List[str]] = None
    
    for line in lines:
        if is_med_start(line):
            if current:
                blocks.append(current)
            current = [line]
        elif current and is_med_continuation(line):
            current.append(line)
        else:
            if current:
                blocks.append(current)
                current = None
    
    if current:
        blocks.append(current)
    return blocks

def extract_lab_test_blocks(lines: List[str]) -> List[List[str]]:
    """Extract lab test result blocks"""
    blocks = []
    current: Optional[List[str]] = None
    
    for line in lines:
        if LAB_TEST_RE.search(line):
            if current:
                blocks.append(current)
            current = [line]
        elif current and (LAB_VALUE_RE.search(line) or REFERENCE_RANGE_RE.search(line)):
            current.append(line)
        elif current and len(line.strip()) < 50 and not re.search(r'[.!?]$', line):
            # Continuation line for lab test
            current.append(line)
        else:
            if current:
                blocks.append(current)
                current = None
    
    if current:
        blocks.append(current)
    return blocks

def extract_radiology_blocks(lines: List[str]) -> List[List[str]]:
    """Extract radiology report sections"""
    blocks = []
    current: Optional[List[str]] = None
    
    for line in lines:
        if RADIOLOGY_FINDING_RE.search(line):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
        elif RADIOLOGY_ANATOMY_RE.search(line) or RADIOLOGY_PATHOLOGY_RE.search(line):
            if current:
                current.append(line)
            else:
                current = [line]
    
    if current:
        blocks.append(current)
    return blocks

def extract_discharge_blocks(lines: List[str]) -> List[List[str]]:
    """Extract discharge summary sections"""
    blocks = []
    current: Optional[List[str]] = None
    
    for line in lines:
        if DISCHARGE_SECTION_RE.search(line):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
    
    if current:
        blocks.append(current)
    return blocks

def extract_generic_blocks(lines: List[str]) -> List[List[str]]:
    """Generic block extraction for unknown document types"""
    blocks = []
    current: Optional[List[str]] = None
    
    for line in lines:
        # Start new block on section headers or medical terms
        if (re.search(r'(?i)^\s*(history|examination|assessment|plan|findings?|impression|diagnosis)[:.-]?', line) or
            re.search(r'(?i)\b(chief complaint|present illness|medical history)\b', line)):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
        else:
            current = [line]
    
    if current:
        blocks.append(current)
    return blocks

# Helper functions for medication blocks (from original patch pack)
def is_med_start(line: str) -> bool:
    """Check if line starts a medication"""
    s = normalize_universal(line)
    if MED_FORM_RE.search(s):
        return True
    # Heuristic: line with drug-like token and strength
    has_strength = bool(STRENGTH_RE.search(s))
    has_drug_name = bool(re.search(r'[A-Za-z]{3,}', s))
    has_medical_word = bool(re.search(r'(?i)\b(tablet|capsule|syrup|injection|drops?|mg|mcg|ml)\b', s))
    return has_strength and has_drug_name and has_medical_word

def is_med_continuation(line: str) -> bool:
    """Check if line continues a medication"""
    s = normalize_universal(line)
    
    # Lines starting with continuation markers
    if s and s[:1] in {',', '-', '•', '—', '·', '*'}:
        return True
    
    # Frequency/duration patterns
    if FREQ_RE.search(s) or DUR_RE.search(s):
        return True
    
    # Instruction fragments
    instruction_patterns = [
        r'(?i)\b(before|after)\s*(food|meals?|eating)\b',
        r'(?i)\b(with|without)\s*(food|water|milk)\b',
        r'(?i)\b(morning|afternoon|evening|night|bedtime)\b',
        r'(?i)\b(empty\s*stomach|full\s*stomach)\b',
        r'(?i)\b(as\s*needed|if\s*required|sos|prn)\b'
    ]
    
    for pattern in instruction_patterns:
        if re.search(pattern, s):
            return True
    
    # Short instruction fragments
    if len(s) <= 50 and re.search(r'(?i)\b(take|swallow|chew|dissolve|apply)\b', s):
        return True
    
    return False

# Regex patterns for external use
UNIVERSAL_PATTERNS = {
    'PRESCRIPTION': {
        'MED_FORM_RE': r'(?i)^\s*(TAB|CAP|SYR(?:UP)?|SYRP|INJ|DROP|OINT|CREAM|GEL|SUSP|NASAL|EYE|EAR|LOZENGE|PATCH|SPRAY)\b[ .:-]*',
        'STRENGTH_RE': r'(?i)\b\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b(?:\s*[+/]\s*\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b)*',
        'FREQ_RE': r'(?i)\b(od|bd|tid|qid|hs|qhs|qam|qpm|q\d+h|sos|stat|prn|morning|afternoon|evening|night|before\s*food|after\s*food|bf|af|ac|pc|1/day|2/day|3/day|4/day|once|twice|thrice)\b',
        'DUR_RE': r'(?i)\b(?:for|x|continue\s*for)\s*(\d+)\s*(day|days|wk|wks|week|weeks|month|months|yr|years)\b'
    },
    'LAB_REPORT': {
        'LAB_TEST_RE': LAB_TEST_RE.pattern,
        'LAB_VALUE_RE': LAB_VALUE_RE.pattern,
        'REFERENCE_RANGE_RE': REFERENCE_RANGE_RE.pattern
    },
    'RADIOLOGY': {
        'RADIOLOGY_FINDING_RE': RADIOLOGY_FINDING_RE.pattern,
        'RADIOLOGY_ANATOMY_RE': RADIOLOGY_ANATOMY_RE.pattern,
        'RADIOLOGY_PATHOLOGY_RE': RADIOLOGY_PATHOLOGY_RE.pattern
    }
}