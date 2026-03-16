"""
Noise filters and medication line detection for OCR text (CPU-friendly).
Enhanced version for healthcare OCR/NLP package with additional medical patterns.
"""

import re
from typing import List, Optional

# Enhanced regex patterns for Indian/global medical prescriptions
PHONE_RE = re.compile(r'(^|\s)(\+?\d[\d\s\-]{7,}\d)\b')
EMAIL_RE = re.compile(r'[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
URL_RE = re.compile(r'\bhttps?://\S+|\bwww\.\S+')
BOILER_RE = re.compile(r'(?i)(website|print date|name\s*&\s*signature|patient is at liberty|terms|disclaimer|copyright|all rights reserved)')

# Medical form patterns (expanded for Indian prescriptions)
MED_FORM_RE = re.compile(r'(?i)^\s*(TAB|CAP|SYR(?:UP)?|SYRP|INJ|DROP|OINT|CREAM|GEL|SUSP|NASAL|EYE|EAR|LOZENGE|PATCH|SPRAY)\b[ .:-]*')

# Enhanced strength patterns (supports combinations)
STRENGTH_RE = re.compile(r'(?i)\b\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b(?:\s*[\+/]\s*\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b)*')

# Comprehensive frequency patterns
FREQ_RE = re.compile(r'(?i)\b(od|bd|tid|qid|hs|qhs|qam|qpm|q\d+h|sos|stat|prn|morning|afternoon|evening|night|before\s*food|after\s*food|bf|af|ac|pc|1/day|2/day|3/day|4/day|once|twice|thrice)\b')

# Duration patterns
DUR_RE = re.compile(r'(?i)\b(?:for|x|continue\s*for)\s*(\d+)\s*(day|days|wk|wks|week|weeks|month|months|yr|years)\b')

# Indian medication name patterns
INDIAN_MED_RE = re.compile(r'(?i)\b(atocor|ceftum|syndopa|levipill|doxolin|montek|razo|sinarest|benadryl|dulcoflex|digene|combiflam|crocin|paracetamol|aspirin|ibuprofen)\b')


def is_noise(line: str) -> bool:
    """
    Enhanced noise detection for medical documents
    """
    ln = (line or '').strip()
    if not ln or len(ln) < 3:
        return True
    
    # Contact information
    if PHONE_RE.search(ln) or EMAIL_RE.search(ln) or URL_RE.search(ln):
        return True
    
    # Boilerplate text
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


def normalize(line: str) -> str:
    """
    Enhanced text normalization for medical text
    """
    # Handle unicode quotation marks and dashes
    s = (line or '').replace("'", "'").replace('"', '"').replace('"', '"')
    s = s.replace('–', '-').replace('—', '-').replace('−', '-')
    
    # Normalize whitespace
    from ..shared.text_utils import normalize_text
    s = normalize_text(s, remove_extra_spaces=True)
    
    # Fix common OCR errors in medical context
    if STRENGTH_RE.search(s):
        # Fix plus signs in strength expressions (common OCR error: + → t)
        s = re.sub(r'(\d+\s*)t(\s*\d+)', r'\1+\2', s)
        # Fix mg/mcg confusions
        s = re.sub(r'\b(\d+)\s*m[cg]g?\b', lambda m: f"{m.group(1)}mg", s)
    
    return s


def is_med_start(line: str) -> bool:
    """
    Enhanced medication line detection
    """
    s = normalize(line)
    
    # Clear medication form indicators
    if MED_FORM_RE.search(s):
        return True
    
    # Indian medication names
    if INDIAN_MED_RE.search(s):
        return True
    
    # Heuristic: line with drug-like token and strength
    has_strength = bool(STRENGTH_RE.search(s))
    has_drug_name = bool(re.search(r'[A-Za-z]{3,}', s))
    has_medical_word = bool(re.search(r'(?i)\b(tablet|capsule|syrup|injection|drops?|mg|mcg|ml)\b', s))
    
    return has_strength and has_drug_name and has_medical_word


def is_continuation(line: str) -> bool:
    """
    Enhanced continuation line detection
    """
    s = normalize(line)
    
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
    
    # Short instruction fragments (likely continuations)
    if len(s) <= 50 and re.search(r'(?i)\b(take|swallow|chew|dissolve|apply)\b', s):
        return True
    
    return False


def extract_med_blocks(lines: List[str]) -> List[List[str]]:
    """
    Enhanced medication block extraction with better grouping logic
    """
    blocks = []
    current: Optional[List[str]] = None
    
    for raw in lines:
        if is_noise(raw):
            continue
            
        if is_med_start(raw):
            # Save previous block if exists
            if current:
                blocks.append(current)
            # Start new block
            current = [normalize(raw)]
        elif current and is_continuation(raw):
            # Add to current block
            current.append(normalize(raw))
        else:
            # Line doesn't belong to current medication, finish block
            if current:
                blocks.append(current)
                current = None
    
    # Don't forget the last block
    if current:
        blocks.append(current)
    
    return blocks


def get_medication_confidence(block: List[str]) -> float:
    """
    Calculate confidence score for a medication block
    """
    if not block:
        return 0.0
    
    score = 0.0
    full_text = ' '.join(block)
    
    # Base score for having content
    score += 20.0
    
    # Medical form bonus
    if MED_FORM_RE.search(full_text):
        score += 25.0
    
    # Strength information bonus
    if STRENGTH_RE.search(full_text):
        score += 20.0
    
    # Frequency information bonus
    if FREQ_RE.search(full_text):
        score += 15.0
    
    # Duration information bonus
    if DUR_RE.search(full_text):
        score += 10.0
    
    # Known medication name bonus
    if INDIAN_MED_RE.search(full_text):
        score += 10.0
    
    return min(100.0, score)


def filter_high_confidence_blocks(blocks: List[List[str]], min_confidence: float = 50.0) -> List[List[str]]:
    """
    Filter medication blocks by confidence score
    """
    return [block for block in blocks if get_medication_confidence(block) >= min_confidence]


# Regex patterns for external use
PATTERNS = {
    'MED_FORM_RE': r'(?i)^\s*(TAB|CAP|SYR(?:UP)?|SYRP|INJ|DROP|OINT|CREAM|GEL|SUSP|NASAL|EYE|EAR|LOZENGE|PATCH|SPRAY)\b[ .:-]*',
    'STRENGTH_RE': r'(?i)\b\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b(?:\s*[\+/]\s*\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b)*',
    'FREQ_RE': r'(?i)\b(od|bd|tid|qid|hs|qhs|qam|qpm|q\d+h|sos|stat|prn|morning|afternoon|evening|night|before\s*food|after\s*food|bf|af|ac|pc|1/day|2/day|3/day|4/day|once|twice|thrice)\b',
    'DUR_RE': r'(?i)\b(?:for|x|continue\s*for)\s*(\d+)\s*(day|days|wk|wks|week|weeks|month|months|yr|years)\b'
}