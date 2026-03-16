"""
Specialized processor for laboratory report documents
Extracts test results, patient information, and clinical data
"""

import re
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class LabReportProcessor:
    """Process laboratory report documents"""

    def __init__(self):
        self._init_lab_patterns()
        self._init_test_categories()

    def _init_lab_patterns(self):
        """Initialize patterns for lab report data extraction"""

        # Patient information patterns
        self.patient_patterns = {
            'name': r'(?:Name|Patient\s*Name|Patient)[:\s]+([A-Z][a-zA-Z\s\.]+?)(?:\s{2,}|\n|Lab)',
            'patient_id': r'(?:Patient\s*ID|ID|Lab\s*No|Barcode\s*ID)[:\s#]*([A-Z0-9\-]+)',
            'age': r'Age[:\s]*(\d+)\s*(?:Years?|Y|yrs?)',
            'gender': r'(?:Gender|Sex)[:\s]*(Male|Female|M|F)\b',
            'mrn': r'(?:MRN|Medical\s*Record)[:\s]*([A-Z0-9\-]+)'
        }

        # Date patterns
        self.date_patterns = {
            'collection': r'(?:Collection\s*Date|Collected)[:\s]*(\d{1,2}[/-]\w{3,9}[/-]\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM)?)?)',
            'report': r'(?:Report\s*Date|Reported)[:\s]*(\d{1,2}[/-]\w{3,9}[/-]\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?\s*(?:AM|PM)?)?)',
            'received': r'(?:Received\s*Date|Received)[:\s]*(\d{1,2}[/-]\w{3,9}[/-]\d{2,4})'
        }

        # Test result patterns (comprehensive for various formats)
        self.test_patterns = {
            # Standard format: Test Name | Value | Unit | Reference
            'standard': r'([A-Z][A-Za-z\s\(\)\-,\.]+?)\s+([\d\.<>]+(?:\.\d+)?)\s+([a-zA-Z/%^0-9\-]+)\s+([\d\.<>]+\s*-\s*[\d\.<>]+|[<>]\s*[\d\.]+)',

            # Tabular format with alignment
            'tabular': r'^([A-Z][A-Za-z\s\(\)\-]+?)\s{2,}([\d\.<>]+(?:\.\d+)?)\s+([a-zA-Z/%^0-9\-]+)\s+([\d\.<>]+\s*-\s*[\d\.<>]+)',

            # Colon separated format
            'colon': r'([A-Z][A-Za-z\s\(\)\-]+?)\s*:\s*([\d\.<>]+(?:\.\d+)?)\s+([a-zA-Z/%^0-9\-]+)',

            # Multi-line format (test on one line, value on next)
            'multiline': r'([A-Z][A-Za-z\s\(\)\-]+?)\n\s*([\d\.<>]+(?:\.\d+)?)\s+([a-zA-Z/%^0-9\-]+)',
        }

        # Test categories and keywords
        self.test_keywords = {
            'hematology': ['hemoglobin', 'hb', 'rbc', 'wbc', 'platelet', 'hematocrit', 'hct', 'mcv', 'mch', 'mchc'],
            'chemistry': ['glucose', 'creatinine', 'bun', 'urea', 'sodium', 'potassium', 'chloride', 'calcium'],
            'liver': ['sgot', 'sgpt', 'alt', 'ast', 'bilirubin', 'alkaline', 'phosphatase', 'alp', 'ggt'],
            'kidney': ['creatinine', 'bun', 'urea', 'uric acid', 'egfr'],
            'lipid': ['cholesterol', 'triglyceride', 'hdl', 'ldl', 'vldl'],
            'thyroid': ['tsh', 't3', 't4', 'free t3', 'free t4'],
            'diabetes': ['glucose', 'hba1c', 'glycosylated', 'fasting', 'ppbs', 'random'],
            'electrolytes': ['sodium', 'potassium', 'chloride', 'bicarbonate', 'calcium', 'magnesium'],
            'vitamins': ['vitamin d', '25-oh', 'vitamin b12', 'folate', 'folic acid'],
            'immunology': ['esr', 'crp', 'c-reactive', 'ana', 'rf', 'rheumatoid'],
            'urinalysis': ['urine', 'protein', 'glucose', 'ketones', 'blood', 'ph', 'specific gravity']
        }

        # Reference range patterns
        self.reference_patterns = {
            'range': r'([\d\.<>]+)\s*-\s*([\d\.<>]+)',
            'less_than': r'<\s*([\d\.]+)',
            'greater_than': r'>\s*([\d\.]+)',
            'up_to': r'(?:up\s*to|upto)\s*([\d\.]+)'
        }

        # Laboratory information patterns
        self.lab_patterns = {
            'name': r'(?:Laboratory|Lab)[:\s]*([A-Za-z\s&\-\']+(?:Lab|Laboratory))',
            'address': r'Address[:\s]*([0-9\s\w\.,\-#]+)',
            'phone': r'(?:Tel|Phone|Contact)[:\s]*(\d{3}[-.]?\d{3}[-.]?\d{4})'
        }

        # Clinical notes and comments
        self.comment_pattern = r'(?:Comment|Note|Interpretation|Clinical\s*Significance)[:\s]*(.*?)(?:\n\n|\Z)'

    def _init_test_categories(self):
        """Initialize test category mappings"""
        self.test_category_map = {
            'Complete Blood Count': 'hematology',
            'CBC': 'hematology',
            'Hemogram': 'hematology',
            'Lipid Profile': 'lipid',
            'Liver Function Test': 'liver',
            'LFT': 'liver',
            'Kidney Function Test': 'kidney',
            'KFT': 'kidney',
            'Renal Profile': 'kidney',
            'Thyroid Profile': 'thyroid',
            'Thyroid Function': 'thyroid',
            'Diabetes Panel': 'diabetes',
            'Glucose': 'diabetes',
            'Urine Analysis': 'urinalysis',
            'Urinalysis': 'urinalysis',
            'Electrolyte Panel': 'electrolytes',
            'Vitamin Panel': 'vitamins'
        }

    def process(self, text: str, entities: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Process lab report text and extract structured data

        Args:
            text: Raw OCR text from lab report
            entities: Optional pre-extracted entities

        Returns:
            Dictionary with structured lab report data
        """
        try:
            result = {
                'patient_info': self._extract_patient_info(text),
                'dates': self._extract_dates(text),
                'lab_info': self._extract_lab_info(text),
                'tests': self._extract_test_results(text),
                'categories': self._categorize_tests(text),
                'comments': self._extract_comments(text),
                'abnormal_results': [],
                'critical_results': []
            }

            # Identify abnormal and critical results
            result['abnormal_results'] = self._identify_abnormal_results(result['tests'])
            result['critical_results'] = self._identify_critical_results(result['tests'])

            logger.info(f"Extracted {len(result['tests'])} test results")

            return result

        except Exception as e:
            logger.error(f"Lab report processing error: {e}")
            return {
                'patient_info': {},
                'dates': {},
                'lab_info': {},
                'tests': [],
                'categories': {},
                'comments': [],
                'error': str(e)
            }

    def _extract_patient_info(self, text: str) -> Dict[str, str]:
        """Extract patient demographic information"""
        patient_info = {}

        for field, pattern in self.patient_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
            if match:
                patient_info[field] = match.group(1).strip()

        return patient_info

    def _extract_dates(self, text: str) -> Dict[str, str]:
        """Extract relevant dates from report"""
        dates = {}

        for date_type, pattern in self.date_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                dates[date_type] = match.group(1).strip()

        return dates

    def _extract_lab_info(self, text: str) -> Dict[str, str]:
        """Extract laboratory information"""
        lab_info = {}

        for field, pattern in self.lab_patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                lab_info[field] = match.group(1).strip()

        return lab_info

    def _extract_test_results(self, text: str) -> List[Dict[str, Any]]:
        """Extract individual test results with values and reference ranges"""
        tests = []
        seen_tests = set()

        # First, try the intelligent multi-line format parser (best for Indian lab reports)
        multiline_tests = self._extract_multiline_format(text)
        for test in multiline_tests:
            test_key = f"{test['name']}:{test['value']}"
            if test_key not in seen_tests:
                seen_tests.add(test_key)
                tests.append(test)

        # If we got good results, return them
        if len(tests) >= 5:
            return tests

        # Clean text: remove page markers and method/specimen lines for pattern matching
        cleaned_lines = []
        for line in text.split('\n'):
            line = line.strip()
            # Skip empty lines, page markers, method/specimen info
            if not line:
                continue
            if line.startswith('---') or ('Page' in line and 'of' in line):
                continue
            if line.startswith('(') and ('Method' in line or 'Specimen' in line):
                continue
            # Skip lines that are just specimen types
            if re.match(r'^\(\s*Specimen\s*:', line, re.IGNORECASE):
                continue
            if re.match(r'^(SERUM|PLASMA|BLOOD|URINE)\s*\)?$', line, re.IGNORECASE):
                continue
            cleaned_lines.append(line)

        cleaned_text = '\n'.join(cleaned_lines)

        # Try different extraction patterns
        for pattern_name, pattern in self.test_patterns.items():
            matches = re.finditer(pattern, cleaned_text, re.MULTILINE | re.IGNORECASE)

            for match in matches:
                try:
                    if pattern_name == 'standard' and len(match.groups()) >= 4:
                        test_name = match.group(1).strip()
                        value = match.group(2).strip()
                        unit = match.group(3).strip()
                        reference = match.group(4).strip()

                        # Skip invalid test names
                        if self._is_invalid_test_name(test_name):
                            continue

                        # Avoid duplicates
                        test_key = f"{test_name}:{value}"
                        if test_key in seen_tests:
                            continue
                        seen_tests.add(test_key)

                        test_result = {
                            'name': test_name,
                            'value': value,
                            'unit': unit,
                            'reference_range': reference,
                            'status': self._determine_status(value, reference),
                            'category': self._categorize_single_test(test_name)
                        }

                        tests.append(test_result)

                except Exception as e:
                    logger.debug(f"Error extracting test result: {e}")
                    continue

        # If no tests found with structured patterns, try keyword-based extraction
        if len(tests) < 3:
            keyword_tests = self._extract_tests_by_keywords(text)
            for test in keyword_tests:
                test_key = f"{test['name']}:{test['value']}"
                if test_key not in seen_tests:
                    seen_tests.add(test_key)
                    tests.append(test)

        return tests

    def _is_invalid_test_name(self, name: str) -> bool:
        """Check if extracted name is invalid (specimen type, method, etc.)"""
        invalid_patterns = [
            r'^serum\)?$', r'^plasma\)?$', r'^blood\)?$', r'^urine\)?$',
            r'^\(?\s*specimen', r'^\(?\s*method', r'^result$', r'^units?$', r'^reference',
            r'^page\s+\d+', r'^investigation$', r'^biological',
            r'^edta\s', r'^fluoride\s', r'^whole\s*blood$',
            r'^\s*\)$',  # Lines that are just closing parenthesis
            r'^notes?\s*:', r'^comment', r'^interpretation',
            r'^normal\s*:', r'^desirable\s*:', r'^optimal\s*:', r'^borderline',
            r'^goal\s*:', r'^high\s*risk', r'^very\s*high',
            r'^ada\s+guidelines', r'^ncep', r'^guidelines$',
            r'^name\s*:', r'^age\s*:', r'^gender\s*:', r'^sex\s*:',
            r'^collected\s*:', r'^reported\s*:', r'^processed\s*:', r'^branch\s*:',
            r'^regd\.?\s*office', r'^web\s*:', r'^cin\s*:',
            r'^dr\.\s*[a-z]', r'^pathologist$', r'^reg\.?\s*no'
        ]
        name_lower = name.lower().strip()

        # Check if name is ONLY a specimen type (not part of a test name)
        if re.match(r'^(?:serum|plasma|blood|urine|edta|fluoride)\s*\)?$', name_lower):
            return True

        for pattern in invalid_patterns:
            if re.match(pattern, name_lower):
                return True

        # Too short or too long
        if len(name) < 3 or len(name) > 80:
            return True

        # Mostly numbers (need at least 3 alphabetic characters)
        alpha_count = sum(1 for c in name if c.isalpha())
        if alpha_count < 3:
            return True

        return False

    def _extract_multiline_format(self, text: str) -> List[Dict[str, Any]]:
        """Extract tests from multi-line tabular format common in Indian lab reports"""
        tests = []
        lines = text.split('\n')
        seen_tests = set()

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # Skip non-content lines
            if not line or line.startswith('---') or line.startswith('Page :'):
                i += 1
                continue

            # Skip method/specimen lines
            if line.startswith('(') and ('Method' in line or 'Specimen' in line):
                i += 1
                continue

            # Pattern 1: Line has test name followed by value, unit, reference on SAME line
            # e.g., "Hemoglobin    12.60    g/dL    13.00 - 17.00"
            same_line_match = re.match(
                r'^([A-Z][A-Za-z\s\(\)\-\.,/]+?)\s{2,}([\d\.<>]+(?:\.\d+)?)\s+([a-zA-Z/%^0-9\-\.]+)\s+([\d\.<>]+\s*-\s*[\d\.<>]+|[<>]\s*[\d\.]+|[\d\.]+)',
                line
            )
            if same_line_match:
                test_name = same_line_match.group(1).strip()
                value = same_line_match.group(2).strip()
                unit = same_line_match.group(3).strip()
                reference = same_line_match.group(4).strip()

                if not self._is_invalid_test_name(test_name):
                    test_key = f"{test_name}:{value}"
                    if test_key not in seen_tests:
                        seen_tests.add(test_key)
                        tests.append({
                            'name': test_name,
                            'value': value,
                            'unit': unit,
                            'reference_range': reference,
                            'status': self._determine_status(value, reference),
                            'category': self._categorize_single_test(test_name)
                        })
                i += 1
                continue

            # Pattern 2: Test name on one line, value/unit/reference on later line
            # Check if line looks like a test name
            if re.match(r'^[A-Z][A-Za-z\s\(\)\-\.,/]+$', line) and len(line) > 3:
                test_name = line.strip()

                # Skip if it's a header/section name
                if test_name in ['BIOCHEMISTRY', 'HEMATOLOGY', 'INVESTIGATION', 'RESULT', 'UNITS',
                                 'BIOLOGICAL REFERENCE INTERVAL', 'Final Test Report', 'End of the Report']:
                    i += 1
                    continue

                # Look ahead for value line (skip method/specimen lines)
                value = None
                unit = None
                reference = None

                for j in range(i + 1, min(i + 8, len(lines))):
                    next_line = lines[j].strip()

                    # Skip empty and method/specimen lines
                    if not next_line:
                        continue
                    if next_line.startswith('(') and ('Method' in next_line or 'Specimen' in next_line):
                        continue

                    # Check if this line has value, unit, and reference
                    value_line_match = re.match(
                        r'^([\d\.<>]+(?:\.\d+)?)\s+([a-zA-Z/%^0-9\-\.]+)\s+(.*)',
                        next_line
                    )
                    if value_line_match:
                        value = value_line_match.group(1).strip()
                        unit = value_line_match.group(2).strip()
                        rest = value_line_match.group(3).strip()

                        # Parse reference range from rest
                        ref_match = re.search(r'([\d\.<>]+\s*-\s*[\d\.<>]+|[<>]\s*[\d\.]+)', rest)
                        if ref_match:
                            reference = ref_match.group(1)
                        else:
                            reference = rest  # Keep the full text as reference
                        break

                    # Or just a numeric value alone
                    if re.match(r'^[\d\.<>]+(?:\.\d+)?$', next_line):
                        value = next_line
                        # Look for unit and reference in following lines
                        for k in range(j + 1, min(j + 3, len(lines))):
                            unit_line = lines[k].strip()
                            if unit_line and not unit_line.startswith('('):
                                if re.match(r'^[a-zA-Z/%^0-9\-\.]+$', unit_line):
                                    unit = unit_line
                                elif re.search(r'[\d\.]+\s*-\s*[\d\.]', unit_line):
                                    reference = unit_line
                        break

                if value and not self._is_invalid_test_name(test_name):
                    test_key = f"{test_name}:{value}"
                    if test_key not in seen_tests:
                        seen_tests.add(test_key)
                        tests.append({
                            'name': test_name,
                            'value': value,
                            'unit': unit or '',
                            'reference_range': reference or '',
                            'status': self._determine_status(value, reference or '') if reference else 'unknown',
                            'category': self._categorize_single_test(test_name)
                        })

            i += 1

        return tests

    def _categorize_single_test(self, test_name: str) -> str:
        """Categorize a single test by its name"""
        test_lower = test_name.lower()
        for category, keywords in self.test_keywords.items():
            for keyword in keywords:
                if keyword in test_lower:
                    return category
        return 'other'

    def _extract_tests_by_keywords(self, text: str) -> List[Dict[str, Any]]:
        """Fallback: Extract tests using known test keywords"""
        tests = []
        lines = text.split('\n')

        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Check if line contains test keywords
            for category, keywords in self.test_keywords.items():
                for keyword in keywords:
                    if keyword.lower() in line.lower():
                        # Try to extract numerical value
                        value_match = re.search(r'([\d\.<>]+(?:\.\d+)?)', line)
                        if value_match:
                            tests.append({
                                'name': keyword.title(),
                                'value': value_match.group(1),
                                'unit': '',
                                'reference_range': '',
                                'status': 'unknown',
                                'category': category
                            })
                        break

        return tests

    def _categorize_tests(self, text: str) -> Dict[str, List[str]]:
        """Categorize tests into panels/categories"""
        categories = {}

        for category_name, category_type in self.test_category_map.items():
            if category_name.lower() in text.lower():
                if category_type not in categories:
                    categories[category_type] = []
                categories[category_type].append(category_name)

        return categories

    def _extract_comments(self, text: str) -> List[str]:
        """Extract clinical comments and interpretations"""
        comments = []

        matches = re.finditer(self.comment_pattern, text, re.IGNORECASE | re.DOTALL)
        for match in matches:
            comment = match.group(1).strip()
            if len(comment) > 10:  # Ignore very short comments
                comments.append(comment)

        return comments

    def _determine_status(self, value: str, reference: str) -> str:
        """Determine if test result is normal, high, or low"""
        try:
            # Handle non-numeric values
            if any(char in value for char in ['<', '>', 'Negative', 'Positive', 'Normal']):
                return 'special'

            numeric_value = float(re.sub(r'[<>]', '', value))

            # Parse reference range
            range_match = re.match(self.reference_patterns['range'], reference)
            if range_match:
                min_ref = float(range_match.group(1))
                max_ref = float(range_match.group(2))

                if numeric_value < min_ref:
                    return 'low'
                elif numeric_value > max_ref:
                    return 'high'
                else:
                    return 'normal'

            # Handle less than references
            lt_match = re.match(self.reference_patterns['less_than'], reference)
            if lt_match:
                max_ref = float(lt_match.group(1))
                return 'high' if numeric_value > max_ref else 'normal'

            # Handle greater than references
            gt_match = re.match(self.reference_patterns['greater_than'], reference)
            if gt_match:
                min_ref = float(gt_match.group(1))
                return 'low' if numeric_value < min_ref else 'normal'

            return 'unknown'

        except (ValueError, AttributeError):
            return 'unknown'

    def _identify_abnormal_results(self, tests: List[Dict]) -> List[Dict]:
        """Identify tests with abnormal results"""
        return [test for test in tests if test.get('status') in ['high', 'low']]

    def _identify_critical_results(self, tests: List[Dict]) -> List[Dict]:
        """Identify tests with critical/panic values"""
        critical = []

        # Define critical thresholds for common tests
        critical_thresholds = {
            'hemoglobin': {'low': 7.0, 'high': 20.0},
            'glucose': {'low': 40.0, 'high': 500.0},
            'creatinine': {'high': 5.0},
            'potassium': {'low': 2.5, 'high': 6.5},
            'sodium': {'low': 120.0, 'high': 160.0},
            'platelet': {'low': 50.0, 'high': 1000.0}
        }

        for test in tests:
            test_name_lower = test['name'].lower()

            try:
                value = float(re.sub(r'[<>]', '', test['value']))

                for critical_test, thresholds in critical_thresholds.items():
                    if critical_test in test_name_lower:
                        if 'low' in thresholds and value < thresholds['low']:
                            critical.append(test)
                        elif 'high' in thresholds and value > thresholds['high']:
                            critical.append(test)
                        break

            except (ValueError, KeyError):
                continue

        return critical

    def to_dict(self) -> Dict[str, Any]:
        """Convert processor state to dictionary"""
        return {
            'processor_type': 'lab_report',
            'supported_categories': list(self.test_category_map.keys()),
            'test_keywords_count': sum(len(keywords) for keywords in self.test_keywords.values())
        }
