"""
Medical Table Processor for Healthcare-Specific Table Analysis
Specializes in processing lab reports, medication lists, vital signs, and other medical tables.
"""

import logging
import re
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field
import pandas as pd
import numpy as np
from enum import Enum

from .table_extractor import TableExtractionResult, TableType

logger = logging.getLogger(__name__)


class LabTestCategory(Enum):
    """Categories of lab tests"""
    BLOOD_CHEMISTRY = "blood_chemistry"
    HEMATOLOGY = "hematology" 
    LIPID_PROFILE = "lipid_profile"
    LIVER_FUNCTION = "liver_function"
    KIDNEY_FUNCTION = "kidney_function"
    THYROID_FUNCTION = "thyroid_function"
    CARDIAC_MARKERS = "cardiac_markers"
    DIABETES_MARKERS = "diabetes_markers"
    UNKNOWN = "unknown"


@dataclass
class LabResult:
    """Individual lab test result"""
    test_name: str
    value: Union[str, float, None]
    unit: Optional[str] = None
    reference_range: Optional[str] = None
    flag: Optional[str] = None  # High, Low, Normal, etc.
    category: LabTestCategory = LabTestCategory.UNKNOWN
    confidence: float = 0.0


@dataclass
class MedicationEntry:
    """Individual medication entry"""
    name: str
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    route: Optional[str] = None
    duration: Optional[str] = None
    instructions: Optional[str] = None
    category: Optional[str] = None


@dataclass
class VitalSign:
    """Individual vital sign measurement"""
    parameter: str
    value: Union[str, float, None]
    unit: Optional[str] = None
    timestamp: Optional[str] = None
    category: str = "vital_sign"


@dataclass
class ProcessedMedicalTable:
    """Processed medical table with structured data"""
    table_type: TableType
    original_table: pd.DataFrame
    structured_data: Dict[str, Any]
    lab_results: List[LabResult] = field(default_factory=list)
    medications: List[MedicationEntry] = field(default_factory=list)
    vital_signs: List[VitalSign] = field(default_factory=list)
    confidence: float = 0.0
    processing_notes: List[str] = field(default_factory=list)


class MedicalTableProcessor:
    """
    Specialized processor for medical tables.
    Converts raw table extractions into structured medical data.
    """
    
    def __init__(self):
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        
        # Medical terminology patterns
        self.lab_test_patterns = self._initialize_lab_patterns()
        self.medication_patterns = self._initialize_medication_patterns()
        self.vital_sign_patterns = self._initialize_vital_patterns()
        self.unit_patterns = self._initialize_unit_patterns()
    
    def process_medical_tables(self, extraction_result: TableExtractionResult) -> List[ProcessedMedicalTable]:
        """
        Process extracted tables into structured medical data.
        
        Args:
            extraction_result: Result from TableExtractor
            
        Returns:
            List of ProcessedMedicalTable objects
        """
        processed_tables = []
        
        if not extraction_result.success or not extraction_result.tables:
            self.logger.warning("No tables to process")
            return processed_tables
        
        for i, table in enumerate(extraction_result.tables):
            try:
                table_type = extraction_result.table_types[i] if i < len(extraction_result.table_types) else TableType.UNKNOWN
                confidence = extraction_result.confidence_scores[i] if i < len(extraction_result.confidence_scores) else 0.5
                
                processed = self._process_single_table(table, table_type, confidence)
                processed_tables.append(processed)
                
            except Exception as e:
                self.logger.error(f"Failed to process table {i}: {str(e)}")
                # Create minimal processed table
                processed_tables.append(ProcessedMedicalTable(
                    table_type=TableType.UNKNOWN,
                    original_table=table,
                    structured_data={'error': str(e)},
                    confidence=0.0,
                    processing_notes=[f"Processing failed: {str(e)}"]
                ))
        
        self.logger.info(f"Processed {len(processed_tables)} medical tables")
        return processed_tables
    
    def _process_single_table(self, table: pd.DataFrame, table_type: TableType, confidence: float) -> ProcessedMedicalTable:
        """Process a single table based on its type"""
        processed = ProcessedMedicalTable(
            table_type=table_type,
            original_table=table,
            structured_data={},
            confidence=confidence
        )
        
        if table_type == TableType.LAB_REPORT:
            processed = self._process_lab_report(processed)
        elif table_type == TableType.MEDICATION_LIST:
            processed = self._process_medication_list(processed)
        elif table_type == TableType.VITAL_SIGNS:
            processed = self._process_vital_signs(processed)
        elif table_type == TableType.DOSAGE_SCHEDULE:
            processed = self._process_dosage_schedule(processed)
        else:
            processed = self._process_generic_table(processed)
        
        return processed
    
    def _process_lab_report(self, processed: ProcessedMedicalTable) -> ProcessedMedicalTable:
        """Process lab report table"""
        table = processed.original_table
        lab_results = []
        
        # Common lab report structures
        for index, row in table.iterrows():
            try:
                # Try to identify test name, value, unit, reference range columns
                row_data = row.dropna().astype(str).str.strip()
                
                if len(row_data) >= 2:
                    test_name = row_data.iloc[0]
                    value_text = row_data.iloc[1]
                    
                    # Extract numeric value and unit
                    value, unit = self._extract_value_and_unit(value_text)
                    
                    # Get reference range if available
                    ref_range = row_data.iloc[2] if len(row_data) > 2 else None
                    
                    # Determine flag (High, Low, Normal)
                    flag = self._determine_lab_flag(value, ref_range) if len(row_data) > 3 else None
                    
                    # Classify test category
                    category = self._classify_lab_test(test_name)
                    
                    lab_result = LabResult(
                        test_name=test_name,
                        value=value,
                        unit=unit,
                        reference_range=ref_range,
                        flag=flag,
                        category=category,
                        confidence=processed.confidence
                    )
                    
                    lab_results.append(lab_result)
                    
            except Exception as e:
                processed.processing_notes.append(f"Failed to process row {index}: {str(e)}")
        
        processed.lab_results = lab_results
        processed.structured_data = {
            'total_tests': len(lab_results),
            'abnormal_results': len([r for r in lab_results if r.flag and r.flag.lower() in ['high', 'low']]),
            'categories': list(set(r.category.value for r in lab_results))
        }
        
        return processed
    
    def _process_medication_list(self, processed: ProcessedMedicalTable) -> ProcessedMedicalTable:
        """Process medication list table"""
        table = processed.original_table
        medications = []
        
        for index, row in table.iterrows():
            try:
                row_data = row.dropna().astype(str).str.strip()
                
                if len(row_data) >= 1:
                    # Extract medication information
                    med_name = row_data.iloc[0]
                    dosage = row_data.iloc[1] if len(row_data) > 1 else None
                    frequency = row_data.iloc[2] if len(row_data) > 2 else None
                    duration = row_data.iloc[3] if len(row_data) > 3 else None
                    
                    # Clean and standardize medication name
                    med_name = self._clean_medication_name(med_name)
                    
                    # Extract dosage information
                    if dosage:
                        dosage = self._standardize_dosage(dosage)
                    
                    # Extract frequency
                    if frequency:
                        frequency = self._standardize_frequency(frequency)
                    
                    medication = MedicationEntry(
                        name=med_name,
                        dosage=dosage,
                        frequency=frequency,
                        duration=duration,
                        category=self._classify_medication(med_name)
                    )
                    
                    medications.append(medication)
                    
            except Exception as e:
                processed.processing_notes.append(f"Failed to process medication row {index}: {str(e)}")
        
        processed.medications = medications
        processed.structured_data = {
            'total_medications': len(medications),
            'unique_categories': list(set(m.category for m in medications if m.category))
        }
        
        return processed
    
    def _process_vital_signs(self, processed: ProcessedMedicalTable) -> ProcessedMedicalTable:
        """Process vital signs table"""
        table = processed.original_table
        vital_signs = []
        
        for index, row in table.iterrows():
            try:
                row_data = row.dropna().astype(str).str.strip()
                
                if len(row_data) >= 2:
                    parameter = row_data.iloc[0]
                    value_text = row_data.iloc[1]
                    
                    # Extract value and unit
                    value, unit = self._extract_value_and_unit(value_text)
                    
                    # Get timestamp if available
                    timestamp = row_data.iloc[2] if len(row_data) > 2 else None
                    
                    vital_sign = VitalSign(
                        parameter=parameter,
                        value=value,
                        unit=unit,
                        timestamp=timestamp
                    )
                    
                    vital_signs.append(vital_sign)
                    
            except Exception as e:
                processed.processing_notes.append(f"Failed to process vital sign row {index}: {str(e)}")
        
        processed.vital_signs = vital_signs
        processed.structured_data = {
            'total_measurements': len(vital_signs),
            'parameters': [vs.parameter for vs in vital_signs]
        }
        
        return processed
    
    def _process_dosage_schedule(self, processed: ProcessedMedicalTable) -> ProcessedMedicalTable:
        """Process dosage schedule table"""
        # This is similar to medication list but focuses on timing
        return self._process_medication_list(processed)
    
    def _process_generic_table(self, processed: ProcessedMedicalTable) -> ProcessedMedicalTable:
        """Process generic table with basic structure extraction"""
        table = processed.original_table
        
        processed.structured_data = {
            'rows': len(table),
            'columns': len(table.columns),
            'headers': list(table.columns),
            'sample_data': table.head(3).to_dict() if not table.empty else {}
        }
        
        return processed
    
    # Utility methods for data extraction and cleaning
    
    def _extract_value_and_unit(self, text: str) -> Tuple[Union[float, str, None], Optional[str]]:
        """Extract numeric value and unit from text"""
        if not isinstance(text, str):
            return text, None
        
        # Pattern to match number with optional unit
        pattern = r'([+-]?\\d+(?:\\.\\d+)?)\\s*([a-zA-Z/]+)?'
        match = re.search(pattern, text.strip())
        
        if match:
            try:
                value = float(match.group(1))
                unit = match.group(2) if match.group(2) else None
                return value, unit
            except ValueError:
                return text, None
        
        return text, None
    
    def _determine_lab_flag(self, value: Union[float, str], ref_range: Optional[str]) -> Optional[str]:
        """Determine if lab value is high, low, or normal"""
        if not isinstance(value, (int, float)) or not ref_range:
            return None
        
        # Parse reference range (e.g., "10-20", "< 5", "> 100")
        range_pattern = r'([<>]?)\\s*([\\d.]+)(?:\\s*-\\s*([\\d.]+))?'
        match = re.search(range_pattern, str(ref_range))
        
        if match:
            operator = match.group(1)
            min_val = float(match.group(2))
            max_val = float(match.group(3)) if match.group(3) else None
            
            if operator == '<' and value >= min_val:
                return "High"
            elif operator == '>' and value <= min_val:
                return "Low"
            elif max_val and (value < min_val or value > max_val):
                return "High" if value > max_val else "Low"
            else:
                return "Normal"
        
        return None
    
    def _classify_lab_test(self, test_name: str) -> LabTestCategory:
        """Classify lab test into category"""
        test_name_lower = test_name.lower()
        
        # Blood chemistry
        if any(term in test_name_lower for term in ['glucose', 'sodium', 'potassium', 'chloride', 'co2']):
            return LabTestCategory.BLOOD_CHEMISTRY
        
        # Hematology
        elif any(term in test_name_lower for term in ['hemoglobin', 'hematocrit', 'wbc', 'rbc', 'platelet']):
            return LabTestCategory.HEMATOLOGY
        
        # Lipid profile
        elif any(term in test_name_lower for term in ['cholesterol', 'triglyceride', 'hdl', 'ldl']):
            return LabTestCategory.LIPID_PROFILE
        
        # Liver function
        elif any(term in test_name_lower for term in ['alt', 'ast', 'bilirubin', 'alkaline phosphatase']):
            return LabTestCategory.LIVER_FUNCTION
        
        # Kidney function
        elif any(term in test_name_lower for term in ['creatinine', 'urea', 'bun']):
            return LabTestCategory.KIDNEY_FUNCTION
        
        # Thyroid
        elif any(term in test_name_lower for term in ['tsh', 'thyroxine', 't3', 't4']):
            return LabTestCategory.THYROID_FUNCTION
        
        # Cardiac markers
        elif any(term in test_name_lower for term in ['troponin', 'ck-mb', 'bnp']):
            return LabTestCategory.CARDIAC_MARKERS
        
        # Diabetes markers
        elif any(term in test_name_lower for term in ['hba1c', 'fasting glucose', 'random glucose']):
            return LabTestCategory.DIABETES_MARKERS
        
        return LabTestCategory.UNKNOWN
    
    def _clean_medication_name(self, name: str) -> str:
        """Clean and standardize medication name"""
        if not isinstance(name, str):
            return str(name)
        
        # Remove common prefixes like "Tab.", "Cap.", "Inj."
        name = re.sub(r'^(Tab\\.?|Cap\\.?|Inj\\.?|Syr\\.?)\\s*', '', name, flags=re.IGNORECASE)
        
        # Clean extra whitespace
        name = ' '.join(name.split())
        
        return name.strip()
    
    def _standardize_dosage(self, dosage: str) -> str:
        """Standardize dosage format"""
        if not isinstance(dosage, str):
            return str(dosage)
        
        # Standardize units
        dosage = re.sub(r'\\bmg\\b', 'mg', dosage, flags=re.IGNORECASE)
        dosage = re.sub(r'\\bml\\b', 'ml', dosage, flags=re.IGNORECASE)
        dosage = re.sub(r'\\bmcg\\b', 'mcg', dosage, flags=re.IGNORECASE)
        
        return dosage.strip()
    
    def _standardize_frequency(self, frequency: str) -> str:
        """Standardize frequency format"""
        if not isinstance(frequency, str):
            return str(frequency)
        
        # Common frequency mappings
        freq_map = {
            'od': 'Once daily',
            'bd': 'Twice daily', 
            'tid': 'Three times daily',
            'qid': 'Four times daily',
            'sos': 'As needed',
            'stat': 'Immediately'
        }
        
        freq_lower = frequency.lower().strip()
        return freq_map.get(freq_lower, frequency)
    
    def _classify_medication(self, name: str) -> Optional[str]:
        """Classify medication into therapeutic category"""
        if not isinstance(name, str):
            return None
        
        name_lower = name.lower()
        
        # Basic classification - can be expanded with drug database
        if any(term in name_lower for term in ['metformin', 'glipizide', 'insulin']):
            return "Antidiabetic"
        elif any(term in name_lower for term in ['amlodipine', 'lisinopril', 'losartan']):
            return "Antihypertensive"
        elif any(term in name_lower for term in ['atorvastatin', 'simvastatin']):
            return "Lipid-lowering"
        elif any(term in name_lower for term in ['amoxicillin', 'ciprofloxacin']):
            return "Antibiotic"
        elif any(term in name_lower for term in ['paracetamol', 'ibuprofen']):
            return "Analgesic"
        
        return "Unknown"
    
    # Pattern initialization methods
    
    def _initialize_lab_patterns(self) -> Dict[str, List[str]]:
        """Initialize lab test recognition patterns"""
        return {
            'glucose_tests': ['glucose', 'sugar', 'fbs', 'rbs', 'ppbs'],
            'lipid_tests': ['cholesterol', 'triglyceride', 'hdl', 'ldl', 'vldl'],
            'liver_tests': ['sgot', 'sgpt', 'alt', 'ast', 'bilirubin', 'alp'],
            'kidney_tests': ['creatinine', 'urea', 'bun', 'uric acid'],
            'complete_blood_count': ['hemoglobin', 'hematocrit', 'wbc', 'rbc', 'platelets', 'mcv', 'mch']
        }
    
    def _initialize_medication_patterns(self) -> Dict[str, List[str]]:
        """Initialize medication recognition patterns"""
        return {
            'dosage_forms': ['tab', 'cap', 'inj', 'syr', 'drops', 'oint', 'cream'],
            'frequencies': ['od', 'bd', 'tid', 'qid', 'sos', 'stat', 'prn'],
            'routes': ['oral', 'iv', 'im', 'sc', 'topical']
        }
    
    def _initialize_vital_patterns(self) -> Dict[str, List[str]]:
        """Initialize vital sign recognition patterns"""
        return {
            'blood_pressure': ['bp', 'blood pressure', 'systolic', 'diastolic'],
            'temperature': ['temp', 'temperature', 'fever'],
            'pulse': ['pulse', 'heart rate', 'hr'],
            'respiratory': ['rr', 'respiratory rate', 'breathing'],
            'oxygen': ['spo2', 'oxygen saturation', 'pulse ox']
        }
    
    def _initialize_unit_patterns(self) -> Dict[str, List[str]]:
        """Initialize unit recognition patterns"""
        return {
            'weight': ['kg', 'gm', 'mg', 'mcg', 'pound', 'lb'],
            'volume': ['ml', 'liter', 'cc', 'fl oz'],
            'percentage': ['%', 'percent'],
            'pressure': ['mmhg', 'mm hg'],
            'temperature': ['c', 'f', 'celsius', 'fahrenheit']
        }