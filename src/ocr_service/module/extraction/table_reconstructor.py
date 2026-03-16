"""
Table Reconstruction with Header-to-Row Mapping for Healthcare Documents

This module reconstructs structured tables from OCR results, particularly focusing on
medical documents like lab reports, vital signs charts, medication lists, and clinical
summaries. It provides intelligent header-to-row mapping, cell association, and
structured data extraction.

Features:
- Header detection and classification (column headers, row headers, merged headers)
- Cell-to-header mapping with confidence scoring
- Multi-level header support (nested/hierarchical headers)
- Medical table type recognition (labs, vitals, medications, etc.)
- Data validation and type inference for medical values
- Export to structured formats (JSON, CSV, DataFrame)
- Handling of merged cells and complex table layouts
"""

import re
import json
import logging
import sqlite3
from typing import Dict, List, Tuple, Optional, Set, NamedTuple, Union, Any
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from collections import defaultdict, Counter
import threading
import numpy as np
from contextlib import contextmanager

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    logging.warning("Pandas not available. DataFrame features will be limited.")

try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False
    logging.warning("OpenCV not available. Image-based features will be limited.")


@dataclass
class BoundingBox:
    """Represents a bounding box with coordinates"""
    x: int
    y: int
    width: int
    height: int
    
    @property
    def x2(self) -> int:
        return self.x + self.width
    
    @property
    def y2(self) -> int:
        return self.y + self.height
    
    @property
    def center_x(self) -> int:
        return self.x + self.width // 2
    
    @property
    def center_y(self) -> int:
        return self.y + self.height // 2
    
    def overlaps(self, other: 'BoundingBox') -> bool:
        """Check if this bounding box overlaps with another"""
        return not (self.x2 < other.x or other.x2 < self.x or 
                   self.y2 < other.y or other.y2 < self.y)
    
    def intersection_over_union(self, other: 'BoundingBox') -> float:
        """Calculate IoU with another bounding box"""
        if not self.overlaps(other):
            return 0.0
        
        # Calculate intersection
        x_left = max(self.x, other.x)
        y_top = max(self.y, other.y)
        x_right = min(self.x2, other.x2)
        y_bottom = min(self.y2, other.y2)
        
        intersection = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate union
        area1 = self.width * self.height
        area2 = other.width * other.height
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0


@dataclass
class TableCell:
    """Represents a single table cell with content and metadata"""
    text: str
    bbox: BoundingBox
    confidence: float
    row_index: int = -1
    col_index: int = -1
    is_header: bool = False
    is_merged: bool = False
    data_type: str = "text"  # text, numeric, date, percentage, etc.
    medical_category: str = "general"  # lab_value, medication, vital_sign, etc.
    normalized_value: Optional[str] = None


@dataclass
class TableHeader:
    """Represents a table header with hierarchical support"""
    text: str
    bbox: BoundingBox
    level: int  # 0 for top-level, 1 for sub-headers, etc.
    parent_header: Optional['TableHeader'] = None
    child_headers: List['TableHeader'] = field(default_factory=list)
    column_span: int = 1
    row_span: int = 1
    header_type: str = "column"  # column, row, corner
    medical_category: str = "general"


@dataclass
class TableRow:
    """Represents a table row with associated cells"""
    cells: List[TableCell]
    row_index: int
    is_header_row: bool = False
    row_type: str = "data"  # header, data, summary, separator
    confidence: float = 0.0


@dataclass
class ReconstructedTable:
    """Complete reconstructed table with structured data"""
    headers: List[TableHeader]
    rows: List[TableRow]
    table_type: str  # lab_results, medications, vitals, etc.
    bbox: BoundingBox
    confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert table to dictionary format"""
        result = {
            'table_type': self.table_type,
            'confidence': self.confidence,
            'metadata': self.metadata,
            'headers': [],
            'data': []
        }
        
        # Add headers
        for header in self.headers:
            header_dict = {
                'text': header.text,
                'level': header.level,
                'type': header.header_type,
                'medical_category': header.medical_category,
                'column_span': header.column_span,
                'row_span': header.row_span
            }
            result['headers'].append(header_dict)
        
        # Add data rows
        for row in self.rows:
            if not row.is_header_row:
                row_data = {}
                for i, cell in enumerate(row.cells):
                    if i < len(self.headers):
                        header_text = self.headers[i].text
                        row_data[header_text] = {
                            'value': cell.text,
                            'normalized_value': cell.normalized_value,
                            'data_type': cell.data_type,
                            'confidence': cell.confidence,
                            'medical_category': cell.medical_category
                        }
                result['data'].append(row_data)
        
        return result


class TableType:
    """Medical table types"""
    LAB_RESULTS = "lab_results"
    VITAL_SIGNS = "vital_signs"
    MEDICATIONS = "medications"
    ALLERGIES = "allergies"
    PROCEDURES = "procedures"
    BILLING = "billing"
    DEMOGRAPHICS = "demographics"
    INSURANCE = "insurance"
    GENERAL = "general"


class DataType:
    """Cell data types"""
    TEXT = "text"
    NUMERIC = "numeric"
    DATE = "date"
    TIME = "time"
    PERCENTAGE = "percentage"
    CURRENCY = "currency"
    BOOLEAN = "boolean"
    MEDICAL_CODE = "medical_code"


class TableReconstructor:
    """
    Intelligent table reconstruction system for healthcare documents
    
    Reconstructs tables from OCR results with medical domain knowledge,
    providing structured data extraction and header-to-row mapping.
    """
    
    def __init__(self, 
                 confidence_threshold: float = 0.7,
                 cell_merge_threshold: float = 0.8,
                 enable_medical_validation: bool = True,
                 medical_terms_file: Optional[str] = None):
        """
        Initialize table reconstructor
        
        Args:
            confidence_threshold: Minimum confidence for table elements
            cell_merge_threshold: Threshold for merging adjacent cells
            enable_medical_validation: Enable medical data validation
            medical_terms_file: Path to medical terminology file
        """
        self.confidence_threshold = confidence_threshold
        self.cell_merge_threshold = cell_merge_threshold
        self.enable_medical_validation = enable_medical_validation
        self._lock = threading.Lock()
        
        # Medical terminology
        self.medical_terms = set()
        self.lab_test_names = set()
        self.medication_names = set()
        self.vital_sign_names = set()
        
        # Table type patterns
        self.table_type_patterns = {
            TableType.LAB_RESULTS: [
                r'(lab|laboratory|test|result)',
                r'(glucose|hemoglobin|cholesterol|creatinine|bun)',
                r'(normal|abnormal|high|low|range)'
            ],
            TableType.VITAL_SIGNS: [
                r'(vital|signs?)',
                r'(blood pressure|bp|heart rate|hr|temperature|temp)',
                r'(systolic|diastolic|bpm|°f|°c)'
            ],
            TableType.MEDICATIONS: [
                r'(medication|drug|prescription|rx)',
                r'(dosage|dose|frequency|route)',
                r'(mg|ml|tablet|capsule|daily|twice|bid|tid)'
            ]
        }
        
        # Data type patterns
        self.data_type_patterns = {
            DataType.NUMERIC: re.compile(r'^\d+\.?\d*$'),
            DataType.DATE: re.compile(r'\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}'),
            DataType.TIME: re.compile(r'\d{1,2}:\d{2}(?::\d{2})?(?:\s*[ap]m)?', re.IGNORECASE),
            DataType.PERCENTAGE: re.compile(r'\d+\.?\d*%'),
            DataType.CURRENCY: re.compile(r'\$\d+\.?\d*'),
            DataType.BOOLEAN: re.compile(r'^(yes|no|true|false|positive|negative|normal|abnormal)$', re.IGNORECASE),
            DataType.MEDICAL_CODE: re.compile(r'^[A-Z]\d{2,3}(?:\.\d+)?$')  # ICD-10 pattern
        }
        
        # Statistics
        self.stats = {
            'tables_reconstructed': 0,
            'headers_detected': 0,
            'cells_processed': 0,
            'medical_validations': 0,
            'processing_time_total': 0.0
        }
        
        # Load medical terms
        self._load_medical_terminology(medical_terms_file)
        
        logging.info("TableReconstructor initialized")
    
    def _load_medical_terminology(self, terms_file: Optional[str]) -> None:
        """Load medical terminology from file or use defaults"""
        default_terms = {
            'lab_tests': [
                'glucose', 'hemoglobin', 'hematocrit', 'cholesterol', 'triglycerides',
                'hdl', 'ldl', 'creatinine', 'bun', 'sodium', 'potassium', 'chloride',
                'co2', 'anion gap', 'albumin', 'protein', 'bilirubin', 'ast', 'alt',
                'alkaline phosphatase', 'pt', 'ptt', 'inr', 'tsh', 'free t4'
            ],
            'vital_signs': [
                'blood pressure', 'heart rate', 'respiratory rate', 'temperature',
                'oxygen saturation', 'pulse', 'systolic', 'diastolic', 'bp', 'hr',
                'rr', 'temp', 'spo2', 'o2 sat'
            ],
            'medications': [
                'lisinopril', 'metformin', 'amlodipine', 'metoprolol', 'omeprazole',
                'atorvastatin', 'albuterol', 'furosemide', 'warfarin', 'aspirin'
            ]
        }
        
        # Load from file if provided
        if terms_file and Path(terms_file).exists():
            try:
                with open(terms_file, 'r', encoding='utf-8') as f:
                    custom_terms = json.load(f)
                    for category, terms in custom_terms.items():
                        if category in default_terms:
                            default_terms[category].extend(terms)
                logging.info(f"Loaded medical terminology from {terms_file}")
            except Exception as e:
                logging.error(f"Failed to load terminology file: {e}")
        
        # Store terminology
        self.lab_test_names = set(term.lower() for term in default_terms['lab_tests'])
        self.vital_sign_names = set(term.lower() for term in default_terms['vital_signs'])
        self.medication_names = set(term.lower() for term in default_terms['medications'])
        self.medical_terms = self.lab_test_names | self.vital_sign_names | self.medication_names
        
        logging.info(f"Loaded {len(self.medical_terms)} medical terms")
    
    def reconstruct_table(self, 
                         ocr_results: List[Dict],
                         image_path: Optional[str] = None) -> List[ReconstructedTable]:
        """
        Reconstruct tables from OCR results
        
        Args:
            ocr_results: List of OCR results with text and bounding boxes
            image_path: Optional path to source image for visual analysis
            
        Returns:
            List of reconstructed tables
        """
        start_time = datetime.now()
        
        try:
            # Convert OCR results to cells
            cells = self._extract_cells_from_ocr(ocr_results)
            
            # Group cells into potential tables
            table_groups = self._group_cells_into_tables(cells)
            
            # Reconstruct each table
            reconstructed_tables = []
            for cell_group in table_groups:
                table = self._reconstruct_single_table(cell_group, image_path)
                if table and table.confidence >= self.confidence_threshold:
                    reconstructed_tables.append(table)
            
            self.stats['tables_reconstructed'] += len(reconstructed_tables)
            
        except Exception as e:
            logging.error(f"Error in table reconstruction: {e}")
            reconstructed_tables = []
        
        processing_time = (datetime.now() - start_time).total_seconds()
        self.stats['processing_time_total'] += processing_time
        
        return reconstructed_tables
    
    def _extract_cells_from_ocr(self, ocr_results: List[Dict]) -> List[TableCell]:
        """Extract table cells from OCR results"""
        cells = []
        
        for result in ocr_results:
            # Extract required fields
            text = result.get('text', '').strip()
            if not text:
                continue
            
            # Get bounding box
            bbox_data = result.get('bbox', result.get('box', {}))
            if isinstance(bbox_data, dict):
                bbox = BoundingBox(
                    x=bbox_data.get('x', 0),
                    y=bbox_data.get('y', 0),
                    width=bbox_data.get('width', bbox_data.get('w', 0)),
                    height=bbox_data.get('height', bbox_data.get('h', 0))
                )
            elif isinstance(bbox_data, (list, tuple)) and len(bbox_data) >= 4:
                bbox = BoundingBox(x=bbox_data[0], y=bbox_data[1], 
                                 width=bbox_data[2] - bbox_data[0], 
                                 height=bbox_data[3] - bbox_data[1])
            else:
                continue
            
            confidence = result.get('confidence', result.get('conf', 1.0))
            
            # Determine data type
            data_type = self._determine_data_type(text)
            
            # Determine medical category
            medical_category = self._determine_medical_category(text)
            
            # Normalize value if possible
            normalized_value = self._normalize_value(text, data_type, medical_category)
            
            cell = TableCell(
                text=text,
                bbox=bbox,
                confidence=confidence,
                data_type=data_type,
                medical_category=medical_category,
                normalized_value=normalized_value
            )
            
            cells.append(cell)
            self.stats['cells_processed'] += 1
        
        return cells
    
    def _determine_data_type(self, text: str) -> str:
        """Determine the data type of cell text"""
        text = text.strip()
        
        # Check each pattern
        for data_type, pattern in self.data_type_patterns.items():
            if pattern.match(text):
                return data_type
        
        # Default to text
        return DataType.TEXT
    
    def _determine_medical_category(self, text: str) -> str:
        """Determine the medical category of cell text"""
        text_lower = text.lower()
        
        if text_lower in self.lab_test_names:
            return "lab_test"
        elif text_lower in self.vital_sign_names:
            return "vital_sign"
        elif text_lower in self.medication_names:
            return "medication"
        elif any(term in text_lower for term in ['normal', 'abnormal', 'high', 'low']):
            return "result_interpretation"
        elif any(term in text_lower for term in ['mg', 'ml', 'mcg', 'units']):
            return "dosage_unit"
        
        return "general"
    
    def _normalize_value(self, text: str, data_type: str, medical_category: str) -> Optional[str]:
        """Normalize cell value based on type and medical context"""
        if data_type == DataType.NUMERIC:
            # Clean numeric values
            cleaned = re.sub(r'[^\d\.]', '', text)
            try:
                float(cleaned)
                return cleaned
            except ValueError:
                return None
        
        elif data_type == DataType.DATE:
            # Standardize date format
            date_match = self.data_type_patterns[DataType.DATE].search(text)
            if date_match:
                return date_match.group(0)
        
        elif medical_category == "result_interpretation":
            # Normalize result interpretations
            text_lower = text.lower()
            if 'normal' in text_lower:
                return 'normal'
            elif any(term in text_lower for term in ['high', 'elevated', 'increased']):
                return 'high'
            elif any(term in text_lower for term in ['low', 'decreased', 'reduced']):
                return 'low'
            elif any(term in text_lower for term in ['abnormal', 'atypical']):
                return 'abnormal'
        
        return None
    
    def _group_cells_into_tables(self, cells: List[TableCell]) -> List[List[TableCell]]:
        """Group cells into potential table structures"""
        if not cells:
            return []
        
        # Sort cells by position (top to bottom, left to right)
        cells.sort(key=lambda c: (c.bbox.y, c.bbox.x))
        
        # Group cells into rows based on y-coordinates
        rows = []
        current_row = [cells[0]]
        row_y_tolerance = 20  # Pixels tolerance for same row
        
        for cell in cells[1:]:
            if abs(cell.bbox.y - current_row[-1].bbox.y) <= row_y_tolerance:
                current_row.append(cell)
            else:
                # Sort current row by x-coordinate
                current_row.sort(key=lambda c: c.bbox.x)
                rows.append(current_row)
                current_row = [cell]
        
        if current_row:
            current_row.sort(key=lambda c: c.bbox.x)
            rows.append(current_row)
        
        # Group consecutive rows into tables
        table_groups = []
        current_table = []
        
        for i, row in enumerate(rows):
            if not current_table:
                current_table = [cell for cell in row]
            else:
                # Check if this row belongs to the current table
                # Based on column alignment and content similarity
                if self._should_merge_rows_to_table(current_table, row):
                    current_table.extend(row)
                else:
                    # Start new table
                    if len(current_table) > 0:  # Minimum cells for a table
                        table_groups.append(current_table)
                    current_table = [cell for cell in row]
        
        if len(current_table) > 0:
            table_groups.append(current_table)
        
        return table_groups
    
    def _should_merge_rows_to_table(self, current_table_cells: List[TableCell], 
                                   new_row: List[TableCell]) -> bool:
        """Determine if a row should be merged with current table"""
        if not current_table_cells or not new_row:
            return False
        
        # Get existing table bounds
        table_left = min(cell.bbox.x for cell in current_table_cells)
        table_right = max(cell.bbox.x2 for cell in current_table_cells)
        
        # Check if new row overlaps horizontally
        row_left = min(cell.bbox.x for cell in new_row)
        row_right = max(cell.bbox.x2 for cell in new_row)
        
        horizontal_overlap = max(0, min(table_right, row_right) - max(table_left, row_left))
        total_width = max(table_right, row_right) - min(table_left, row_left)
        
        overlap_ratio = horizontal_overlap / total_width if total_width > 0 else 0
        
        # Merge if significant horizontal overlap
        if overlap_ratio > 0.5:
            return True
        
        # Check for medical context similarity
        table_medical_terms = sum(1 for cell in current_table_cells if cell.medical_category != "general")
        row_medical_terms = sum(1 for cell in new_row if cell.medical_category != "general")
        
        if table_medical_terms > 0 and row_medical_terms > 0:
            return True
        
        return False
    
    def _reconstruct_single_table(self, cells: List[TableCell], 
                                 image_path: Optional[str]) -> Optional[ReconstructedTable]:
        """Reconstruct a single table from grouped cells"""
        if len(cells) < 3:  # Minimum cells for a meaningful table
            return None
        
        try:
            # Organize cells into grid
            grid, num_rows, num_cols = self._organize_cells_into_grid(cells)
            
            # Detect headers
            headers = self._detect_headers(grid, num_rows, num_cols)
            
            # Create table rows
            rows = self._create_table_rows(grid, num_rows, num_cols, headers)
            
            # Determine table type
            table_type = self._determine_table_type(cells)
            
            # Calculate overall bounding box
            min_x = min(cell.bbox.x for cell in cells)
            min_y = min(cell.bbox.y for cell in cells)
            max_x = max(cell.bbox.x2 for cell in cells)
            max_y = max(cell.bbox.y2 for cell in cells)
            
            table_bbox = BoundingBox(x=min_x, y=min_y, 
                                   width=max_x - min_x, 
                                   height=max_y - min_y)
            
            # Calculate confidence
            confidence = self._calculate_table_confidence(cells, headers, rows)
            
            # Create metadata
            metadata = {
                'num_rows': num_rows,
                'num_cols': num_cols,
                'num_headers': len(headers),
                'cell_count': len(cells),
                'medical_cells': sum(1 for cell in cells if cell.medical_category != "general")
            }
            
            table = ReconstructedTable(
                headers=headers,
                rows=rows,
                table_type=table_type,
                bbox=table_bbox,
                confidence=confidence,
                metadata=metadata
            )
            
            return table
            
        except Exception as e:
            logging.error(f"Error reconstructing table: {e}")
            return None
    
    def _organize_cells_into_grid(self, cells: List[TableCell]) -> Tuple[Dict, int, int]:
        """Organize cells into a grid structure"""
        # Sort cells by position
        cells.sort(key=lambda c: (c.bbox.y, c.bbox.x))
        
        # Find unique row and column positions
        y_positions = sorted(set(cell.bbox.y for cell in cells))
        x_positions = sorted(set(cell.bbox.x for cell in cells))
        
        # Group cells by approximate rows and columns
        row_tolerance = 15
        col_tolerance = 15
        
        # Create row groups
        row_groups = []
        for y_pos in y_positions:
            row_cells = [cell for cell in cells if abs(cell.bbox.y - y_pos) <= row_tolerance]
            if row_cells:
                row_groups.append(sorted(row_cells, key=lambda c: c.bbox.x))
        
        # Create grid mapping
        grid = {}
        for row_idx, row_cells in enumerate(row_groups):
            col_idx = 0
            for cell in row_cells:
                # Find appropriate column index
                while (row_idx, col_idx) in grid:
                    col_idx += 1
                
                grid[(row_idx, col_idx)] = cell
                cell.row_index = row_idx
                cell.col_index = col_idx
        
        num_rows = len(row_groups)
        num_cols = max(cell.col_index for cell in cells) + 1 if cells else 0
        
        return grid, num_rows, num_cols
    
    def _detect_headers(self, grid: Dict, num_rows: int, num_cols: int) -> List[TableHeader]:
        """Detect table headers from grid"""
        headers = []
        
        # Check first row for column headers
        first_row_cells = [grid.get((0, col)) for col in range(num_cols)]
        first_row_cells = [cell for cell in first_row_cells if cell is not None]
        
        # Heuristics for header detection
        is_header_row = False
        
        if first_row_cells:
            # Check if first row contains medical terms or common header patterns
            header_indicators = ['test', 'result', 'value', 'normal', 'date', 'time', 'name']
            medical_terms_count = sum(1 for cell in first_row_cells 
                                    if any(indicator in cell.text.lower() for indicator in header_indicators))
            
            if medical_terms_count >= len(first_row_cells) * 0.5:
                is_header_row = True
        
        # Create headers
        if is_header_row:
            for col in range(num_cols):
                cell = grid.get((0, col))
                if cell:
                    medical_category = self._determine_medical_category(cell.text)
                    
                    header = TableHeader(
                        text=cell.text,
                        bbox=cell.bbox,
                        level=0,
                        header_type="column",
                        medical_category=medical_category
                    )
                    
                    headers.append(header)
                    cell.is_header = True
                    self.stats['headers_detected'] += 1
        
        # Check first column for row headers
        first_col_cells = [grid.get((row, 0)) for row in range(1 if is_header_row else 0, num_rows)]
        first_col_cells = [cell for cell in first_col_cells if cell is not None]
        
        if first_col_cells and len(first_col_cells) > 1:
            # Check if first column contains consistent header-like content
            if all(cell.medical_category != "general" or 
                  any(term in cell.text.lower() for term in ['patient', 'test', 'medication'])
                  for cell in first_col_cells[:3]):  # Check first 3 cells
                
                for row in range(1 if is_header_row else 0, num_rows):
                    cell = grid.get((row, 0))
                    if cell:
                        header = TableHeader(
                            text=cell.text,
                            bbox=cell.bbox,
                            level=0,
                            header_type="row",
                            medical_category=self._determine_medical_category(cell.text)
                        )
                        headers.append(header)
                        cell.is_header = True
        
        return headers
    
    def _create_table_rows(self, grid: Dict, num_rows: int, num_cols: int, 
                          headers: List[TableHeader]) -> List[TableRow]:
        """Create table rows from grid"""
        rows = []
        
        # Determine if first row is header
        has_column_headers = any(h.header_type == "column" for h in headers)
        start_row = 1 if has_column_headers else 0
        
        for row_idx in range(start_row, num_rows):
            row_cells = []
            
            for col_idx in range(num_cols):
                cell = grid.get((row_idx, col_idx))
                if cell:
                    row_cells.append(cell)
                else:
                    # Create empty cell placeholder
                    empty_cell = TableCell(
                        text="",
                        bbox=BoundingBox(0, 0, 0, 0),
                        confidence=0.0,
                        row_index=row_idx,
                        col_index=col_idx
                    )
                    row_cells.append(empty_cell)
            
            if row_cells:
                # Calculate row confidence
                row_confidence = sum(cell.confidence for cell in row_cells if cell.text) / len(row_cells)
                
                # Determine if this is a data row or special row
                row_type = "data"
                if any(cell.is_header for cell in row_cells):
                    row_type = "header"
                
                table_row = TableRow(
                    cells=row_cells,
                    row_index=row_idx,
                    is_header_row=(row_type == "header"),
                    row_type=row_type,
                    confidence=row_confidence
                )
                
                rows.append(table_row)
        
        return rows
    
    def _determine_table_type(self, cells: List[TableCell]) -> str:
        """Determine the type of medical table"""
        cell_texts = [cell.text.lower() for cell in cells]
        all_text = ' '.join(cell_texts)
        
        # Count matches for each table type
        type_scores = {}
        for table_type, patterns in self.table_type_patterns.items():
            score = 0
            for pattern in patterns:
                matches = len(re.findall(pattern, all_text, re.IGNORECASE))
                score += matches
            type_scores[table_type] = score
        
        # Return type with highest score
        if type_scores:
            best_type = max(type_scores, key=type_scores.get)
            if type_scores[best_type] > 0:
                return best_type
        
        return TableType.GENERAL
    
    def _calculate_table_confidence(self, cells: List[TableCell], 
                                   headers: List[TableHeader], 
                                   rows: List[TableRow]) -> float:
        """Calculate overall confidence in table reconstruction"""
        if not cells:
            return 0.0
        
        # Average cell confidence
        avg_cell_confidence = sum(cell.confidence for cell in cells) / len(cells)
        
        # Header detection bonus
        header_bonus = 0.1 if headers else 0.0
        
        # Medical content bonus
        medical_cells = sum(1 for cell in cells if cell.medical_category != "general")
        medical_bonus = min(0.2, medical_cells / len(cells) * 0.4)
        
        # Structure bonus (regular grid)
        structure_bonus = 0.1 if len(rows) > 1 and all(len(row.cells) > 1 for row in rows) else 0.0
        
        total_confidence = avg_cell_confidence + header_bonus + medical_bonus + structure_bonus
        
        return min(1.0, max(0.0, total_confidence))
    
    def export_to_dataframe(self, table: ReconstructedTable) -> Optional['pd.DataFrame']:
        """Export reconstructed table to pandas DataFrame"""
        if not PANDAS_AVAILABLE:
            logging.warning("Pandas not available. Cannot export to DataFrame.")
            return None
        
        try:
            # Prepare data for DataFrame
            data = []
            column_names = []
            
            # Get column headers
            column_headers = [h for h in table.headers if h.header_type == "column"]
            if column_headers:
                column_names = [h.text for h in column_headers]
            else:
                # Generate generic column names
                max_cols = max(len(row.cells) for row in table.rows) if table.rows else 0
                column_names = [f"Column_{i+1}" for i in range(max_cols)]
            
            # Extract data rows
            for row in table.rows:
                if not row.is_header_row:
                    row_data = []
                    for i, cell in enumerate(row.cells):
                        if i < len(column_names):
                            value = cell.normalized_value if cell.normalized_value else cell.text
                            row_data.append(value)
                    
                    # Ensure row has same number of columns
                    while len(row_data) < len(column_names):
                        row_data.append("")
                    
                    data.append(row_data)
            
            # Create DataFrame
            df = pd.DataFrame(data, columns=column_names)
            return df
            
        except Exception as e:
            logging.error(f"Error creating DataFrame: {e}")
            return None
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get reconstruction statistics"""
        stats = self.stats.copy()
        
        if stats['tables_reconstructed'] > 0:
            stats['avg_processing_time'] = stats['processing_time_total'] / stats['tables_reconstructed']
            stats['avg_cells_per_table'] = stats['cells_processed'] / stats['tables_reconstructed']
            stats['avg_headers_per_table'] = stats['headers_detected'] / stats['tables_reconstructed']
        
        return stats


def test_table_reconstructor():
    """Test the table reconstructor with sample OCR data"""
    print("=== Table Reconstructor Test ===\n")
    
    # Sample OCR results representing a lab results table
    sample_ocr_results = [
        # Header row
        {"text": "Test Name", "bbox": {"x": 10, "y": 10, "width": 100, "height": 20}, "confidence": 0.95},
        {"text": "Result", "bbox": {"x": 120, "y": 10, "width": 80, "height": 20}, "confidence": 0.92},
        {"text": "Normal Range", "bbox": {"x": 210, "y": 10, "width": 100, "height": 20}, "confidence": 0.90},
        {"text": "Status", "bbox": {"x": 320, "y": 10, "width": 60, "height": 20}, "confidence": 0.88},
        
        # Data rows
        {"text": "Glucose", "bbox": {"x": 10, "y": 40, "width": 100, "height": 20}, "confidence": 0.93},
        {"text": "95", "bbox": {"x": 120, "y": 40, "width": 80, "height": 20}, "confidence": 0.96},
        {"text": "70-100 mg/dl", "bbox": {"x": 210, "y": 40, "width": 100, "height": 20}, "confidence": 0.89},
        {"text": "Normal", "bbox": {"x": 320, "y": 40, "width": 60, "height": 20}, "confidence": 0.91},
        
        {"text": "Cholesterol", "bbox": {"x": 10, "y": 70, "width": 100, "height": 20}, "confidence": 0.94},
        {"text": "220", "bbox": {"x": 120, "y": 70, "width": 80, "height": 20}, "confidence": 0.97},
        {"text": "<200 mg/dl", "bbox": {"x": 210, "y": 70, "width": 100, "height": 20}, "confidence": 0.87},
        {"text": "High", "bbox": {"x": 320, "y": 70, "width": 60, "height": 20}, "confidence": 0.93},
        
        {"text": "Hemoglobin", "bbox": {"x": 10, "y": 100, "width": 100, "height": 20}, "confidence": 0.92},
        {"text": "14.2", "bbox": {"x": 120, "y": 100, "width": 80, "height": 20}, "confidence": 0.95},
        {"text": "12-16 g/dl", "bbox": {"x": 210, "y": 100, "width": 100, "height": 20}, "confidence": 0.88},
        {"text": "Normal", "bbox": {"x": 320, "y": 100, "width": 60, "height": 20}, "confidence": 0.90},
    ]
    
    # Initialize reconstructor
    reconstructor = TableReconstructor(confidence_threshold=0.7)
    
    # Test reconstruction
    print("Processing sample lab results table...")
    tables = reconstructor.reconstruct_table(sample_ocr_results)
    
    print(f"Reconstructed {len(tables)} table(s)\n")
    
    for i, table in enumerate(tables, 1):
        print(f"=== Table {i} ===")
        print(f"Type: {table.table_type}")
        print(f"Confidence: {table.confidence:.2f}")
        print(f"Headers: {len(table.headers)}")
        print(f"Rows: {len(table.rows)}")
        print(f"Metadata: {table.metadata}")
        print()
        
        # Display headers
        print("Headers:")
        for j, header in enumerate(table.headers):
            print(f"  {j+1}. '{header.text}' ({header.header_type}, {header.medical_category})")
        print()
        
        # Display data
        print("Data rows:")
        for j, row in enumerate(table.rows):
            if not row.is_header_row:
                row_data = [cell.text for cell in row.cells if cell.text]
                print(f"  Row {j+1}: {row_data}")
        print()
        
        # Convert to dictionary
        table_dict = table.to_dict()
        print("Table as dictionary structure:")
        print(json.dumps(table_dict, indent=2))
        print()
        
        # Test DataFrame export if pandas available
        if PANDAS_AVAILABLE:
            df = reconstructor.export_to_dataframe(table)
            if df is not None:
                print("DataFrame representation:")
                print(df)
                print()
        
        print("-" * 60)
    
    # Display statistics
    print("\n=== Reconstruction Statistics ===")
    stats = reconstructor.get_statistics()
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    print(f"\nTest completed. Processed {len(sample_ocr_results)} OCR results.")


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Run tests
    test_table_reconstructor()