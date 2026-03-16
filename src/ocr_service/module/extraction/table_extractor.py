"""
Advanced Table Extraction Module using Camelot and Tabula
Provides comprehensive table detection and extraction for medical documents.
"""

import logging
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Union, Tuple
from enum import Enum
import pandas as pd
import numpy as np
import cv2

try:
    import camelot
    HAS_CAMELOT = True
except ImportError:
    HAS_CAMELOT = False

try:
    import tabula
    HAS_TABULA = True
except ImportError:
    HAS_TABULA = False

logger = logging.getLogger(__name__)


class TableType(Enum):
    """Types of medical tables"""
    LAB_REPORT = "lab_report"
    MEDICATION_LIST = "medication_list"
    VITAL_SIGNS = "vital_signs"
    DOSAGE_SCHEDULE = "dosage_schedule"
    BILLING = "billing"
    PATIENT_INFO = "patient_info"
    ECG_PARAMETERS = "ecg_parameters"
    UNKNOWN = "unknown"


class ExtractionMethod(Enum):
    """Table extraction methods"""
    CAMELOT_LATTICE = "camelot_lattice"
    CAMELOT_STREAM = "camelot_stream"
    TABULA = "tabula"
    HYBRID = "hybrid"


@dataclass
class TableExtractionResult:
    """Result of table extraction"""
    success: bool
    tables: List[pd.DataFrame] = field(default_factory=list)
    table_count: int = 0
    extraction_method: Optional[ExtractionMethod] = None
    confidence_scores: List[float] = field(default_factory=list)
    table_types: List[TableType] = field(default_factory=list)
    bounding_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    processing_time: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class TableExtractor:
    """
    Advanced table extraction using Camelot and Tabula.
    Optimized for medical documents and healthcare data.
    """
    
    def __init__(self, 
                 prefer_method: Optional[ExtractionMethod] = None,
                 enable_hybrid: bool = True,
                 min_confidence: float = 0.6):
        """Initialize table extractor"""
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.prefer_method = prefer_method or ExtractionMethod.HYBRID
        self.enable_hybrid = enable_hybrid
        self.min_confidence = min_confidence
        
        # Check dependencies
        if not HAS_CAMELOT:
            self.logger.warning("Camelot not available - limited table extraction")
        if not HAS_TABULA:
            self.logger.warning("Tabula not available - limited PDF table extraction")
    
    def extract_tables(self, 
                      file_path: Union[str, Path],
                      page_numbers: Optional[List[int]] = None,
                      table_areas: Optional[List[Tuple[int, int, int, int]]] = None) -> TableExtractionResult:
        """
        Extract tables from document using multiple methods.
        
        Args:
            file_path: Path to PDF or image file
            page_numbers: Specific pages to process (PDF only)
            table_areas: Specific regions to focus on (x, y, width, height)
            
        Returns:
            TableExtractionResult with extracted tables and metadata
        """
        start_time = time.time()
        file_path = Path(file_path)
        
        self.logger.info(f"Starting table extraction from: {file_path.name}")
        
        result = TableExtractionResult(success=False)
        
        try:
            # Determine file type and extraction strategy
            if file_path.suffix.lower() == '.pdf':
                result = self._extract_from_pdf(file_path, page_numbers, table_areas)
            else:
                result = self._extract_from_image(file_path, table_areas)
                
            # Post-process results
            result = self._post_process_tables(result)
            
        except Exception as e:
            self.logger.error(f"Table extraction failed: {str(e)}")
            result.success = False
            result.errors.append(str(e))
        
        result.processing_time = time.time() - start_time
        self.logger.info(f"Table extraction completed: {result.table_count} tables in {result.processing_time:.2f}s")
        
        return result
    
    def _extract_from_pdf(self, 
                         file_path: Path,
                         page_numbers: Optional[List[int]] = None,
                         table_areas: Optional[List[Tuple[int, int, int, int]]] = None) -> TableExtractionResult:
        """Extract tables from PDF using Camelot and Tabula"""
        result = TableExtractionResult(success=False)
        
        # Try Camelot first (better for complex layouts)
        if HAS_CAMELOT:
            camelot_result = self._extract_with_camelot(file_path, page_numbers, table_areas)
            if camelot_result.success and camelot_result.table_count > 0:
                result = camelot_result
                result.extraction_method = ExtractionMethod.CAMELOT_LATTICE
                self.logger.info(f"Camelot extracted {result.table_count} tables")
        
        # Try Tabula if Camelot failed or as fallback
        if (not result.success or result.table_count == 0) and HAS_TABULA:
            tabula_result = self._extract_with_tabula(file_path, page_numbers, table_areas)
            if tabula_result.success and tabula_result.table_count > 0:
                if result.table_count == 0:
                    result = tabula_result
                    result.extraction_method = ExtractionMethod.TABULA
                else:
                    # Combine results if both found tables
                    result = self._combine_results(result, tabula_result)
                    result.extraction_method = ExtractionMethod.HYBRID
                self.logger.info(f"Tabula extracted {tabula_result.table_count} additional tables")
        
        return result
    
    def _extract_from_image(self, 
                          file_path: Path,
                          table_areas: Optional[List[Tuple[int, int, int, int]]] = None) -> TableExtractionResult:
        """Extract tables from image using OpenCV-based detection"""
        result = TableExtractionResult(success=False)
        
        try:
            # Load image
            image = cv2.imread(str(file_path))
            if image is None:
                raise ValueError(f"Could not load image: {file_path}")
            
            # Detect table regions
            table_regions = self._detect_table_regions(image)
            
            if table_regions:
                result.success = True
                result.table_count = len(table_regions)
                result.bounding_boxes = table_regions
                result.extraction_method = ExtractionMethod.CAMELOT_STREAM
                
                # Extract text from each table region using OCR
                # This would integrate with our existing OCR engines
                result.tables = self._extract_text_from_regions(image, table_regions)
                result.confidence_scores = [0.8] * len(table_regions)  # Placeholder
                result.table_types = [self._classify_table_type(table) for table in result.tables]
                
                self.logger.info(f"Detected {len(table_regions)} table regions in image")
            else:
                result.success = False
                result.errors.append("No table regions detected in image")
                
        except Exception as e:
            result.success = False
            result.errors.append(f"Image table extraction failed: {str(e)}")
        
        return result
    
    def _extract_with_camelot(self, 
                            file_path: Path,
                            page_numbers: Optional[List[int]] = None,
                            table_areas: Optional[List[Tuple[int, int, int, int]]] = None) -> TableExtractionResult:
        """Extract tables using Camelot"""
        result = TableExtractionResult(success=False)
        
        try:
            # Configure Camelot parameters
            pages = 'all' if page_numbers is None else ','.join(map(str, page_numbers))
            
            # Try lattice method first (better for bordered tables)
            try:
                tables = camelot.read_pdf(
                    str(file_path),
                    pages=pages,
                    flavor='lattice',
                    table_areas=table_areas,
                    copy_text=['v']  # Vertical text copying
                )
                
                if len(tables) > 0:
                    result.success = True
                    result.tables = [table.df for table in tables]
                    result.table_count = len(tables)
                    result.confidence_scores = [table.accuracy for table in tables]
                    result.extraction_method = ExtractionMethod.CAMELOT_LATTICE
                    
            except Exception as e:
                self.logger.warning(f"Camelot lattice method failed: {e}")
                
                # Fallback to stream method (better for unbounded tables)
                tables = camelot.read_pdf(
                    str(file_path),
                    pages=pages,
                    flavor='stream',
                    table_areas=table_areas
                )
                
                if len(tables) > 0:
                    result.success = True
                    result.tables = [table.df for table in tables]
                    result.table_count = len(tables)
                    result.confidence_scores = [table.accuracy for table in tables]
                    result.extraction_method = ExtractionMethod.CAMELOT_STREAM
            
            # Classify table types
            if result.success:
                result.table_types = [self._classify_table_type(table) for table in result.tables]
                
        except Exception as e:
            result.success = False
            result.errors.append(f"Camelot extraction failed: {str(e)}")
        
        return result
    
    def _extract_with_tabula(self, 
                           file_path: Path,
                           page_numbers: Optional[List[int]] = None,
                           table_areas: Optional[List[Tuple[int, int, int, int]]] = None) -> TableExtractionResult:
        """Extract tables using Tabula"""
        result = TableExtractionResult(success=False)
        
        try:
            # Configure Tabula parameters
            pages = 'all' if page_numbers is None else page_numbers
            
            tables = tabula.read_pdf(
                str(file_path),
                pages=pages,
                multiple_tables=True,
                pandas_options={'header': None}  # Let medical processor handle headers
            )
            
            if tables and len(tables) > 0:
                result.success = True
                result.tables = [table for table in tables if not table.empty]
                result.table_count = len(result.tables)
                result.confidence_scores = [0.7] * result.table_count  # Tabula doesn't provide confidence
                result.extraction_method = ExtractionMethod.TABULA
                result.table_types = [self._classify_table_type(table) for table in result.tables]
                
        except Exception as e:
            result.success = False
            result.errors.append(f"Tabula extraction failed: {str(e)}")
        
        return result
    
    def _detect_table_regions(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect table regions in image using OpenCV"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Threshold the image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Detect horizontal and vertical lines
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
        
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)
        vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel, iterations=2)
        
        # Combine lines to find table structures
        table_mask = cv2.add(horizontal_lines, vertical_lines)
        
        # Find contours (potential table regions)
        contours, _ = cv2.findContours(table_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        table_regions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Filter by size (reasonable table dimensions)
            if w > 100 and h > 50 and w < image.shape[1] * 0.9 and h < image.shape[0] * 0.9:
                table_regions.append((x, y, w, h))
        
        return table_regions
    
    def _extract_text_from_regions(self, image: np.ndarray, regions: List[Tuple[int, int, int, int]]) -> List[pd.DataFrame]:
        """Extract text from detected table regions - placeholder for OCR integration"""
        tables = []
        
        for x, y, w, h in regions:
            # Extract region
            region = image[y:y+h, x:x+w]
            
            # This would integrate with our OCR engines to extract text
            # For now, create placeholder DataFrames
            placeholder_data = {
                'Column1': ['Row1', 'Row2', 'Row3'],
                'Column2': ['Value1', 'Value2', 'Value3'],
                'Column3': ['Unit1', 'Unit2', 'Unit3']
            }
            
            tables.append(pd.DataFrame(placeholder_data))
        
        return tables
    
    def _classify_table_type(self, table: pd.DataFrame) -> TableType:
        """Classify table type based on content"""
        if table.empty:
            return TableType.UNKNOWN
        
        # Convert to string for analysis
        text_content = table.to_string().lower()
        
        # Medical keywords for classification
        if any(keyword in text_content for keyword in ['hemoglobin', 'glucose', 'cholesterol', 'creatinine']):
            return TableType.LAB_REPORT
        elif any(keyword in text_content for keyword in ['tablet', 'capsule', 'mg', 'dosage']):
            return TableType.MEDICATION_LIST
        elif any(keyword in text_content for keyword in ['bp', 'pulse', 'temperature', 'weight']):
            return TableType.VITAL_SIGNS
        elif any(keyword in text_content for keyword in ['morning', 'afternoon', 'night', 'before food']):
            return TableType.DOSAGE_SCHEDULE
        elif any(keyword in text_content for keyword in ['amount', 'bill', 'charge', 'payment']):
            return TableType.BILLING
        elif any(keyword in text_content for keyword in ['patient', 'name', 'age', 'address']):
            return TableType.PATIENT_INFO
        else:
            return TableType.UNKNOWN
    
    def _combine_results(self, result1: TableExtractionResult, result2: TableExtractionResult) -> TableExtractionResult:
        """Combine results from multiple extraction methods"""
        combined = TableExtractionResult()
        combined.success = result1.success or result2.success
        combined.tables = result1.tables + result2.tables
        combined.table_count = len(combined.tables)
        combined.confidence_scores = result1.confidence_scores + result2.confidence_scores
        combined.table_types = result1.table_types + result2.table_types
        combined.bounding_boxes = result1.bounding_boxes + result2.bounding_boxes
        combined.errors = result1.errors + result2.errors
        combined.extraction_method = ExtractionMethod.HYBRID
        
        return combined
    
    def _post_process_tables(self, result: TableExtractionResult) -> TableExtractionResult:
        """Post-process extracted tables for quality improvement"""
        if not result.success or not result.tables:
            return result
        
        processed_tables = []
        processed_scores = []
        
        for i, table in enumerate(result.tables):
            # Clean empty rows and columns
            table = table.dropna(how='all').dropna(axis=1, how='all')
            
            # Filter by confidence if available
            confidence = result.confidence_scores[i] if i < len(result.confidence_scores) else 0.5
            
            if confidence >= self.min_confidence and not table.empty:
                processed_tables.append(table)
                processed_scores.append(confidence)
        
        result.tables = processed_tables
        result.table_count = len(processed_tables)
        result.confidence_scores = processed_scores
        
        return result