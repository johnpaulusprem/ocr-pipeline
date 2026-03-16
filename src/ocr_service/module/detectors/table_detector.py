"""
Table Detection Module for Healthcare OCR
Provides advanced table detection using line removal and connected components
analysis for medical documents with complex table structures.
"""

import logging
from typing import Union, Optional, Tuple, Dict, Any, List
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from PIL import Image
import cv2
from enum import Enum
import time

from ...core.exceptions import ImageProcessingError, ValidationError
from ...core.types import ProcessingResult

# Configure logging
logger = logging.getLogger(__name__)

class TableType(Enum):
    DATA_TABLE = "data_table"
    FORM_TABLE = "form_table"
    SIMPLE_TABLE = "simple_table"
    COMPLEX_TABLE = "complex_table"
    NESTED_TABLE = "nested_table"
    BORDERLESS_TABLE = "borderless_table"
    LAB_RESULTS = "lab_results"
    MEDICATION_LIST = "medication_list"
    UNKNOWN = "unknown"

class CellType(Enum):
    HEADER = "header"
    DATA = "data"
    EMPTY = "empty"
    MERGED = "merged"
    PARTIAL = "partial"

@dataclass
class TableCell:
    """Represents a single table cell"""
    row: int
    column: int
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    cell_type: CellType
    content_density: float
    text_lines: int
    has_borders: bool
    merge_span: Tuple[int, int]  # row_span, col_span
    confidence: float
    properties: Dict[str, Any]

@dataclass
class DetectedTable:
    """Represents a detected table structure"""
    table_id: int
    table_type: TableType
    bounding_box: Tuple[int, int, int, int]
    rows: int
    columns: int
    cells: List[TableCell]
    has_headers: bool
    has_borders: bool
    border_style: str  # 'full', 'partial', 'grid', 'none'
    confidence: float
    structure_confidence: float
    properties: Dict[str, Any]

@dataclass
class TableDetectionResult:
    """Results of table detection analysis"""
    tables: List[DetectedTable]
    table_regions: List[Tuple[int, int, int, int]]  # Bounding boxes of all table areas
    processing_time: float
    detection_confidence: float
    analysis_details: Dict[str, Any]

class TableDetector:
    """
    Advanced table detection processor for healthcare documents.
    Uses line removal and connected components analysis to identify table structures.
    """

    def __init__(self):
        """Initialize the table detector"""
        self.logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        
        # Detection parameters
        self.detection_params = {
            'min_table_area': 2000,
            'min_cell_area': 50,
            'line_thickness_threshold': 3,
            'cell_merge_threshold': 0.7,
            'border_detection_threshold': 0.8,
            'min_rows': 2,
            'min_columns': 2,
            'max_cell_aspect_ratio': 10.0,
        }
        
        # Morphological kernels for line detection
        self.line_kernels = {
            'horizontal_thin': cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)),
            'horizontal_thick': cv2.getStructuringElement(cv2.MORPH_RECT, (40, 3)),
            'vertical_thin': cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25)),
            'vertical_thick': cv2.getStructuringElement(cv2.MORPH_RECT, (3, 40)),
        }

    def detect_tables(self, image: Union[np.ndarray, Image.Image]) -> TableDetectionResult:
        """
        Detect tables in the document image
        
        Args:
            image: Input document image
            
        Returns:
            TableDetectionResult: Comprehensive table detection results
            
        Raises:
            ImageProcessingError: If table detection fails
        """
        try:
            start_time = time.time()
            
            # Convert to numpy array if needed
            if isinstance(image, Image.Image):
                image_array = np.array(image)
            else:
                image_array = image.copy()
                
            # Convert to grayscale for analysis
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array.copy()
            
            # Preprocess image for table detection
            binary = self._preprocess_for_table_detection(gray)
            
            # Detect table lines (horizontal and vertical)
            horizontal_lines, vertical_lines = self._detect_table_lines(binary)
            
            # Find table regions using line intersections
            table_regions = self._find_table_regions(horizontal_lines, vertical_lines, gray.shape)
            
            # Analyze each table region
            detected_tables = []
            for i, region in enumerate(table_regions):
                table = self._analyze_table_structure(region, gray, binary, i)
                if table and self._validate_table_structure(table):
                    detected_tables.append(table)
            
            # Calculate overall detection confidence
            detection_confidence = self._calculate_detection_confidence(detected_tables, gray.shape)
            
            processing_time = time.time() - start_time
            
            # Create analysis details
            analysis_details = {
                'total_table_regions': len(table_regions),
                'valid_tables': len(detected_tables),
                'table_types': [t.table_type.value for t in detected_tables],
                'average_table_confidence': np.mean([t.confidence for t in detected_tables]) if detected_tables else 0.0,
                'line_detection_success': len(horizontal_lines) > 0 or len(vertical_lines) > 0,
            }
            
            result = TableDetectionResult(
                tables=detected_tables,
                table_regions=[t.bounding_box for t in detected_tables],
                processing_time=processing_time,
                detection_confidence=detection_confidence,
                analysis_details=analysis_details
            )
            
            self.logger.info(f"Table detection completed: {len(detected_tables)} tables found, "
                           f"confidence={detection_confidence:.3f}")
            
            return result
            
        except Exception as e:
            raise ImageProcessingError(f"Table detection failed: {str(e)}")

    def _preprocess_for_table_detection(self, gray: np.ndarray) -> np.ndarray:
        """Preprocess image for optimal table line detection"""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        
        # Adaptive threshold to handle varying lighting
        binary = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
        )
        
        # Remove small noise components
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        return cleaned

    def _detect_table_lines(self, binary: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Detect horizontal and vertical lines that form table structure"""
        # Detect horizontal lines
        horizontal_lines = self._detect_horizontal_lines(binary)
        
        # Detect vertical lines
        vertical_lines = self._detect_vertical_lines(binary)
        
        return horizontal_lines, vertical_lines

    def _detect_horizontal_lines(self, binary: np.ndarray) -> np.ndarray:
        """Detect horizontal lines using morphological operations"""
        # Try different kernel sizes to catch various line thicknesses
        horizontal_lines = np.zeros_like(binary)
        
        for kernel_name, kernel in [('horizontal_thin', self.line_kernels['horizontal_thin']),
                                   ('horizontal_thick', self.line_kernels['horizontal_thick'])]:
            # Morphological opening to extract horizontal lines
            lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            
            # Filter lines by length (remove short segments)
            contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                # Keep lines that are long enough and thin enough
                if w > binary.shape[1] * 0.1 and h <= 5:  # At least 10% of image width
                    cv2.drawContours(horizontal_lines, [contour], -1, 255, -1)
        
        return horizontal_lines

    def _detect_vertical_lines(self, binary: np.ndarray) -> np.ndarray:
        """Detect vertical lines using morphological operations"""
        # Try different kernel sizes to catch various line thicknesses
        vertical_lines = np.zeros_like(binary)
        
        for kernel_name, kernel in [('vertical_thin', self.line_kernels['vertical_thin']),
                                   ('vertical_thick', self.line_kernels['vertical_thick'])]:
            # Morphological opening to extract vertical lines
            lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
            
            # Filter lines by length
            contours, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                # Keep lines that are long enough and thin enough
                if h > binary.shape[0] * 0.1 and w <= 5:  # At least 10% of image height
                    cv2.drawContours(vertical_lines, [contour], -1, 255, -1)
        
        return vertical_lines

    def _find_table_regions(self, horizontal_lines: np.ndarray, vertical_lines: np.ndarray, 
                          image_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
        """Find table regions by analyzing line intersections"""
        # Combine horizontal and vertical lines
        combined_lines = cv2.bitwise_or(horizontal_lines, vertical_lines)
        
        if np.sum(combined_lines) == 0:
            # No lines detected - try alternative approach
            return self._find_borderless_table_regions(image_shape)
        
        # Find connected components of the line structure
        contours, _ = cv2.findContours(combined_lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        table_regions = []
        min_area = self.detection_params['min_table_area']
        
        for contour in contours:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            
            # Filter by minimum area
            if area < min_area:
                continue
            
            # Check aspect ratio (tables shouldn't be extremely narrow)
            aspect_ratio = max(w, h) / min(w, h)
            if aspect_ratio > 20:
                continue
            
            table_regions.append((x, y, w, h))
        
        # Remove overlapping regions (keep larger ones)
        table_regions = self._remove_overlapping_regions(table_regions)
        
        return table_regions

    def _find_borderless_table_regions(self, image_shape: Tuple[int, int]) -> List[Tuple[int, int, int, int]]:
        """Find table regions without clear borders using text alignment analysis"""
        # This would be implemented for borderless tables
        # For now, return empty list
        return []

    def _analyze_table_structure(self, region: Tuple[int, int, int, int], 
                               gray: np.ndarray, binary: np.ndarray, 
                               table_id: int) -> Optional[DetectedTable]:
        """Analyze the structure of a detected table region"""
        x, y, w, h = region
        
        # Extract table region
        table_roi_gray = gray[y:y+h, x:x+w]
        table_roi_binary = binary[y:y+h, x:x+w]
        
        # Detect grid structure within the table
        grid_structure = self._detect_grid_structure(table_roi_binary)
        
        if not grid_structure:
            return None
        
        rows, columns, cell_boundaries = grid_structure
        
        # Analyze individual cells
        cells = self._analyze_table_cells(table_roi_gray, table_roi_binary, 
                                        cell_boundaries, x, y)
        
        # Classify table type
        table_type = self._classify_table_type(cells, table_roi_gray)
        
        # Detect borders and structure properties
        has_borders, border_style = self._analyze_border_structure(table_roi_binary)
        has_headers = self._detect_table_headers(cells)
        
        # Calculate confidence scores
        confidence = self._calculate_table_confidence(cells, has_borders, rows, columns)
        structure_confidence = self._calculate_structure_confidence(cells, grid_structure)
        
        # Extract additional properties
        properties = self._extract_table_properties(cells, table_roi_gray, table_type)
        
        detected_table = DetectedTable(
            table_id=table_id,
            table_type=table_type,
            bounding_box=region,
            rows=rows,
            columns=columns,
            cells=cells,
            has_headers=has_headers,
            has_borders=has_borders,
            border_style=border_style,
            confidence=confidence,
            structure_confidence=structure_confidence,
            properties=properties
        )
        
        return detected_table

    def _detect_grid_structure(self, table_binary: np.ndarray) -> Optional[Tuple[int, int, List[List[Tuple[int, int, int, int]]]]]:
        """Detect the grid structure within a table region"""
        h, w = table_binary.shape
        
        # Project pixels to detect row and column separators
        horizontal_projection = np.sum(table_binary, axis=1)
        vertical_projection = np.sum(table_binary, axis=0)
        
        # Find row separators (high horizontal projection values)
        row_separators = self._find_separators(horizontal_projection, min_gap=h*0.02)
        
        # Find column separators (high vertical projection values)
        col_separators = self._find_separators(vertical_projection, min_gap=w*0.02)
        
        # Validate minimum structure
        if len(row_separators) < self.detection_params['min_rows'] + 1:
            return None
        if len(col_separators) < self.detection_params['min_columns'] + 1:
            return None
        
        rows = len(row_separators) - 1
        columns = len(col_separators) - 1
        
        # Create cell boundaries
        cell_boundaries = []
        for i in range(rows):
            row_cells = []
            for j in range(columns):
                cell_x = col_separators[j]
                cell_y = row_separators[i]
                cell_w = col_separators[j+1] - col_separators[j]
                cell_h = row_separators[i+1] - row_separators[i]
                row_cells.append((cell_x, cell_y, cell_w, cell_h))
            cell_boundaries.append(row_cells)
        
        return rows, columns, cell_boundaries

    def _find_separators(self, projection: np.ndarray, min_gap: float) -> List[int]:
        """Find separators in projection data"""
        # Smooth the projection
        kernel_size = max(3, int(len(projection) * 0.01))
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        smoothed = cv2.GaussianBlur(projection.astype(np.float32), (1, kernel_size), 0).flatten()
        
        # Find peaks (potential separators)
        threshold = np.mean(smoothed) + np.std(smoothed) * 0.5
        
        separators = [0]  # Always include boundaries
        in_peak = False
        peak_start = 0
        
        for i, value in enumerate(smoothed):
            if value > threshold and not in_peak:
                in_peak = True
                peak_start = i
            elif value <= threshold and in_peak:
                in_peak = False
                peak_center = (peak_start + i) // 2
                # Ensure minimum gap between separators
                if not separators or peak_center - separators[-1] >= min_gap:
                    separators.append(peak_center)
        
        separators.append(len(projection) - 1)  # Always include boundaries
        
        return sorted(list(set(separators)))  # Remove duplicates and sort

    def _analyze_table_cells(self, table_gray: np.ndarray, table_binary: np.ndarray,
                           cell_boundaries: List[List[Tuple[int, int, int, int]]],
                           table_x: int, table_y: int) -> List[TableCell]:
        """Analyze individual cells within the table"""
        cells = []
        
        for row_idx, row_cells in enumerate(cell_boundaries):
            for col_idx, (cell_x, cell_y, cell_w, cell_h) in enumerate(row_cells):
                # Extract cell region
                cell_gray = table_gray[cell_y:cell_y+cell_h, cell_x:cell_x+cell_w]
                cell_binary = table_binary[cell_y:cell_y+cell_h, cell_x:cell_x+cell_w]
                
                # Skip very small cells
                if cell_w * cell_h < self.detection_params['min_cell_area']:
                    continue
                
                # Analyze cell content
                content_density = self._calculate_cell_content_density(cell_binary)
                text_lines = self._estimate_cell_text_lines(cell_gray)
                has_borders = self._detect_cell_borders(cell_binary)
                
                # Classify cell type
                cell_type = self._classify_cell_type(cell_gray, content_density, 
                                                  row_idx, col_idx, text_lines)
                
                # Detect merged cells
                merge_span = self._detect_cell_merge(cell_boundaries, row_idx, col_idx)
                
                # Calculate cell confidence
                confidence = self._calculate_cell_confidence(content_density, has_borders, 
                                                          cell_w, cell_h, text_lines)
                
                # Additional properties
                properties = {
                    'aspect_ratio': cell_w / max(cell_h, 1),
                    'normalized_area': (cell_w * cell_h) / (table_gray.shape[0] * table_gray.shape[1]),
                    'border_completeness': self._calculate_border_completeness(cell_binary) if has_borders else 0.0,
                }
                
                cell = TableCell(
                    row=row_idx,
                    column=col_idx,
                    bounding_box=(table_x + cell_x, table_y + cell_y, cell_w, cell_h),
                    cell_type=cell_type,
                    content_density=content_density,
                    text_lines=text_lines,
                    has_borders=has_borders,
                    merge_span=merge_span,
                    confidence=confidence,
                    properties=properties
                )
                
                cells.append(cell)
        
        return cells

    def _classify_table_type(self, cells: List[TableCell], table_gray: np.ndarray) -> TableType:
        """Classify the type of table based on its characteristics"""
        if not cells:
            return TableType.UNKNOWN
        
        # Analyze cell characteristics
        header_cells = [c for c in cells if c.cell_type == CellType.HEADER]
        data_cells = [c for c in cells if c.cell_type == CellType.DATA]
        empty_cells = [c for c in cells if c.cell_type == CellType.EMPTY]
        
        header_ratio = len(header_cells) / len(cells)
        empty_ratio = len(empty_cells) / len(cells)
        
        # Analyze table dimensions
        max_rows = max(c.row for c in cells) + 1 if cells else 0
        max_cols = max(c.column for c in cells) + 1 if cells else 0
        
        # Analyze content patterns
        avg_content_density = np.mean([c.content_density for c in cells])
        avg_text_lines = np.mean([c.text_lines for c in cells])
        
        # Classification logic
        if header_ratio > 0.3 and max_rows > 5 and max_cols > 3:
            return TableType.DATA_TABLE
        elif empty_ratio > 0.4 and max_cols <= 3:
            return TableType.FORM_TABLE
        elif max_rows <= 3 or max_cols <= 3:
            return TableType.SIMPLE_TABLE
        elif max_rows > 10 or max_cols > 8:
            return TableType.COMPLEX_TABLE
        elif avg_content_density < 0.1:
            return TableType.BORDERLESS_TABLE
        else:
            # Try to identify medical-specific table types
            if self._is_lab_results_table(cells, table_gray):
                return TableType.LAB_RESULTS
            elif self._is_medication_table(cells, table_gray):
                return TableType.MEDICATION_LIST
            else:
                return TableType.DATA_TABLE

    def _analyze_border_structure(self, table_binary: np.ndarray) -> Tuple[bool, str]:
        """Analyze border structure of the table"""
        h, w = table_binary.shape
        
        # Check border completeness by examining edges
        top_border = np.sum(table_binary[:3, :]) / (3 * w)
        bottom_border = np.sum(table_binary[-3:, :]) / (3 * w)
        left_border = np.sum(table_binary[:, :3]) / (h * 3)
        right_border = np.sum(table_binary[:, -3:]) / (h * 3)
        
        border_threshold = 0.3  # 30% of pixels should be dark for a border
        
        borders = {
            'top': top_border > border_threshold,
            'bottom': bottom_border > border_threshold,
            'left': left_border > border_threshold,
            'right': right_border > border_threshold
        }
        
        border_count = sum(borders.values())
        has_borders = border_count >= 2  # At least 2 borders
        
        # Determine border style
        if border_count == 4:
            border_style = 'full'
        elif border_count >= 2:
            border_style = 'partial'
        elif np.sum(table_binary) > h * w * 0.1:  # Significant internal structure
            border_style = 'grid'
        else:
            border_style = 'none'
        
        return has_borders, border_style

    def _detect_table_headers(self, cells: List[TableCell]) -> bool:
        """Detect if table has header rows or columns"""
        if not cells:
            return False
        
        # Check first row for header characteristics
        first_row_cells = [c for c in cells if c.row == 0]
        
        if first_row_cells:
            # Headers typically have higher content density or different formatting
            first_row_density = np.mean([c.content_density for c in first_row_cells])
            other_cells = [c for c in cells if c.row > 0]
            
            if other_cells:
                other_density = np.mean([c.content_density for c in other_cells])
                # If first row has notably different density, it's likely headers
                if abs(first_row_density - other_density) > 0.2:
                    return True
        
        # Check for header cells identified during classification
        header_cells = [c for c in cells if c.cell_type == CellType.HEADER]
        return len(header_cells) > 0

    def _calculate_cell_content_density(self, cell_binary: np.ndarray) -> float:
        """Calculate content density within a cell"""
        if cell_binary.size == 0:
            return 0.0
        return np.sum(cell_binary > 0) / cell_binary.size

    def _estimate_cell_text_lines(self, cell_gray: np.ndarray) -> int:
        """Estimate number of text lines in a cell"""
        if cell_gray.size == 0:
            return 0
        
        h, w = cell_gray.shape
        
        # Horizontal projection to detect text lines
        projection = np.sum(cell_gray < 128, axis=1)  # Count dark pixels
        
        # Find peaks (text lines)
        if h <= 5:  # Very small cell
            return 1 if np.sum(projection) > w * 0.3 else 0
        
        # Smooth projection
        kernel_size = max(3, h // 10)
        if kernel_size % 2 == 0:
            kernel_size += 1
        
        smoothed = cv2.GaussianBlur(projection.astype(np.float32), (1, kernel_size), 0).flatten()
        
        # Count peaks
        threshold = np.mean(smoothed) * 0.5
        lines = 0
        in_line = False
        
        for value in smoothed:
            if value > threshold and not in_line:
                lines += 1
                in_line = True
            elif value <= threshold:
                in_line = False
        
        return max(0, lines)

    def _detect_cell_borders(self, cell_binary: np.ndarray) -> bool:
        """Detect if a cell has visible borders"""
        if cell_binary.size == 0:
            return False
        
        h, w = cell_binary.shape
        
        # Check all four edges
        edge_thickness = max(1, min(h, w) // 20)  # Adaptive edge thickness
        
        top_edge = np.sum(cell_binary[:edge_thickness, :])
        bottom_edge = np.sum(cell_binary[-edge_thickness:, :])
        left_edge = np.sum(cell_binary[:, :edge_thickness])
        right_edge = np.sum(cell_binary[:, -edge_thickness:])
        
        # Normalize by edge area
        top_ratio = top_edge / (edge_thickness * w)
        bottom_ratio = bottom_edge / (edge_thickness * w)
        left_ratio = left_edge / (h * edge_thickness)
        right_ratio = right_edge / (h * edge_thickness)
        
        # Cell has borders if at least 2 edges have significant content
        border_threshold = 0.3
        border_count = sum([
            top_ratio > border_threshold,
            bottom_ratio > border_threshold,
            left_ratio > border_threshold,
            right_ratio > border_threshold
        ])
        
        return border_count >= 2

    def _classify_cell_type(self, cell_gray: np.ndarray, content_density: float,
                          row: int, col: int, text_lines: int) -> CellType:
        """Classify the type of a table cell"""
        # Empty cell
        if content_density < 0.05 or text_lines == 0:
            return CellType.EMPTY
        
        # Header cells are typically in first row/column and may have different formatting
        if row == 0 or col == 0:
            # Check if this cell has different characteristics from data cells
            if content_density > 0.3 or text_lines == 1:
                return CellType.HEADER
        
        # Data cells have moderate content
        if content_density > 0.1 and text_lines >= 1:
            return CellType.DATA
        
        # Partial cells (cut off or incomplete)
        if content_density > 0.05:
            return CellType.PARTIAL
        
        return CellType.DATA  # Default

    def _detect_cell_merge(self, cell_boundaries: List[List[Tuple[int, int, int, int]]],
                         row: int, col: int) -> Tuple[int, int]:
        """Detect if a cell spans multiple rows/columns"""
        # This is a simplified implementation
        # In practice, would analyze actual cell boundaries and content
        return (1, 1)  # Default: no merge

    def _calculate_cell_confidence(self, content_density: float, has_borders: bool,
                                 width: int, height: int, text_lines: int) -> float:
        """Calculate confidence score for cell detection"""
        confidence_factors = []
        
        # Content density factor
        if 0.05 <= content_density <= 0.8:
            confidence_factors.append(0.9)
        else:
            confidence_factors.append(0.5)
        
        # Border factor
        confidence_factors.append(0.8 if has_borders else 0.6)
        
        # Size factor
        area = width * height
        if 50 <= area <= 10000:  # Reasonable cell size
            confidence_factors.append(0.9)
        else:
            confidence_factors.append(0.4)
        
        # Text lines factor
        if text_lines > 0:
            confidence_factors.append(0.8)
        else:
            confidence_factors.append(0.3)
        
        return np.mean(confidence_factors)

    def _calculate_border_completeness(self, cell_binary: np.ndarray) -> float:
        """Calculate how complete the cell borders are"""
        if cell_binary.size == 0:
            return 0.0
        
        h, w = cell_binary.shape
        edge_thickness = 1
        
        # Check each edge
        edges = [
            cell_binary[0, :],  # top
            cell_binary[-1, :],  # bottom
            cell_binary[:, 0],  # left
            cell_binary[:, -1]  # right
        ]
        
        edge_completeness = []
        for edge in edges:
            if len(edge) > 0:
                completeness = np.sum(edge > 0) / len(edge)
                edge_completeness.append(completeness)
        
        return np.mean(edge_completeness) if edge_completeness else 0.0

    def _is_lab_results_table(self, cells: List[TableCell], table_gray: np.ndarray) -> bool:
        """Detect if table contains lab results based on content patterns"""
        # This would analyze text content for lab-specific patterns
        # For now, use structural heuristics
        
        if not cells:
            return False
        
        max_cols = max(c.column for c in cells) + 1
        max_rows = max(c.row for c in cells) + 1
        
        # Lab results typically have 3-5 columns (test, value, range, units, etc.)
        if 3 <= max_cols <= 6 and max_rows > 3:
            # Check if has header row
            header_cells = [c for c in cells if c.row == 0 and c.cell_type == CellType.HEADER]
            return len(header_cells) >= max_cols * 0.5
        
        return False

    def _is_medication_table(self, cells: List[TableCell], table_gray: np.ndarray) -> bool:
        """Detect if table contains medication list"""
        # This would analyze text content for medication patterns
        # For now, use structural heuristics
        
        if not cells:
            return False
        
        max_cols = max(c.column for c in cells) + 1
        max_rows = max(c.row for c in cells) + 1
        
        # Medication tables typically have 4-6 columns (drug, dose, frequency, etc.)
        if 4 <= max_cols <= 8 and max_rows > 2:
            return True
        
        return False

    def _calculate_table_confidence(self, cells: List[TableCell], has_borders: bool,
                                  rows: int, columns: int) -> float:
        """Calculate overall table confidence score"""
        if not cells:
            return 0.0
        
        confidence_factors = []
        
        # Cell confidence average
        avg_cell_confidence = np.mean([c.confidence for c in cells])
        confidence_factors.append(avg_cell_confidence)
        
        # Structure factor
        structure_score = min(1.0, (rows * columns) / 20)  # Normalize by reasonable table size
        confidence_factors.append(structure_score)
        
        # Border factor
        confidence_factors.append(0.8 if has_borders else 0.6)
        
        # Content distribution
        content_densities = [c.content_density for c in cells]
        content_variation = np.std(content_densities)
        content_factor = max(0.3, 1.0 - content_variation)  # Less variation = more structured
        confidence_factors.append(content_factor)
        
        return np.mean(confidence_factors)

    def _calculate_structure_confidence(self, cells: List[TableCell], 
                                      grid_structure: Tuple[int, int, Any]) -> float:
        """Calculate confidence in the detected table structure"""
        if not cells:
            return 0.0
        
        rows, columns, cell_boundaries = grid_structure
        
        # Check if actual cells match expected grid
        expected_cells = rows * columns
        actual_cells = len(cells)
        
        cell_match_ratio = min(1.0, actual_cells / expected_cells)
        
        # Check regularity of cell sizes
        cell_areas = [c.bounding_box[2] * c.bounding_box[3] for c in cells]
        if len(cell_areas) > 1:
            area_cv = np.std(cell_areas) / np.mean(cell_areas)  # Coefficient of variation
            regularity_score = max(0.0, 1.0 - area_cv)
        else:
            regularity_score = 0.5
        
        return (cell_match_ratio + regularity_score) / 2

    def _extract_table_properties(self, cells: List[TableCell], table_gray: np.ndarray,
                                table_type: TableType) -> Dict[str, Any]:
        """Extract additional table properties"""
        properties = {}
        
        if cells:
            # Basic statistics
            properties['total_cells'] = len(cells)
            properties['filled_cells'] = len([c for c in cells if c.cell_type != CellType.EMPTY])
            properties['header_cells'] = len([c for c in cells if c.cell_type == CellType.HEADER])
            
            # Content statistics
            properties['avg_content_density'] = np.mean([c.content_density for c in cells])
            properties['avg_text_lines'] = np.mean([c.text_lines for c in cells])
            
            # Size statistics
            cell_areas = [c.bounding_box[2] * c.bounding_box[3] for c in cells]
            properties['avg_cell_area'] = np.mean(cell_areas)
            properties['cell_area_variation'] = np.std(cell_areas) / np.mean(cell_areas)
        
        # Table-type specific properties
        if table_type == TableType.LAB_RESULTS:
            properties['likely_numeric_columns'] = self._identify_numeric_columns(cells)
        elif table_type == TableType.FORM_TABLE:
            properties['form_completion_ratio'] = self._calculate_form_completion(cells)
        
        return properties

    def _identify_numeric_columns(self, cells: List[TableCell]) -> List[int]:
        """Identify columns that likely contain numeric data"""
        # This would analyze actual text content
        # For now, return placeholder
        return []

    def _calculate_form_completion(self, cells: List[TableCell]) -> float:
        """Calculate how much of a form table is filled"""
        if not cells:
            return 0.0
        
        filled_cells = len([c for c in cells if c.content_density > 0.1])
        return filled_cells / len(cells)

    def _validate_table_structure(self, table: DetectedTable) -> bool:
        """Validate that detected table meets minimum requirements"""
        if not table:
            return False
        
        # Check minimum size requirements
        if table.rows < self.detection_params['min_rows']:
            return False
        if table.columns < self.detection_params['min_columns']:
            return False
        
        # Check minimum confidence
        if table.confidence < 0.3:
            return False
        
        # Check cell validity
        valid_cells = len([c for c in table.cells if c.confidence > 0.2])
        if valid_cells < table.rows * table.columns * 0.5:  # At least 50% valid cells
            return False
        
        return True

    def _remove_overlapping_regions(self, regions: List[Tuple[int, int, int, int]]) -> List[Tuple[int, int, int, int]]:
        """Remove overlapping table regions, keeping larger ones"""
        if len(regions) <= 1:
            return regions
        
        # Sort by area (descending)
        regions_with_area = [(r, r[2] * r[3]) for r in regions]
        regions_with_area.sort(key=lambda x: x[1], reverse=True)
        
        filtered_regions = []
        
        for region, area in regions_with_area:
            x1, y1, w1, h1 = region
            
            # Check for overlap with already accepted regions
            overlaps = False
            for accepted_region in filtered_regions:
                x2, y2, w2, h2 = accepted_region
                
                # Calculate intersection
                left = max(x1, x2)
                top = max(y1, y2)
                right = min(x1 + w1, x2 + w2)
                bottom = min(y1 + h1, y2 + h2)
                
                if left < right and top < bottom:
                    intersection_area = (right - left) * (bottom - top)
                    overlap_ratio = intersection_area / min(area, w2 * h2)
                    
                    if overlap_ratio > 0.3:  # 30% overlap threshold
                        overlaps = True
                        break
            
            if not overlaps:
                filtered_regions.append(region)
        
        return filtered_regions

    def _calculate_detection_confidence(self, tables: List[DetectedTable], 
                                      image_shape: Tuple[int, int]) -> float:
        """Calculate overall detection confidence"""
        if not tables:
            return 0.0
        
        # Average table confidence
        avg_table_confidence = np.mean([t.confidence for t in tables])
        
        # Structure consistency
        structure_confidences = [t.structure_confidence for t in tables]
        avg_structure_confidence = np.mean(structure_confidences)
        
        return (avg_table_confidence + avg_structure_confidence) / 2

def detect_document_tables(image_path: Union[str, Path]) -> TableDetectionResult:
    """
    Convenience function to detect tables in a medical document image
    
    Args:
        image_path: Path to the image file
        
    Returns:
        TableDetectionResult: Comprehensive table detection results
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Initialize detector
        detector = TableDetector()
        
        # Detect tables
        result = detector.detect_tables(image)
        
        return result
        
    except Exception as e:
        raise ImageProcessingError(f"Failed to detect tables in medical document: {str(e)}")