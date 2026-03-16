"""
Geometry Analysis Component
Analyzes document orientation, skew, and geometric corrections needed
"""

import cv2
import numpy as np
from typing import Optional, Tuple
from .base_analyzer import BaseAnalyzer
from ...profile_models import GeometryProfile


class GeometryAnalyzer(BaseAnalyzer):
    """Analyzes document geometry and orientation"""
    
    def analyze(self, image_path: str, image: Optional[np.ndarray] = None) -> GeometryProfile:
        """Analyze document geometry and orientation"""
        self.start_timing()
        
        if image is None:
            image = self.load_image(image_path)
            
        gray = self.convert_to_grayscale(image)
        
        # Detect skew angle
        skew_angle = self._detect_skew_angle(gray)
        
        # Determine rotation and orientation
        orientation_angle = self._detect_orientation(gray)
        is_rotated = abs(orientation_angle) > 1.0  # More than 1 degree
        
        # Check if deskewing is needed
        needs_deskewing = abs(skew_angle) > 0.5  # More than 0.5 degrees
        
        # Check if perspective correction is needed
        perspective_correction_needed = self._needs_perspective_correction(gray)
        
        # Calculate rotation confidence
        rotation_confidence = self._calculate_rotation_confidence(gray, orientation_angle)
        
        # Estimate page margins
        page_margins = self._estimate_page_margins(gray)
        
        return GeometryProfile(
            orientation_angle=orientation_angle,
            is_rotated=is_rotated,
            needs_deskewing=needs_deskewing,
            perspective_correction_needed=perspective_correction_needed,
            rotation_confidence=rotation_confidence,
            skew_angle=skew_angle,
            page_margins=page_margins,
            analysis_time=self.get_analysis_time()
        )
    
    def _detect_skew_angle(self, gray: np.ndarray) -> float:
        """Detect document skew angle using projection profile method"""
        # Binarize the image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Try projection profile method first
        skew_angle = self._projection_profile_skew(binary)
        
        # If projection profile fails, try Hough line method
        if abs(skew_angle) < 0.1:
            skew_angle = self._hough_line_skew(binary)
        
        # Clamp angle to reasonable range
        return np.clip(skew_angle, -45, 45)
    
    def _projection_profile_skew(self, binary: np.ndarray) -> float:
        """Detect skew using horizontal projection profile"""
        height, width = binary.shape
        
        # Test angles from -10 to +10 degrees
        angles = np.arange(-10, 11, 0.5)
        max_variance = 0
        best_angle = 0
        
        for angle in angles:
            # Rotate image
            center = (width // 2, height // 2)
            rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(binary, rotation_matrix, (width, height))
            
            # Calculate horizontal projection
            h_projection = np.sum(rotated, axis=1)
            
            # Calculate variance of projection
            variance = np.var(h_projection)
            
            if variance > max_variance:
                max_variance = variance
                best_angle = angle
        
        return -best_angle  # Negative for correction angle
    
    def _hough_line_skew(self, binary: np.ndarray) -> float:
        """Detect skew using Hough line transform"""
        # Detect edges
        edges = cv2.Canny(binary, 50, 150, apertureSize=3)
        
        # Detect lines
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=100)
        
        if lines is None or len(lines) == 0:
            return 0.0
        
        # Analyze line angles
        angles = []
        for line in lines:
            rho, theta = line[0]
            angle = (theta * 180 / np.pi) - 90
            
            # Consider only near-horizontal lines
            if abs(angle) < 45:
                angles.append(angle)
        
        if not angles:
            return 0.0
        
        # Return median angle
        return np.median(angles)
    
    def _detect_orientation(self, gray: np.ndarray) -> float:
        """Detect document orientation (0, 90, 180, 270 degrees)"""
        # This is a simplified approach
        # In production, you might use ML-based orientation detection
        
        height, width = gray.shape
        
        # Analyze text direction using morphological operations
        # Horizontal lines (normal orientation)
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 15))
        
        # Binarize
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Detect horizontal and vertical structures
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        vertical_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
        
        h_pixels = np.sum(horizontal_lines)
        v_pixels = np.sum(vertical_lines)
        
        # Analyze aspect ratio and text structure
        aspect_ratio = width / height
        
        # Simple heuristic: if more vertical lines than horizontal, might be rotated
        if v_pixels > h_pixels * 1.5 and aspect_ratio > 1.2:
            return 90.0  # Likely rotated 90 degrees
        elif aspect_ratio < 0.8:
            return 0.0   # Portrait orientation
        else:
            return 0.0   # Landscape orientation, assume correct
    
    def _needs_perspective_correction(self, gray: np.ndarray) -> bool:
        """Check if perspective correction is needed"""
        # Detect document edges/corners
        edges = cv2.Canny(gray, 50, 150)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return False
        
        # Find largest contour (presumably the document)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Approximate contour to polygon
        epsilon = 0.02 * cv2.arcLength(largest_contour, True)
        approx = cv2.approxPolyDP(largest_contour, epsilon, True)
        
        # If we have 4 corners, check if it's a proper rectangle
        if len(approx) == 4:
            # Calculate angles between sides
            corners = approx.reshape(-1, 2)
            angles = []
            
            for i in range(4):
                p1 = corners[i]
                p2 = corners[(i + 1) % 4]
                p3 = corners[(i + 2) % 4]
                
                # Calculate angle
                v1 = p1 - p2
                v2 = p3 - p2
                
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
                angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
                angles.append(angle)
            
            # Check if angles deviate significantly from 90 degrees
            angle_deviation = np.mean([abs(angle - 90) for angle in angles])
            
            return angle_deviation > 10  # More than 10 degrees deviation
        
        return False
    
    def _calculate_rotation_confidence(self, gray: np.ndarray, orientation_angle: float) -> float:
        """Calculate confidence in rotation detection"""
        # This is a simplified implementation
        # In production, you'd analyze multiple features
        
        # Binarize
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Analyze text line consistency
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 1))
        horizontal_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        
        # Calculate line consistency
        line_pixels = np.sum(horizontal_lines)
        total_text_pixels = np.sum(binary)
        
        if total_text_pixels == 0:
            return 0.5
        
        consistency_ratio = line_pixels / total_text_pixels
        
        # Higher consistency = higher confidence
        confidence = min(consistency_ratio * 2, 1.0)
        
        return confidence
    
    def _estimate_page_margins(self, gray: np.ndarray) -> Tuple[int, int, int, int]:
        """Estimate page margins (top, right, bottom, left)"""
        height, width = gray.shape
        
        # Binarize
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find content boundaries
        # Top margin
        top_margin = 0
        for i in range(height):
            if np.sum(binary[i, :]) > width * 0.05:  # 5% of width has content
                top_margin = i
                break
        
        # Bottom margin
        bottom_margin = 0
        for i in range(height - 1, -1, -1):
            if np.sum(binary[i, :]) > width * 0.05:
                bottom_margin = height - 1 - i
                break
        
        # Left margin
        left_margin = 0
        for i in range(width):
            if np.sum(binary[:, i]) > height * 0.05:  # 5% of height has content
                left_margin = i
                break
        
        # Right margin
        right_margin = 0
        for i in range(width - 1, -1, -1):
            if np.sum(binary[:, i]) > height * 0.05:
                right_margin = width - 1 - i
                break
        
        return (top_margin, right_margin, bottom_margin, left_margin)