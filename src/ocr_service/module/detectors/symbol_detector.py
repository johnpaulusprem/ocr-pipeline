#!/usr/bin/env python3
"""
Conservative Symbol Detector for Medical Documents
Handles tick marks, checkboxes, and other medical form symbols
"""

import cv2
import numpy as np
from typing import List, Tuple

class ConservativeSymbolDetector:
    """Conservative symbol detection with higher thresholds"""
    
    def __init__(self):
        self.min_symbol_area = 20  # Increased from smaller values
        self.max_symbol_area = 200  # More restrictive
        self.circularity_threshold = 0.6  # More strict
        self.aspect_ratio_tolerance = 0.3  # More strict
    
    def detect_tick_marks(self, image: np.ndarray) -> List[Tuple[int, int]]:
        """Detect actual tick marks (not noise)"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Find contours
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        tick_marks = []
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # Filter by area
            if area < self.min_symbol_area or area > self.max_symbol_area:
                continue
            
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = w / h if h > 0 else 0
            
            # Look for tick-like shapes (roughly square or slightly rectangular)
            if 0.3 < aspect_ratio < 3.0:
                # Check if it's likely a tick mark by examining the area
                if area > 30:  # Must be substantial enough to be a real tick
                    tick_marks.append((x + w//2, y + h//2))
        
        # Remove duplicates that are too close together
        filtered_ticks = []
        for tick in tick_marks:
            is_duplicate = False
            for existing in filtered_ticks:
                distance = np.sqrt((tick[0] - existing[0])**2 + (tick[1] - existing[1])**2)
                if distance < 15:  # Too close to existing tick
                    is_duplicate = True
                    break
            if not is_duplicate:
                filtered_ticks.append(tick)
        
        return filtered_ticks[:50]  # Limit to reasonable number

    def detect_checkboxes(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect checkbox-like rectangles"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        
        # Find rectangular contours
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        checkboxes = []
        for contour in contours:
            # Approximate the contour
            epsilon = 0.02 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            
            # Look for rectangles (4 sides)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(contour)
                area = cv2.contourArea(contour)
                
                # Filter for checkbox-like properties
                if (40 < area < 300 and  # Reasonable size
                    0.7 < w/h < 1.3):    # Roughly square
                    checkboxes.append((x, y, w, h))
        
        return checkboxes[:20]  # Limit to reasonable number

    def detect_all_symbols(self, image: np.ndarray) -> dict:
        """Detect all types of symbols in the image"""
        tick_marks = self.detect_tick_marks(image)
        checkboxes = self.detect_checkboxes(image)
        
        return {
            'tick_marks': tick_marks,
            'checkboxes': checkboxes,
            'total': len(tick_marks) + len(checkboxes)
        }