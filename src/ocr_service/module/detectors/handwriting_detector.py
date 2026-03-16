"""
Handwriting Detection Module for Healthcare OCR
Provides advanced handwriting region identification for medical documents
including signatures, handwritten notes, and filled forms.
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
from scipy import ndimage
from sklearn.cluster import DBSCAN

from ...core.exceptions import ImageProcessingError, ValidationError
from ...core.types import ProcessingResult

# Configure logging
logger = logging.getLogger(__name__)

class HandwritingType(Enum):
    SIGNATURE = "signature"
    CURSIVE_TEXT = "cursive_text"
    PRINT_TEXT = "print_text"
    NUMBERS = "numbers"
    CHECKMARKS = "checkmarks"
    ANNOTATIONS = "annotations"
    SCRIBBLES = "scribbles"
    UNKNOWN = "unknown"

class HandwritingQuality(Enum):
    EXCELLENT = "excellent"  # Clear, well-formed
    GOOD = "good"           # Readable with some effort
    FAIR = "fair"           # Partially legible
    POOR = "poor"           # Barely legible
    ILLEGIBLE = "illegible" # Cannot be read

class WritingInstrument(Enum):
    BALLPOINT_PEN = "ballpoint_pen"
    FELT_TIP_PEN = "felt_tip_pen"
    PENCIL = "pencil"
    MARKER = "marker"
    FOUNTAIN_PEN = "fountain_pen"
    UNKNOWN = "unknown"

@dataclass
class HandwritingCharacteristics:
    """Characteristics of detected handwriting"""
    stroke_width: float
    stroke_uniformity: float  # How consistent stroke width is
    connectivity: float      # How connected the strokes are
    slant_angle: float      # Average slant of the writing
    baseline_consistency: float  # How consistent the baseline is
    pressure_variation: float    # Variation in writing pressure
    speed_estimate: str     # 'fast', 'medium', 'slow'
    
@dataclass
class DetectedHandwriting:
    """Represents a detected handwriting region"""
    region_id: int
    handwriting_type: HandwritingType
    bounding_box: Tuple[int, int, int, int]  # x, y, width, height
    quality: HandwritingQuality
    legibility_score: float  # 0.0 = illegible, 1.0 = perfectly legible
    writing_instrument: WritingInstrument
    characteristics: HandwritingCharacteristics
    text_lines: int
    word_count_estimate: int
    confidence: float
    properties: Dict[str, Any]

@dataclass
class HandwritingDetectionResult:
    """Results of handwriting detection analysis"""
    handwriting_regions: List[DetectedHandwriting]
    total_handwritten_area: float  # Percentage of document with handwriting
    handwriting_density_map: Optional[np.ndarray]  # Heatmap of handwriting density
    dominant_handwriting_type: HandwritingType
    average_quality: HandwritingQuality
    processing_time: float
    detection_confidence: float
    analysis_details: Dict[str, Any]

class HandwritingDetector:
    """
    Advanced handwriting detection processor for healthcare documents.
    Identifies handwritten content and analyzes its characteristics.
    """

    def __init__(self):
        """Initialize the handwriting detector"""
        self.logger = logging.getLogger(__name__ + '.' + self.__class__.__name__)
        
        # Detection parameters (tuned for medical document handwriting)
        self.detection_params = {
            'min_region_area': 100,          # Lowered to detect smaller text
            'stroke_width_range': (1, 12),   # Wider range for various pens
            'connectivity_threshold': 0.2,   # Lowered for disconnected cursive
            'curvature_threshold': 0.3,      # Lowered for varying styles
            'irregularity_threshold': 0.4,   # Lowered
            'aspect_ratio_range': (0.05, 15.0),  # Wider range
            'density_clustering_eps': 40,    # Increased for spaced handwriting
            'density_clustering_min_samples': 2,  # Lowered for small regions
        }
        
        # Handwriting vs. printed text features (lowered thresholds for better detection)
        self.feature_thresholds = {
            'stroke_width_variation': 0.15,  # Handwriting has more variation
            'edge_roughness': 0.2,           # Handwriting has rougher edges
            'curvature_complexity': 0.25,    # Handwriting has more curves
            'baseline_deviation': 0.1,       # Handwriting deviates from baseline
            'character_spacing_variation': 0.2,  # Handwriting has irregular spacing
        }

    def detect_handwriting(self, image: Union[np.ndarray, Image.Image]) -> HandwritingDetectionResult:
        """
        Detect handwriting regions in the document
        
        Args:
            image: Input document image
            
        Returns:
            HandwritingDetectionResult: Comprehensive handwriting detection results
            
        Raises:
            ImageProcessingError: If handwriting detection fails
        """
        try:
            start_time = time.time()
            
            # Convert to numpy array if needed
            if isinstance(image, Image.Image):
                image_array = np.array(image)
            else:
                image_array = image.copy()
                
            # Convert to grayscale for analysis - use method that preserves blue ink
            if len(image_array.shape) == 3:
                # Use LAB color space L channel for better ink detection
                # This handles blue/black ink better than standard grayscale
                lab = cv2.cvtColor(image_array, cv2.COLOR_RGB2LAB)
                l_channel = lab[:, :, 0]

                # Also try standard grayscale and use the one with better contrast
                gray_standard = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

                # Use the channel with more variance (better text detection)
                if np.std(l_channel) > np.std(gray_standard):
                    gray = l_channel
                else:
                    gray = gray_standard
            else:
                gray = image_array.copy()
            
            # Preprocess image for handwriting detection
            processed_image = self._preprocess_for_handwriting_detection(gray)
            
            # Extract text regions using connected components
            text_components = self._extract_text_components(processed_image)
            
            # Classify each component as handwritten vs. printed
            handwriting_components = self._classify_handwriting_components(
                text_components, gray, processed_image
            )
            
            # Group components into handwriting regions
            handwriting_regions = self._group_handwriting_components(
                handwriting_components, gray.shape
            )
            
            # Analyze each handwriting region in detail
            analyzed_regions = self._analyze_handwriting_regions(handwriting_regions, gray)
            
            # Create density map
            density_map = self._create_handwriting_density_map(analyzed_regions, gray.shape)
            
            # Calculate overall statistics
            total_area = self._calculate_handwriting_area_percentage(analyzed_regions, gray.shape)

            # Apply secondary detection using color/ink analysis for better accuracy
            if len(image_array.shape) == 3:
                ink_based_percentage = self._detect_handwriting_by_ink_color(image_array)
                irregularity_percentage = self._detect_handwriting_by_irregularity(gray, processed_image)

                # Use the maximum of the three methods for better recall
                total_area = max(total_area, ink_based_percentage, irregularity_percentage)
                self.logger.info(f"Handwriting detection methods - Component: {self._calculate_handwriting_area_percentage(analyzed_regions, gray.shape):.1f}%, "
                               f"Ink-based: {ink_based_percentage:.1f}%, Irregularity: {irregularity_percentage:.1f}%")

            dominant_type = self._determine_dominant_handwriting_type(analyzed_regions)
            average_quality = self._calculate_average_quality(analyzed_regions)
            detection_confidence = self._calculate_detection_confidence(analyzed_regions)
            
            processing_time = time.time() - start_time
            
            # Create analysis details
            analysis_details = {
                'total_text_components': len(text_components),
                'handwriting_components': len(handwriting_components),
                'handwriting_regions_found': len(analyzed_regions),
                'type_distribution': self._analyze_type_distribution(analyzed_regions),
                'quality_distribution': self._analyze_quality_distribution(analyzed_regions),
                'average_legibility': np.mean([r.legibility_score for r in analyzed_regions]) if analyzed_regions else 0.0,
                'instrument_detection': self._analyze_instrument_distribution(analyzed_regions),
            }
            
            result = HandwritingDetectionResult(
                handwriting_regions=analyzed_regions,
                total_handwritten_area=total_area,
                handwriting_density_map=density_map,
                dominant_handwriting_type=dominant_type,
                average_quality=average_quality,
                processing_time=processing_time,
                detection_confidence=detection_confidence,
                analysis_details=analysis_details
            )
            
            self.logger.info(f"Handwriting detection completed: {len(analyzed_regions)} regions found, "
                           f"{total_area:.1f}% handwritten area, confidence={detection_confidence:.3f}")
            
            return result
            
        except Exception as e:
            raise ImageProcessingError(f"Handwriting detection failed: {str(e)}")

    def _preprocess_for_handwriting_detection(self, gray: np.ndarray) -> np.ndarray:
        """Preprocess image for optimal handwriting detection"""
        # Apply bilateral filter to reduce noise while preserving edges
        filtered = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Adaptive thresholding for better text separation
        binary = cv2.adaptiveThreshold(
            filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 4
        )
        
        # Remove very small noise while preserving thin handwritten strokes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        return cleaned

    def _extract_text_components(self, binary_image: np.ndarray) -> List[Dict[str, Any]]:
        """Extract connected components that likely represent text"""
        # Find connected components
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary_image, connectivity=8
        )
        
        components = []
        min_area = self.detection_params['min_region_area']
        
        for i in range(1, num_labels):  # Skip background
            x, y, w, h, area = stats[i]
            
            # Filter by area and aspect ratio
            if area < 50:  # Too small to be meaningful text
                continue
            
            aspect_ratio = w / max(h, 1)
            if not (self.detection_params['aspect_ratio_range'][0] <= aspect_ratio <= 
                   self.detection_params['aspect_ratio_range'][1]):
                continue
            
            # Extract component mask and contour
            component_mask = (labels == i).astype(np.uint8)
            contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                component = {
                    'id': i,
                    'bbox': (x, y, w, h),
                    'area': area,
                    'aspect_ratio': aspect_ratio,
                    'centroid': centroids[i],
                    'contour': contours[0],
                    'mask': component_mask,
                    'solidity': self._calculate_solidity(contours[0]),
                    'extent': area / (w * h)
                }
                components.append(component)
        
        return components

    def _classify_handwriting_components(self, components: List[Dict[str, Any]], 
                                       gray: np.ndarray, 
                                       binary: np.ndarray) -> List[Dict[str, Any]]:
        """Classify components as handwritten vs. printed text"""
        handwriting_components = []
        
        for component in components:
            # Extract features for classification
            features = self._extract_handwriting_features(component, gray, binary)
            
            # Classify based on features
            is_handwritten, confidence = self._is_handwritten_component(features)
            
            if is_handwritten:
                component['handwriting_confidence'] = confidence
                component['features'] = features
                handwriting_components.append(component)
        
        return handwriting_components

    def _extract_handwriting_features(self, component: Dict[str, Any], 
                                    gray: np.ndarray, binary: np.ndarray) -> Dict[str, float]:
        """Extract features that distinguish handwriting from printed text"""
        x, y, w, h = component['bbox']
        roi_gray = gray[y:y+h, x:x+w]
        roi_binary = binary[y:y+h, x:x+w]
        
        features = {}
        
        # 1. Stroke width variation
        features['stroke_width_variation'] = self._calculate_stroke_width_variation(roi_binary)
        
        # 2. Edge roughness
        features['edge_roughness'] = self._calculate_edge_roughness(component['contour'])
        
        # 3. Curvature complexity
        features['curvature_complexity'] = self._calculate_curvature_complexity(component['contour'])
        
        # 4. Baseline deviation
        features['baseline_deviation'] = self._calculate_baseline_deviation(roi_binary)
        
        # 5. Intensity variation (pressure variation)
        features['intensity_variation'] = self._calculate_intensity_variation(roi_gray)
        
        # 6. Connectivity patterns
        features['connectivity'] = self._calculate_stroke_connectivity(roi_binary)
        
        # 7. Regularity measures
        features['regularity'] = self._calculate_text_regularity(roi_binary)
        
        # 8. Aspect ratio and geometric properties
        features['aspect_ratio'] = component['aspect_ratio']
        features['solidity'] = component['solidity']
        features['extent'] = component['extent']
        
        return features

    def _is_handwritten_component(self, features: Dict[str, float]) -> Tuple[bool, float]:
        """Determine if a component is handwritten based on extracted features"""
        handwriting_score = 0.0
        total_features = 0
        
        # Check each feature against thresholds
        if features['stroke_width_variation'] > self.feature_thresholds['stroke_width_variation']:
            handwriting_score += 1.0
        total_features += 1
        
        if features['edge_roughness'] > self.feature_thresholds['edge_roughness']:
            handwriting_score += 1.0
        total_features += 1
        
        if features['curvature_complexity'] > self.feature_thresholds['curvature_complexity']:
            handwriting_score += 1.0
        total_features += 1
        
        if features['baseline_deviation'] > self.feature_thresholds['baseline_deviation']:
            handwriting_score += 1.0
        total_features += 1
        
        # Additional scoring based on regularity
        if features['regularity'] < 0.5:  # Low regularity indicates handwriting
            handwriting_score += 0.5
        
        # Connectivity patterns
        if 0.3 <= features['connectivity'] <= 0.8:  # Moderate connectivity typical of handwriting
            handwriting_score += 0.5
        
        # Calculate final confidence
        confidence = handwriting_score / max(total_features, 1)

        # Threshold for classification (lowered from 0.6 to 0.35 for better detection)
        is_handwritten = confidence >= 0.35

        return is_handwritten, confidence

    def _group_handwriting_components(self, components: List[Dict[str, Any]], 
                                    image_shape: Tuple[int, int]) -> List[Dict[str, Any]]:
        """Group nearby handwriting components into regions"""
        if not components:
            return []
        
        # Extract centroids for clustering
        centroids = np.array([comp['centroid'] for comp in components])
        
        # Use DBSCAN to cluster nearby components
        clustering = DBSCAN(
            eps=self.detection_params['density_clustering_eps'],
            min_samples=self.detection_params['density_clustering_min_samples']
        ).fit(centroids)
        
        # Group components by cluster
        regions = {}
        for i, label in enumerate(clustering.labels_):
            if label == -1:  # Noise points become individual regions
                label = f"noise_{i}"
            
            if label not in regions:
                regions[label] = []
            regions[label].append(components[i])
        
        # Convert to list of regions
        region_list = []
        region_id = 0
        
        for cluster_components in regions.values():
            if len(cluster_components) == 0:
                continue
            
            # Calculate region bounding box
            min_x = min(comp['bbox'][0] for comp in cluster_components)
            min_y = min(comp['bbox'][1] for comp in cluster_components)
            max_x = max(comp['bbox'][0] + comp['bbox'][2] for comp in cluster_components)
            max_y = max(comp['bbox'][1] + comp['bbox'][3] for comp in cluster_components)
            
            region_bbox = (min_x, min_y, max_x - min_x, max_y - min_y)
            
            region = {
                'region_id': region_id,
                'bbox': region_bbox,
                'components': cluster_components,
                'component_count': len(cluster_components),
                'total_area': sum(comp['area'] for comp in cluster_components)
            }
            
            region_list.append(region)
            region_id += 1
        
        return region_list

    def _analyze_handwriting_regions(self, regions: List[Dict[str, Any]], 
                                   gray: np.ndarray) -> List[DetectedHandwriting]:
        """Analyze each handwriting region in detail"""
        analyzed_regions = []
        
        for region in regions:
            x, y, w, h = region['bbox']
            roi_gray = gray[y:y+h, x:x+w]
            
            # Classify handwriting type
            handwriting_type = self._classify_handwriting_type(region, roi_gray)
            
            # Assess quality and legibility
            quality, legibility_score = self._assess_handwriting_quality(roi_gray, region)
            
            # Detect writing instrument
            writing_instrument = self._detect_writing_instrument(roi_gray, region)
            
            # Analyze handwriting characteristics
            characteristics = self._analyze_handwriting_characteristics(roi_gray, region)
            
            # Estimate text content
            text_lines = self._estimate_text_lines(roi_gray)
            word_count = self._estimate_word_count(roi_gray, region)
            
            # Calculate overall confidence
            confidence = self._calculate_region_confidence(region, quality, legibility_score)
            
            # Extract additional properties
            properties = self._extract_region_properties(region, roi_gray, handwriting_type)
            
            detected_handwriting = DetectedHandwriting(
                region_id=region['region_id'],
                handwriting_type=handwriting_type,
                bounding_box=region['bbox'],
                quality=quality,
                legibility_score=legibility_score,
                writing_instrument=writing_instrument,
                characteristics=characteristics,
                text_lines=text_lines,
                word_count_estimate=word_count,
                confidence=confidence,
                properties=properties
            )
            
            analyzed_regions.append(detected_handwriting)
        
        return analyzed_regions

    def _classify_handwriting_type(self, region: Dict[str, Any], 
                                 roi_gray: np.ndarray) -> HandwritingType:
        """Classify the type of handwriting"""
        bbox = region['bbox']
        w, h = bbox[2], bbox[3]
        components = region['components']
        
        # Analyze geometric properties
        aspect_ratio = w / max(h, 1)
        area = region['total_area']
        
        # Signature detection (typically wide and short)
        if aspect_ratio > 3.0 and h < 60 and len(components) > 5:
            return HandwritingType.SIGNATURE
        
        # Checkmarks (small, specific shape)
        if area < 500 and len(components) <= 3:
            return HandwritingType.CHECKMARKS
        
        # Numbers vs. text based on aspect ratio and content analysis
        if self._appears_numeric(roi_gray):
            return HandwritingType.NUMBERS
        
        # Cursive vs. print based on connectivity
        avg_connectivity = np.mean([comp.get('features', {}).get('connectivity', 0) 
                                  for comp in components])
        if avg_connectivity > 0.6:
            return HandwritingType.CURSIVE_TEXT
        elif avg_connectivity < 0.3:
            return HandwritingType.PRINT_TEXT
        
        # Annotations (typically small, scattered)
        if len(components) < 5 and area < 1000:
            return HandwritingType.ANNOTATIONS
        
        # Default classification
        return HandwritingType.CURSIVE_TEXT if avg_connectivity > 0.4 else HandwritingType.PRINT_TEXT

    def _assess_handwriting_quality(self, roi_gray: np.ndarray, 
                                  region: Dict[str, Any]) -> Tuple[HandwritingQuality, float]:
        """Assess the quality and legibility of handwriting"""
        if roi_gray.size == 0:
            return HandwritingQuality.ILLEGIBLE, 0.0
        
        quality_factors = []
        
        # 1. Contrast and clarity
        contrast = np.std(roi_gray)
        contrast_score = min(1.0, contrast / 50.0)  # Normalize
        quality_factors.append(contrast_score)
        
        # 2. Stroke consistency
        components = region['components']
        stroke_consistencies = []
        for comp in components:
            features = comp.get('features', {})
            stroke_var = features.get('stroke_width_variation', 1.0)
            consistency = max(0.0, 1.0 - stroke_var)
            stroke_consistencies.append(consistency)
        
        if stroke_consistencies:
            avg_consistency = np.mean(stroke_consistencies)
            quality_factors.append(avg_consistency)
        
        # 3. Size appropriateness
        h, w = roi_gray.shape
        size_score = 1.0 if 20 <= h <= 200 else 0.5  # Appropriate size range
        quality_factors.append(size_score)
        
        # 4. Completeness (no broken strokes)
        completeness = self._assess_stroke_completeness(roi_gray)
        quality_factors.append(completeness)
        
        # Calculate overall legibility score
        legibility_score = np.mean(quality_factors)
        
        # Map to quality categories
        if legibility_score >= 0.8:
            quality = HandwritingQuality.EXCELLENT
        elif legibility_score >= 0.6:
            quality = HandwritingQuality.GOOD
        elif legibility_score >= 0.4:
            quality = HandwritingQuality.FAIR
        elif legibility_score >= 0.2:
            quality = HandwritingQuality.POOR
        else:
            quality = HandwritingQuality.ILLEGIBLE
        
        return quality, legibility_score

    def _detect_writing_instrument(self, roi_gray: np.ndarray, 
                                 region: Dict[str, Any]) -> WritingInstrument:
        """Detect the type of writing instrument used"""
        if roi_gray.size == 0:
            return WritingInstrument.UNKNOWN
        
        # Analyze stroke characteristics
        components = region['components']
        
        # Calculate average stroke width variation
        stroke_variations = []
        for comp in components:
            features = comp.get('features', {})
            variation = features.get('stroke_width_variation', 0.5)
            stroke_variations.append(variation)
        
        if stroke_variations:
            avg_variation = np.mean(stroke_variations)
            
            # Ballpoint pen: consistent width, medium variation
            if 0.1 <= avg_variation <= 0.3:
                return WritingInstrument.BALLPOINT_PEN
            
            # Felt tip/marker: consistent width, low variation
            elif avg_variation <= 0.15:
                return WritingInstrument.FELT_TIP_PEN
            
            # Pencil: high variation, rough edges
            elif avg_variation > 0.4:
                return WritingInstrument.PENCIL
            
            # Fountain pen: high variation, smooth curves
            elif avg_variation > 0.3:
                return WritingInstrument.FOUNTAIN_PEN
        
        return WritingInstrument.UNKNOWN

    def _analyze_handwriting_characteristics(self, roi_gray: np.ndarray, 
                                           region: Dict[str, Any]) -> HandwritingCharacteristics:
        """Analyze detailed characteristics of the handwriting"""
        if roi_gray.size == 0:
            return HandwritingCharacteristics(0, 0, 0, 0, 0, 0, 'unknown')
        
        components = region['components']
        
        # Calculate stroke width
        stroke_width = self._calculate_average_stroke_width(roi_gray)
        
        # Calculate stroke uniformity
        stroke_variations = [comp.get('features', {}).get('stroke_width_variation', 0.5) 
                           for comp in components]
        stroke_uniformity = 1.0 - np.mean(stroke_variations) if stroke_variations else 0.0
        
        # Calculate connectivity
        connectivities = [comp.get('features', {}).get('connectivity', 0.5) 
                         for comp in components]
        connectivity = np.mean(connectivities) if connectivities else 0.0
        
        # Calculate slant angle
        slant_angle = self._calculate_slant_angle(roi_gray)
        
        # Calculate baseline consistency
        baseline_consistency = 1.0 - np.mean([comp.get('features', {}).get('baseline_deviation', 0.5) 
                                             for comp in components]) if components else 0.0
        
        # Calculate pressure variation
        pressure_variation = np.std(roi_gray) / 255.0  # Normalized intensity variation
        
        # Estimate writing speed
        speed_estimate = self._estimate_writing_speed(components, connectivity, stroke_uniformity)
        
        return HandwritingCharacteristics(
            stroke_width=stroke_width,
            stroke_uniformity=stroke_uniformity,
            connectivity=connectivity,
            slant_angle=slant_angle,
            baseline_consistency=baseline_consistency,
            pressure_variation=pressure_variation,
            speed_estimate=speed_estimate
        )

    # Feature calculation helper methods
    def _calculate_stroke_width_variation(self, roi_binary: np.ndarray) -> float:
        """Calculate variation in stroke width"""
        if roi_binary.size == 0:
            return 0.0
        
        # Use distance transform to find stroke widths
        dist_transform = cv2.distanceTransform(roi_binary, cv2.DIST_L2, 5)
        
        # Get non-zero distances (actual stroke pixels)
        stroke_widths = dist_transform[dist_transform > 0] * 2  # Convert radius to diameter
        
        if len(stroke_widths) == 0:
            return 0.0
        
        # Calculate coefficient of variation
        mean_width = np.mean(stroke_widths)
        std_width = np.std(stroke_widths)
        
        return std_width / max(mean_width, 1e-6)

    def _calculate_edge_roughness(self, contour: np.ndarray) -> float:
        """Calculate roughness of contour edges"""
        if len(contour) < 10:
            return 0.0
        
        # Approximate contour with different epsilon values
        perimeter = cv2.arcLength(contour, True)
        epsilon1 = 0.01 * perimeter
        epsilon2 = 0.05 * perimeter
        
        approx1 = cv2.approxPolyDP(contour, epsilon1, True)
        approx2 = cv2.approxPolyDP(contour, epsilon2, True)
        
        # Roughness based on difference in approximation
        roughness = (len(approx1) - len(approx2)) / max(len(approx2), 1)
        
        return min(1.0, roughness)

    def _calculate_curvature_complexity(self, contour: np.ndarray) -> float:
        """Calculate complexity of curves in the contour"""
        if len(contour) < 5:
            return 0.0
        
        # Calculate curvature at each point
        curvatures = []
        
        for i in range(2, len(contour) - 2):
            p1 = contour[i-2][0]
            p2 = contour[i][0]
            p3 = contour[i+2][0]
            
            # Calculate angle between vectors
            v1 = p2 - p1
            v2 = p3 - p2
            
            # Avoid division by zero
            norm1 = np.linalg.norm(v1)
            norm2 = np.linalg.norm(v2)
            
            if norm1 > 0 and norm2 > 0:
                cos_angle = np.dot(v1, v2) / (norm1 * norm2)
                cos_angle = np.clip(cos_angle, -1, 1)
                angle = np.arccos(cos_angle)
                curvatures.append(abs(angle))
        
        if curvatures:
            return np.mean(curvatures) / np.pi  # Normalize to [0, 1]
        
        return 0.0

    def _calculate_baseline_deviation(self, roi_binary: np.ndarray) -> float:
        """Calculate deviation from expected baseline"""
        if roi_binary.size == 0:
            return 0.0
        
        h, w = roi_binary.shape
        
        # Find horizontal projection
        horizontal_projection = np.sum(roi_binary, axis=1)
        
        # Find the main baseline (row with most content)
        if np.sum(horizontal_projection) == 0:
            return 0.0
        
        baseline_row = np.argmax(horizontal_projection)
        expected_baseline = h * 0.8  # Expect baseline at 80% of height
        
        deviation = abs(baseline_row - expected_baseline) / h
        
        return min(1.0, deviation)

    def _calculate_intensity_variation(self, roi_gray: np.ndarray) -> float:
        """Calculate variation in intensity (pressure variation)"""
        if roi_gray.size == 0:
            return 0.0
        
        # Focus on dark pixels (text pixels)
        text_pixels = roi_gray[roi_gray < 128]
        
        if len(text_pixels) == 0:
            return 0.0
        
        # Calculate coefficient of variation for text pixels
        mean_intensity = np.mean(text_pixels)
        std_intensity = np.std(text_pixels)
        
        return std_intensity / max(mean_intensity, 1e-6)

    def _calculate_stroke_connectivity(self, roi_binary: np.ndarray) -> float:
        """Calculate how connected the strokes are"""
        if roi_binary.size == 0:
            return 0.0
        
        # Find connected components within the ROI
        num_labels, labels = cv2.connectedComponents(roi_binary)
        
        # Calculate connectivity as inverse of fragmentation
        total_area = np.sum(roi_binary > 0)
        
        if total_area == 0:
            return 0.0
        
        # More components = less connectivity
        connectivity = 1.0 / max(num_labels - 1, 1)  # Subtract 1 for background
        
        return min(1.0, connectivity * 10)  # Scale appropriately

    def _calculate_text_regularity(self, roi_binary: np.ndarray) -> float:
        """Calculate regularity of text (printed text is more regular)"""
        if roi_binary.size == 0:
            return 0.0
        
        h, w = roi_binary.shape
        
        # Analyze horizontal regularity
        horizontal_projection = np.sum(roi_binary, axis=1)
        horizontal_variation = np.std(horizontal_projection) / max(np.mean(horizontal_projection), 1)
        
        # Analyze vertical regularity
        vertical_projection = np.sum(roi_binary, axis=0)
        vertical_variation = np.std(vertical_projection) / max(np.mean(vertical_projection), 1)
        
        # Lower variation = higher regularity
        regularity = 1.0 / (1.0 + horizontal_variation + vertical_variation)
        
        return regularity

    def _calculate_solidity(self, contour: np.ndarray) -> float:
        """Calculate solidity of a contour"""
        area = cv2.contourArea(contour)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        return area / max(hull_area, 1e-6)

    def _appears_numeric(self, roi_gray: np.ndarray) -> bool:
        """Check if the region appears to contain numeric content"""
        # This is a simplified heuristic
        # In practice, would use more sophisticated analysis
        
        h, w = roi_gray.shape
        aspect_ratio = w / max(h, 1)
        
        # Numbers tend to be more compact
        if aspect_ratio < 2.0 and h < 100:
            return True
        
        return False

    def _assess_stroke_completeness(self, roi_gray: np.ndarray) -> float:
        """Assess how complete the strokes are (no broken lines)"""
        if roi_gray.size == 0:
            return 0.0
        
        # Simple measure: ratio of connected to total dark pixels
        binary = cv2.threshold(roi_gray, 128, 255, cv2.THRESH_BINARY_INV)[1]
        
        # Find connected components
        num_labels, labels = cv2.connectedComponents(binary)
        
        if num_labels <= 1:  # Only background
            return 0.0
        
        # Calculate completeness based on component sizes
        component_sizes = []
        for i in range(1, num_labels):
            size = np.sum(labels == i)
            component_sizes.append(size)
        
        # More uniform component sizes = better completeness
        if component_sizes:
            size_variation = np.std(component_sizes) / max(np.mean(component_sizes), 1)
            completeness = 1.0 / (1.0 + size_variation)
            return completeness
        
        return 0.0

    def _calculate_average_stroke_width(self, roi_gray: np.ndarray) -> float:
        """Calculate average stroke width"""
        binary = cv2.threshold(roi_gray, 128, 255, cv2.THRESH_BINARY_INV)[1]
        
        if np.sum(binary) == 0:
            return 0.0
        
        # Use distance transform
        dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        
        # Average distance (radius) times 2 for diameter
        stroke_radii = dist_transform[dist_transform > 0]
        
        if len(stroke_radii) > 0:
            return np.mean(stroke_radii) * 2
        
        return 0.0

    def _calculate_slant_angle(self, roi_gray: np.ndarray) -> float:
        """Calculate the slant angle of the handwriting"""
        binary = cv2.threshold(roi_gray, 128, 255, cv2.THRESH_BINARY_INV)[1]
        
        # Use Hough line transform to find dominant line orientation
        edges = cv2.Canny(binary, 50, 150)
        lines = cv2.HoughLines(edges, 1, np.pi/180, threshold=max(10, min(roi_gray.shape)//4))
        
        if lines is not None and len(lines) > 0:
            angles = []
            for line in lines:
                rho, theta = line[0]
                angle = theta * 180 / np.pi
                # Convert to slant angle relative to vertical
                slant = 90 - angle if angle < 90 else angle - 90
                angles.append(slant)
            
            return np.mean(angles)
        
        return 0.0  # No detectable slant

    def _estimate_writing_speed(self, components: List[Dict[str, Any]], 
                              connectivity: float, stroke_uniformity: float) -> str:
        """Estimate writing speed based on characteristics"""
        # Fast writing: high connectivity, low uniformity
        # Slow writing: low connectivity, high uniformity
        
        speed_score = connectivity * 2 + (1 - stroke_uniformity)
        
        if speed_score > 1.5:
            return 'fast'
        elif speed_score > 0.8:
            return 'medium'
        else:
            return 'slow'

    def _estimate_text_lines(self, roi_gray: np.ndarray) -> int:
        """Estimate number of text lines in the region"""
        if roi_gray.size == 0:
            return 0
        
        h, w = roi_gray.shape
        
        # Horizontal projection
        horizontal_projection = np.sum(roi_gray < 128, axis=1)
        
        # Find peaks (lines of text)
        threshold = np.mean(horizontal_projection) * 0.3
        
        lines = 0
        in_line = False
        
        for value in horizontal_projection:
            if value > threshold and not in_line:
                lines += 1
                in_line = True
            elif value <= threshold:
                in_line = False
        
        return max(1, lines)

    def _estimate_word_count(self, roi_gray: np.ndarray, region: Dict[str, Any]) -> int:
        """Estimate number of words in the region"""
        # Simple estimation based on components and spacing
        components = region['components']
        
        # Rough estimate: each component cluster might be a word
        # More sophisticated analysis would consider spacing
        
        estimated_words = max(1, len(components) // 3)  # Rough heuristic
        
        return estimated_words

    def _calculate_region_confidence(self, region: Dict[str, Any], 
                                   quality: HandwritingQuality, 
                                   legibility_score: float) -> float:
        """Calculate confidence for handwriting region detection"""
        confidence_factors = []
        
        # Component-based confidence
        components = region['components']
        if components:
            avg_component_confidence = np.mean([comp.get('handwriting_confidence', 0.5) 
                                              for comp in components])
            confidence_factors.append(avg_component_confidence)
        
        # Quality-based confidence
        quality_scores = {
            HandwritingQuality.EXCELLENT: 1.0,
            HandwritingQuality.GOOD: 0.8,
            HandwritingQuality.FAIR: 0.6,
            HandwritingQuality.POOR: 0.4,
            HandwritingQuality.ILLEGIBLE: 0.2
        }
        quality_confidence = quality_scores.get(quality, 0.5)
        confidence_factors.append(quality_confidence)
        
        # Legibility-based confidence
        confidence_factors.append(legibility_score)
        
        # Size appropriateness
        w, h = region['bbox'][2], region['bbox'][3]
        size_confidence = 1.0 if 200 <= w * h <= 20000 else 0.7
        confidence_factors.append(size_confidence)
        
        return np.mean(confidence_factors)

    def _extract_region_properties(self, region: Dict[str, Any], 
                                 roi_gray: np.ndarray, 
                                 handwriting_type: HandwritingType) -> Dict[str, Any]:
        """Extract additional properties for the region"""
        properties = {}
        
        # Basic statistics
        properties['component_count'] = len(region['components'])
        properties['total_area'] = region['total_area']
        properties['density'] = region['total_area'] / max(region['bbox'][2] * region['bbox'][3], 1)
        
        # ROI statistics
        if roi_gray.size > 0:
            properties['roi_mean_intensity'] = float(np.mean(roi_gray))
            properties['roi_contrast'] = float(np.std(roi_gray))
            properties['dark_pixel_ratio'] = float(np.sum(roi_gray < 128) / roi_gray.size)
        
        # Type-specific properties
        if handwriting_type == HandwritingType.SIGNATURE:
            properties['signature_complexity'] = len(region['components'])
            properties['signature_aspect_ratio'] = region['bbox'][2] / max(region['bbox'][3], 1)
        
        return properties

    def _create_handwriting_density_map(self, regions: List[DetectedHandwriting], 
                                      image_shape: Tuple[int, int]) -> np.ndarray:
        """Create a density map showing handwriting distribution"""
        density_map = np.zeros(image_shape, dtype=np.float32)
        
        for region in regions:
            x, y, w, h = region.bounding_box
            # Add Gaussian-weighted contribution
            center_x, center_y = x + w//2, y + h//2
            
            # Create Gaussian kernel
            sigma_x = w / 4
            sigma_y = h / 4
            
            y_coords, x_coords = np.ogrid[:image_shape[0], :image_shape[1]]
            gaussian = np.exp(-((x_coords - center_x)**2 / (2 * sigma_x**2) + 
                               (y_coords - center_y)**2 / (2 * sigma_y**2)))
            
            # Weight by region confidence and size
            weight = region.confidence * (region.legibility_score + 0.1)
            density_map += gaussian * weight
        
        # Normalize
        if np.max(density_map) > 0:
            density_map = density_map / np.max(density_map)
        
        return density_map

    def _calculate_handwriting_area_percentage(self, regions: List[DetectedHandwriting], 
                                             image_shape: Tuple[int, int]) -> float:
        """Calculate percentage of document covered by handwriting"""
        total_handwriting_area = sum(region.bounding_box[2] * region.bounding_box[3] 
                                   for region in regions)
        total_image_area = image_shape[0] * image_shape[1]
        
        return (total_handwriting_area / total_image_area) * 100

    def _determine_dominant_handwriting_type(self, regions: List[DetectedHandwriting]) -> HandwritingType:
        """Determine the dominant type of handwriting in the document"""
        if not regions:
            return HandwritingType.UNKNOWN
        
        type_counts = {}
        for region in regions:
            type_counts[region.handwriting_type] = type_counts.get(region.handwriting_type, 0) + 1
        
        return max(type_counts, key=type_counts.get)

    def _calculate_average_quality(self, regions: List[DetectedHandwriting]) -> HandwritingQuality:
        """Calculate average quality across all regions"""
        if not regions:
            return HandwritingQuality.ILLEGIBLE
        
        quality_scores = {
            HandwritingQuality.EXCELLENT: 5,
            HandwritingQuality.GOOD: 4,
            HandwritingQuality.FAIR: 3,
            HandwritingQuality.POOR: 2,
            HandwritingQuality.ILLEGIBLE: 1
        }
        
        avg_score = np.mean([quality_scores[region.quality] for region in regions])
        
        # Map back to quality enum
        if avg_score >= 4.5:
            return HandwritingQuality.EXCELLENT
        elif avg_score >= 3.5:
            return HandwritingQuality.GOOD
        elif avg_score >= 2.5:
            return HandwritingQuality.FAIR
        elif avg_score >= 1.5:
            return HandwritingQuality.POOR
        else:
            return HandwritingQuality.ILLEGIBLE

    def _calculate_detection_confidence(self, regions: List[DetectedHandwriting]) -> float:
        """Calculate overall detection confidence"""
        if not regions:
            return 0.0
        
        return np.mean([region.confidence for region in regions])

    def _analyze_type_distribution(self, regions: List[DetectedHandwriting]) -> Dict[str, int]:
        """Analyze distribution of handwriting types"""
        type_counts = {}
        for region in regions:
            type_name = region.handwriting_type.value
            type_counts[type_name] = type_counts.get(type_name, 0) + 1
        return type_counts

    def _analyze_quality_distribution(self, regions: List[DetectedHandwriting]) -> Dict[str, int]:
        """Analyze distribution of handwriting qualities"""
        quality_counts = {}
        for region in regions:
            quality_name = region.quality.value
            quality_counts[quality_name] = quality_counts.get(quality_name, 0) + 1
        return quality_counts

    def _analyze_instrument_distribution(self, regions: List[DetectedHandwriting]) -> Dict[str, int]:
        """Analyze distribution of writing instruments"""
        instrument_counts = {}
        for region in regions:
            instrument_name = region.writing_instrument.value
            instrument_counts[instrument_name] = instrument_counts.get(instrument_name, 0) + 1
        return instrument_counts

    def _detect_handwriting_by_ink_color(self, image_rgb: np.ndarray) -> float:
        """
        Detect handwriting by analyzing ink color (blue/black ink detection).
        Blue and dark ink are strong indicators of handwritten content.
        """
        try:
            # Convert to HSV for better color detection
            hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

            # Blue ink detection (common in prescriptions)
            # Blue hue range: 100-130 in OpenCV HSV
            blue_lower = np.array([100, 50, 50])
            blue_upper = np.array([130, 255, 255])
            blue_mask = cv2.inRange(hsv, blue_lower, blue_upper)

            # Dark blue/navy ink
            dark_blue_lower = np.array([100, 30, 20])
            dark_blue_upper = np.array([140, 255, 150])
            dark_blue_mask = cv2.inRange(hsv, dark_blue_lower, dark_blue_upper)

            # Black ink detection (very dark pixels that aren't pure black background)
            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
            # Black ink: dark but not background (background is usually white ~255)
            black_ink_mask = (gray < 80) & (gray > 5)

            # Combine all ink masks
            combined_mask = blue_mask | dark_blue_mask | black_ink_mask.astype(np.uint8) * 255

            # Clean up the mask
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)

            # Calculate percentage
            total_pixels = image_rgb.shape[0] * image_rgb.shape[1]
            ink_pixels = np.sum(combined_mask > 0)

            # Estimate handwriting percentage (ink area typically covers 5-20% of document)
            # Scale it up to represent handwritten area
            ink_percentage = (ink_pixels / total_pixels) * 100

            # Only count as handwriting if there's BLUE ink specifically
            # Black ink alone is NOT a reliable handwriting indicator (typed text is also black)
            blue_ink_percentage = (np.sum(blue_mask > 0) + np.sum(dark_blue_mask > 0)) / total_pixels * 100

            # Only boost estimate if there's actual blue ink (strong handwriting indicator)
            if blue_ink_percentage > 2:  # More than 2% blue ink coverage
                # Scale blue ink to handwriting percentage
                handwriting_estimate = min(80, blue_ink_percentage * 8)
            else:
                # Black ink alone - don't scale up, typed documents have black text too
                handwriting_estimate = blue_ink_percentage * 2

            return handwriting_estimate

        except Exception as e:
            self.logger.warning(f"Ink color detection failed: {e}")
            return 0.0

    def _detect_handwriting_by_irregularity(self, gray: np.ndarray, binary: np.ndarray) -> float:
        """
        Detect handwriting by analyzing text irregularity patterns.
        Handwritten text has more variation in line spacing, character sizes, and alignment.
        """
        try:
            h, w = gray.shape

            # Analyze horizontal projection for line irregularity
            horizontal_projection = np.sum(binary, axis=1)

            # Find text lines
            threshold = np.mean(horizontal_projection) * 0.3
            in_line = False
            line_heights = []
            line_positions = []
            current_line_start = 0

            for i, value in enumerate(horizontal_projection):
                if value > threshold and not in_line:
                    in_line = True
                    current_line_start = i
                elif value <= threshold and in_line:
                    in_line = False
                    line_heights.append(i - current_line_start)
                    line_positions.append(current_line_start)

            if len(line_heights) < 2:
                return 0.0

            # Calculate line height variation (handwriting has more variation)
            line_height_variation = np.std(line_heights) / max(np.mean(line_heights), 1)

            # Calculate line spacing variation
            line_spacings = np.diff(line_positions)
            if len(line_spacings) > 0:
                spacing_variation = np.std(line_spacings) / max(np.mean(line_spacings), 1)
            else:
                spacing_variation = 0

            # Analyze vertical projection for character width irregularity
            vertical_projection = np.sum(binary, axis=0)
            char_width_variation = np.std(vertical_projection) / max(np.mean(vertical_projection), 1)

            # Calculate overall irregularity score
            irregularity_score = (line_height_variation + spacing_variation + char_width_variation) / 3

            # Map irregularity to handwriting percentage
            # Higher irregularity = more likely handwritten
            # Typical values: printed text ~0.1-0.3, handwritten ~0.4-1.0
            if irregularity_score > 0.5:
                handwriting_estimate = min(90, irregularity_score * 100)
            elif irregularity_score > 0.3:
                handwriting_estimate = irregularity_score * 150
            else:
                handwriting_estimate = irregularity_score * 50

            return handwriting_estimate

        except Exception as e:
            self.logger.warning(f"Irregularity detection failed: {e}")
            return 0.0

def detect_document_handwriting(image_path: Union[str, Path]) -> HandwritingDetectionResult:
    """
    Convenience function to detect handwriting in a medical document image
    
    Args:
        image_path: Path to the image file
        
    Returns:
        HandwritingDetectionResult: Comprehensive handwriting detection results
    """
    try:
        # Load image
        image = Image.open(image_path)
        
        # Initialize detector
        detector = HandwritingDetector()
        
        # Detect handwriting
        result = detector.detect_handwriting(image)
        
        return result
        
    except Exception as e:
        raise ImageProcessingError(f"Failed to detect handwriting in medical document: {str(e)}")