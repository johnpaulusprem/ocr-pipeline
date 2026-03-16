"""
Intelligent Image Quality Analysis for OCR
Fast CV-based pre-check to detect quality issues before OCR
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from enum import Enum


class QualityIssue(Enum):
    """Types of image quality issues"""
    SKEW = "skew"
    BLUR = "blur"
    LOW_CONTRAST = "low_contrast"
    SHADOW = "shadow"
    NOISE = "noise"
    PERSPECTIVE_DISTORTION = "perspective_distortion"
    POOR_LIGHTING = "poor_lighting"
    LOW_RESOLUTION = "low_resolution"


@dataclass
class QualityAnalysisResult:
    """Results of image quality analysis"""
    quality_score: float  # 0-100
    issues: List[QualityIssue]
    issue_details: Dict[str, float]
    recommendations: List[str]
    should_preprocess: bool

    def __str__(self):
        return f"Quality Score: {self.quality_score:.1f}/100 | Issues: {len(self.issues)} | Preprocess: {self.should_preprocess}"


class ImageQualityAnalyzer:
    """
    Fast CV-based image quality analyzer
    Detects common OCR quality issues in <1 second
    """

    def __init__(self):
        self.quality_threshold = 70  # Below this, preprocessing recommended
        self.skew_threshold = 3.0    # degrees
        self.blur_threshold = 100.0  # Laplacian variance
        self.contrast_threshold = 50.0

    def analyze(self, image: np.ndarray) -> QualityAnalysisResult:
        """
        Perform comprehensive quality analysis

        Args:
            image: Input image (BGR or grayscale)

        Returns:
            QualityAnalysisResult with score and detected issues
        """
        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        issues = []
        issue_details = {}
        recommendations = []

        # Run all detectors
        skew_angle = self._detect_skew(gray)
        if abs(skew_angle) > self.skew_threshold:
            issues.append(QualityIssue.SKEW)
            issue_details['skew_angle'] = skew_angle
            recommendations.append(f"Deskew image by {skew_angle:.1f}°")

        blur_score = self._detect_blur(gray)
        if blur_score < self.blur_threshold:
            issues.append(QualityIssue.BLUR)
            issue_details['blur_score'] = blur_score
            recommendations.append("Apply sharpening filter")

        contrast_score = self._detect_contrast(gray)
        if contrast_score < self.contrast_threshold:
            issues.append(QualityIssue.LOW_CONTRAST)
            issue_details['contrast_score'] = contrast_score
            recommendations.append("Enhance contrast with CLAHE")

        has_shadow, shadow_score = self._detect_shadow(gray)
        if has_shadow:
            issues.append(QualityIssue.SHADOW)
            issue_details['shadow_intensity'] = shadow_score
            recommendations.append("Remove shadow using background subtraction")

        noise_level = self._detect_noise(gray)
        if noise_level > 15.0:
            issues.append(QualityIssue.NOISE)
            issue_details['noise_level'] = noise_level
            recommendations.append("Apply denoising filter")

        has_perspective = self._detect_perspective_distortion(gray)
        if has_perspective:
            issues.append(QualityIssue.PERSPECTIVE_DISTORTION)
            issue_details['perspective_distortion'] = 1.0
            recommendations.append("Apply perspective correction")

        # Check resolution
        height, width = gray.shape
        if width < 800 or height < 600:
            issues.append(QualityIssue.LOW_RESOLUTION)
            issue_details['resolution'] = f"{width}x{height}"
            recommendations.append("Consider rescanning at higher resolution")

        # Calculate overall quality score
        quality_score = self._calculate_quality_score(
            skew_angle, blur_score, contrast_score,
            shadow_score, noise_level, has_perspective,
            width, height
        )

        should_preprocess = quality_score < self.quality_threshold

        return QualityAnalysisResult(
            quality_score=quality_score,
            issues=issues,
            issue_details=issue_details,
            recommendations=recommendations,
            should_preprocess=should_preprocess
        )

    def _detect_skew(self, gray: np.ndarray) -> float:
        """
        Detect skew angle using Hough line detection

        Returns:
            Skew angle in degrees (negative = counter-clockwise)
        """
        try:
            # Edge detection
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)

            # Hough line detection
            lines = cv2.HoughLinesP(
                edges, 1, np.pi/180, 100,
                minLineLength=100, maxLineGap=10
            )

            if lines is None or len(lines) == 0:
                return 0.0

            # Calculate angles
            angles = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                # Normalize to [-45, 45]
                if angle > 45:
                    angle -= 90
                elif angle < -45:
                    angle += 90
                angles.append(angle)

            # Return median angle (robust to outliers)
            if angles:
                return float(np.median(angles))
            return 0.0

        except Exception as e:
            # If detection fails, assume no skew
            return 0.0

    def _detect_blur(self, gray: np.ndarray) -> float:
        """
        Detect blur using Laplacian variance
        Higher value = sharper image

        Returns:
            Blur score (100+ is good, <100 is blurry)
        """
        try:
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            variance = laplacian.var()
            return float(variance)
        except:
            return 100.0  # Assume OK if detection fails

    def _detect_contrast(self, gray: np.ndarray) -> float:
        """
        Detect contrast using standard deviation
        Higher value = better contrast

        Returns:
            Contrast score (50+ is good)
        """
        try:
            return float(gray.std())
        except:
            return 50.0

    def _detect_shadow(self, gray: np.ndarray) -> Tuple[bool, float]:
        """
        Detect shadows using illumination analysis

        Returns:
            (has_shadow, shadow_intensity)
        """
        try:
            # Divide image into blocks
            h, w = gray.shape
            block_size = 50

            brightness_values = []
            for y in range(0, h - block_size, block_size):
                for x in range(0, w - block_size, block_size):
                    block = gray[y:y+block_size, x:x+block_size]
                    brightness_values.append(block.mean())

            if not brightness_values:
                return False, 0.0

            # Check variance in brightness
            brightness_std = np.std(brightness_values)
            brightness_range = max(brightness_values) - min(brightness_values)

            # High variance/range indicates uneven lighting (shadow)
            has_shadow = brightness_std > 25 or brightness_range > 80
            shadow_intensity = float(brightness_range)

            return has_shadow, shadow_intensity

        except:
            return False, 0.0

    def _detect_noise(self, gray: np.ndarray) -> float:
        """
        Detect noise level using high-frequency component analysis

        Returns:
            Noise level (0-100, higher = more noise)
        """
        try:
            # Apply Gaussian blur to get low-frequency component
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)

            # Subtract to get high-frequency (noise)
            noise = cv2.absdiff(gray, blurred)

            # Calculate noise level
            noise_level = float(noise.mean())
            return noise_level

        except:
            return 0.0

    def _detect_perspective_distortion(self, gray: np.ndarray) -> bool:
        """
        Detect perspective distortion by looking for document edges

        Returns:
            True if perspective distortion detected
        """
        try:
            # Edge detection
            edges = cv2.Canny(gray, 50, 150)

            # Find contours
            contours, _ = cv2.findContours(
                edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            if not contours:
                return False

            # Find largest contour (likely document boundary)
            largest_contour = max(contours, key=cv2.contourArea)

            # Approximate to polygon
            epsilon = 0.02 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)

            # If document boundary is not a rectangle, it's distorted
            # (should have 4 corners for a rectangular document)
            if len(approx) != 4:
                return True

            # Check if the 4 corners form a rectangle (vs parallelogram)
            # This is a simplified check - could be enhanced
            return False

        except:
            return False

    def _calculate_quality_score(
        self,
        skew_angle: float,
        blur_score: float,
        contrast_score: float,
        shadow_score: float,
        noise_level: float,
        has_perspective: bool,
        width: int,
        height: int
    ) -> float:
        """
        Calculate overall quality score (0-100)

        Weighted combination of all factors
        """
        score = 100.0

        # Skew penalty (max -15 points)
        skew_penalty = min(abs(skew_angle) * 3, 15)
        score -= skew_penalty

        # Blur penalty (max -20 points)
        if blur_score < 50:
            blur_penalty = 20
        elif blur_score < 100:
            blur_penalty = (100 - blur_score) / 5
        else:
            blur_penalty = 0
        score -= blur_penalty

        # Contrast penalty (max -15 points)
        if contrast_score < 30:
            contrast_penalty = 15
        elif contrast_score < 50:
            contrast_penalty = (50 - contrast_score) / 2
        else:
            contrast_penalty = 0
        score -= contrast_penalty

        # Shadow penalty (max -15 points)
        shadow_penalty = min(shadow_score / 10, 15)
        score -= shadow_penalty

        # Noise penalty (max -10 points)
        noise_penalty = min(noise_level / 2, 10)
        score -= noise_penalty

        # Perspective penalty (-15 points if detected)
        if has_perspective:
            score -= 15

        # Resolution penalty (max -10 points)
        if width < 600 or height < 400:
            score -= 10
        elif width < 800 or height < 600:
            score -= 5

        # Clamp to [0, 100]
        return max(0.0, min(100.0, score))

    def visualize_issues(self, image: np.ndarray, result: QualityAnalysisResult) -> np.ndarray:
        """
        Create visualization of detected issues

        Args:
            image: Original image
            result: Analysis result

        Returns:
            Image with issues highlighted
        """
        vis = image.copy()
        h, w = vis.shape[:2]

        # Add text overlay with issues
        y_offset = 30
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Quality score
        color = (0, 255, 0) if result.quality_score >= 70 else (0, 165, 255) if result.quality_score >= 50 else (0, 0, 255)
        cv2.putText(vis, f"Quality: {result.quality_score:.1f}/100",
                   (10, y_offset), font, 0.7, color, 2)
        y_offset += 30

        # Issues
        for issue in result.issues:
            cv2.putText(vis, f"- {issue.value}",
                       (10, y_offset), font, 0.5, (0, 0, 255), 1)
            y_offset += 25

        return vis


def quick_quality_check(image_path: str) -> QualityAnalysisResult:
    """
    Convenience function for quick quality check

    Args:
        image_path: Path to image file

    Returns:
        QualityAnalysisResult
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to load image: {image_path}")

    analyzer = ImageQualityAnalyzer()
    return analyzer.analyze(image)
