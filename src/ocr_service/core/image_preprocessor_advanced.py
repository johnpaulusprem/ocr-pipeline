"""
Advanced Image Preprocessing for OCR
Targeted fixes for specific quality issues
"""

import cv2
import numpy as np
from typing import List, Tuple
from .image_quality_analyzer import QualityIssue


class AdvancedImagePreprocessor:
    """
    Targeted preprocessing based on detected issues
    Only apply fixes that are needed
    """

    def __init__(self):
        pass

    def preprocess(self, image: np.ndarray, issues: List[QualityIssue]) -> np.ndarray:
        """
        Apply targeted preprocessing based on detected issues

        Args:
            image: Input image
            issues: List of detected quality issues

        Returns:
            Preprocessed image
        """
        processed = image.copy()

        # Apply fixes in optimal order
        # 1. Perspective correction (must be first)
        if QualityIssue.PERSPECTIVE_DISTORTION in issues:
            processed = self.correct_perspective(processed)

        # 2. Deskew
        if QualityIssue.SKEW in issues:
            processed = self.deskew(processed)

        # 3. Shadow removal
        if QualityIssue.SHADOW in issues:
            processed = self.remove_shadow(processed)

        # 4. Lighting/contrast
        if QualityIssue.POOR_LIGHTING in issues or QualityIssue.LOW_CONTRAST in issues:
            processed = self.enhance_contrast(processed)

        # 5. Noise reduction
        if QualityIssue.NOISE in issues:
            processed = self.denoise(processed)

        # 6. Sharpening (must be last)
        if QualityIssue.BLUR in issues:
            processed = self.sharpen(processed)

        return processed

    def correct_perspective(self, image: np.ndarray) -> np.ndarray:
        """
        Correct perspective distortion using document edge detection
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

            # Edge detection
            edges = cv2.Canny(gray, 50, 150)

            # Find contours
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                return image

            # Find largest contour
            largest_contour = max(contours, key=cv2.contourArea)

            # Approximate to polygon
            epsilon = 0.02 * cv2.arcLength(largest_contour, True)
            approx = cv2.approxPolyDP(largest_contour, epsilon, True)

            # If we have 4 points, apply perspective transform
            if len(approx) == 4:
                # Order points: top-left, top-right, bottom-right, bottom-left
                pts = approx.reshape(4, 2)
                rect = self._order_points(pts)

                # Compute destination points
                (tl, tr, br, bl) = rect
                widthA = np.linalg.norm(br - bl)
                widthB = np.linalg.norm(tr - tl)
                maxWidth = int(max(widthA, widthB))

                heightA = np.linalg.norm(tr - br)
                heightB = np.linalg.norm(tl - bl)
                maxHeight = int(max(heightA, heightB))

                dst = np.array([
                    [0, 0],
                    [maxWidth - 1, 0],
                    [maxWidth - 1, maxHeight - 1],
                    [0, maxHeight - 1]
                ], dtype="float32")

                # Apply perspective transform
                M = cv2.getPerspectiveTransform(rect, dst)
                warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
                return warped

            return image

        except Exception as e:
            print(f"Perspective correction failed: {e}")
            return image

    def _order_points(self, pts: np.ndarray) -> np.ndarray:
        """Order points as: top-left, top-right, bottom-right, bottom-left"""
        rect = np.zeros((4, 2), dtype="float32")

        # Top-left has smallest sum, bottom-right has largest sum
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        # Top-right has smallest diff, bottom-left has largest diff
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]

        return rect

    def deskew(self, image: np.ndarray) -> np.ndarray:
        """
        Deskew image using detected skew angle
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

            # Detect skew angle
            angle = self._detect_skew_angle(gray)

            if abs(angle) < 0.5:  # Skip if negligible
                return image

            # Rotate to deskew
            (h, w) = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)

            # Adjust bounds to avoid cropping
            cos = np.abs(M[0, 0])
            sin = np.abs(M[0, 1])
            new_w = int((h * sin) + (w * cos))
            new_h = int((h * cos) + (w * sin))
            M[0, 2] += (new_w / 2) - center[0]
            M[1, 2] += (new_h / 2) - center[1]

            rotated = cv2.warpAffine(image, M, (new_w, new_h),
                                    flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_REPLICATE)
            return rotated

        except Exception as e:
            print(f"Deskew failed: {e}")
            return image

    def _detect_skew_angle(self, gray: np.ndarray) -> float:
        """Detect skew angle for deskewing"""
        try:
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100,
                                   minLineLength=100, maxLineGap=10)

            if lines is None:
                return 0.0

            angles = []
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                if angle > 45:
                    angle -= 90
                elif angle < -45:
                    angle += 90
                angles.append(angle)

            return float(np.median(angles)) if angles else 0.0
        except:
            return 0.0

    def remove_shadow(self, image: np.ndarray) -> np.ndarray:
        """
        Remove shadows using illumination normalization
        """
        try:
            # Convert to LAB color space
            if len(image.shape) == 2:
                gray = image
            else:
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                gray = lab[:, :, 0]

            # Apply morphological operations to estimate background
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)

            # Subtract background
            normalized = cv2.divide(gray, background, scale=255)

            if len(image.shape) == 2:
                return normalized
            else:
                # Put back into LAB and convert to BGR
                lab[:, :, 0] = normalized
                return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        except Exception as e:
            print(f"Shadow removal failed: {e}")
            return image

    def enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        """
        Enhance contrast using CLAHE (Contrast Limited Adaptive Histogram Equalization)
        """
        try:
            if len(image.shape) == 2:
                # Grayscale
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                return clahe.apply(image)
            else:
                # Color - apply to L channel in LAB space
                lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)

                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                l = clahe.apply(l)

                lab = cv2.merge([l, a, b])
                return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        except Exception as e:
            print(f"Contrast enhancement failed: {e}")
            return image

    def denoise(self, image: np.ndarray) -> np.ndarray:
        """
        Remove noise using Non-local Means Denoising
        """
        try:
            if len(image.shape) == 2:
                return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
            else:
                return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
        except Exception as e:
            print(f"Denoising failed: {e}")
            return image

    def sharpen(self, image: np.ndarray) -> np.ndarray:
        """
        Sharpen image to improve text clarity
        """
        try:
            # Unsharp mask
            gaussian = cv2.GaussianBlur(image, (0, 0), 2.0)
            sharpened = cv2.addWeighted(image, 1.5, gaussian, -0.5, 0)
            return sharpened
        except Exception as e:
            print(f"Sharpening failed: {e}")
            return image

    def adaptive_threshold(self, image: np.ndarray) -> np.ndarray:
        """
        Apply adaptive thresholding for better binarization
        """
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

            # Adaptive Gaussian thresholding
            binary = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11, 2
            )
            return binary
        except Exception as e:
            print(f"Adaptive threshold failed: {e}")
            return image
