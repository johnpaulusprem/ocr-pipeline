"""Image quality analysis and preprocessing."""
import cv2
import numpy as np


def analyze_quality(image: np.ndarray, thresholds: dict = None) -> tuple[float, list[str]]:
    """Analyze image quality. Thresholds from config."""
    thresholds = thresholds or {}
    blur_threshold = thresholds.get("blur_laplacian_var", 100.0)
    contrast_threshold = thresholds.get("contrast_std", 50.0)
    min_height = thresholds.get("min_height", 600)
    min_width = thresholds.get("min_width", 800)

    issues = []
    score = 100.0
    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    )
    # Blur
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    if laplacian_var < blur_threshold:
        issues.append("blur")
        score -= min(20, (blur_threshold - laplacian_var) / 5)
    # Contrast
    std = gray.std()
    if std < contrast_threshold:
        issues.append("low_contrast")
        score -= min(15, (contrast_threshold - std) / 3.3)
    # Resolution
    h, w = gray.shape[:2]
    if h < min_height or w < min_width:
        issues.append("low_resolution")
        score -= 10
    # Skew detection
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10)
    if lines is not None and len(lines) > 5:
        angles = [np.degrees(np.arctan2(l[0][3] - l[0][1], l[0][2] - l[0][0])) for l in lines]
        median_angle = abs(np.median(angles))
        if median_angle > 3.0:
            issues.append("skew")
            score -= min(15, median_angle * 3)
    return max(0, score), issues


def choose_dpi(
    quality_score: float,
    has_handwriting: bool = False,
    clean_dpi: int = 200,
    poor_dpi: int = 300,
    threshold: float = 70,
) -> int:
    """Choose adaptive DPI. ALL values from config."""
    if has_handwriting or quality_score < threshold:
        return poor_dpi
    return clean_dpi


def preprocess_if_needed(
    image: np.ndarray, quality_threshold: float = 70
) -> np.ndarray:
    """Run preprocessing only if quality below threshold. Threshold from config."""
    score, issues = analyze_quality(image)
    if score >= quality_threshold:
        return image
    result = image.copy()
    if "skew" in issues:
        result = deskew(result)
    if "low_contrast" in issues:
        result = enhance_contrast(result)
    if "blur" in issues:
        result = denoise(result)
    return result


def deskew(image: np.ndarray) -> np.ndarray:
    """Correct skew in document images."""
    gray = (
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    )
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180, 100, minLineLength=100, maxLineGap=10
    )
    if lines is None:
        return image
    angles = [
        np.degrees(np.arctan2(l[0][3] - l[0][1], l[0][2] - l[0][0])) for l in lines
    ]
    angle = np.median(angles)
    if abs(angle) < 0.5:
        return image
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


def enhance_contrast(image: np.ndarray) -> np.ndarray:
    """Enhance contrast using CLAHE."""
    if len(image.shape) == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def denoise(image: np.ndarray) -> np.ndarray:
    """Remove noise from image."""
    if len(image.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    return cv2.fastNlMeansDenoising(image, None, 10, 7, 21)
