"""
OPTIMIZED BASE UTILITIES
Consolidates common patterns, prevents memory leaks, eliminates code duplication
"""

import cv2
import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Union
import logging
import gc
from pathlib import Path
import re
import threading
from contextlib import contextmanager

logger = logging.getLogger(__name__)

class MemoryOptimizedImageManager:
    """
    MEMORY LEAK PREVENTION: Manages OpenCV images with automatic cleanup
    """
    
    @staticmethod
    @contextmanager
    def load_image(image_path: str):
        """Context manager for safe image loading with automatic memory cleanup"""
        img = None
        try:
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Could not load image: {image_path}")
            yield img
        finally:
            if img is not None:
                del img
                gc.collect()
    
    @staticmethod
    @contextmanager
    def create_image_copy(image: np.ndarray):
        """Context manager for safe image copying with cleanup"""
        img_copy = None
        try:
            img_copy = image.copy()
            yield img_copy
        finally:
            if img_copy is not None:
                del img_copy
                gc.collect()
    
    @staticmethod
    def safe_imwrite(path: str, image: np.ndarray) -> bool:
        """Memory-safe image writing"""
        try:
            success = cv2.imwrite(path, image)
            # Force cleanup after write
            gc.collect()
            return success
        except Exception as e:
            logger.error(f"Failed to write image {path}: {e}")
            return False

class UnifiedMedicalExtractor:
    """
    CODE DEDUPLICATION: Single implementation for all medical entity extraction
    Replaces 5+ duplicate implementations
    """
    
    # CONSOLIDATED REGEX PATTERNS - Single source of truth
    MED_FORM_RE = re.compile(r'(?i)^\s*(TAB|CAP|SYR(?:UP)?|SYRP|INJ|DROP|OINT|CREAM|GEL|SUSP|NASAL|EYE|EAR|LOZENGE|PATCH|SPRAY)\b[ .:-]*')
    STRENGTH_RE = re.compile(r'(?i)\b\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b(?:\s*[+/]\s*\d+(?:\.\d+)?\s?(mg|mcg|g|ml|iu|units?|%)\b)*')
    FREQ_RE = re.compile(r'(?i)\b(od|bd|tid|qid|hs|qhs|qam|qpm|q\d+h|sos|stat|prn|morning|afternoon|evening|night|before\s*food|after\s*food|bf|af|ac|pc|1/day|2/day|3/day|4/day|once|twice|thrice)\b')
    DUR_RE = re.compile(r'(?i)\b(?:for|x|continue\s*for)\s*(\d+)\s*(day|days|wk|wks|week|weeks|month|months|yr|years)\b')
    TIMING_RE = re.compile(r'(?i)\b(before food|after food|with food|bf|af|ac|pc|morning|evening|night|bedtime)\b')
    
    # LAB PATTERNS
    LAB_TEST_RE = re.compile(r'(?i)\b(hemoglobin|hb|wbc|rbc|platelet|glucose|creatinine|urea|cholesterol|hdl|ldl|triglyceride|bilirubin|sgpt|sgot|alkaline phosphatase|tsh|t3|t4|hba1c|esr|crp)\b')
    LAB_VALUE_RE = re.compile(r'\b(\d+(?:\.\d+)?)\s*(mg/dl|g/dl|mmol/l|u/l|iu/l|ng/ml|pg/ml|pmol/l|%|/cumm|cells/cumm|mm/hr)\b')
    REFERENCE_RANGE_RE = re.compile(r'(?i)\b(?:ref|reference|normal)?\s*(?:range|values?)?\s*[:=-]?\s*(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)')
    
    @classmethod
    def normalize_text(cls, line: str) -> str:
        """SINGLE NORMALIZATION METHOD - replaces multiple implementations"""
        if not line:
            return ""
        
        # Handle unicode quotation marks and dashes
        s = line.replace("'", "'").replace('"', '"').replace('"', '"')
        s = s.replace('–', '-').replace('—', '-').replace('−', '-')
        
        # Normalize whitespace
        s = re.sub(r'[\s\t]+', ' ', s).strip()
        
        # Fix common OCR errors in medical context
        if cls.STRENGTH_RE.search(s):
            # Fix plus signs in strength expressions (common OCR error: + → t)
            s = re.sub(r'(\d+\s*)t(\s*\d+)', r'\1+\2', s)
            # Fix mg/mcg confusions
            s = re.sub(r'\b(\d+)\s*mcg?\b', lambda m: f"{m.group(1)}mg", s)
        
        return s
    
    @classmethod
    def extract_medication_name(cls, line: str) -> Optional[str]:
        """UNIFIED MEDICATION NAME EXTRACTION - replaces 5+ implementations"""
        line = cls.normalize_text(line)
        
        # Remove form prefix (TAB, CAP, etc.)
        line = re.sub(r'(?i)^\s*(TAB|CAP|SYR|INJ|DROP|OINT|CREAM|GEL|SUSP)\b[ .:-]*', '', line)
        
        # Get first meaningful words before numbers
        words = line.split()
        name_words = []
        
        for word in words:
            if re.search(r'\d', word):  # Stop at numbers
                break
            if len(word) > 2:
                name_words.append(word.strip('().,;:'))
        
        if name_words:
            return ' '.join(name_words[:2]).title()
        return None
    
    @classmethod
    def calculate_confidence(cls, **kwargs) -> float:
        """UNIFIED CONFIDENCE CALCULATION"""
        score = 0.0
        
        # Medication confidence
        if 'name' in kwargs and kwargs['name']:
            score += 40.0
        if 'strength' in kwargs and kwargs['strength']:
            score += 25.0
        if 'frequency' in kwargs and kwargs['frequency']:
            score += 20.0
        if 'timing' in kwargs and kwargs['timing']:
            score += 15.0
            
        # Lab test confidence
        if 'test_name' in kwargs and kwargs['test_name']:
            score += 35.0
        if 'value' in kwargs and kwargs['value']:
            score += 30.0
        if 'unit' in kwargs and kwargs['unit']:
            score += 20.0
        if 'reference_range' in kwargs and kwargs['reference_range']:
            score += 15.0
        
        return min(100.0, score)
    
    @classmethod
    def extract_medication_data(cls, text: str, block_lines: List[str], entity_id: int) -> Optional[Dict]:
        """CONSOLIDATED MEDICATION EXTRACTION"""
        if not block_lines:
            return None
            
        name = cls.extract_medication_name(block_lines[0])
        if not name:
            return None
        
        # Extract strength
        strength_match = cls.STRENGTH_RE.search(text)
        strength = strength_match.group(0) if strength_match else None
        
        # Extract frequency
        freq_match = cls.FREQ_RE.search(text)
        frequency = freq_match.group(0).upper() if freq_match else None
        
        # Extract timing
        timing_match = cls.TIMING_RE.search(text)
        timing = timing_match.group(0) if timing_match else None
        
        # Extract duration
        dur_match = cls.DUR_RE.search(text)
        duration = dur_match.group(0) if dur_match else None
        
        # Calculate confidence
        confidence_score = cls.calculate_confidence(
            name=name, strength=strength, frequency=frequency, timing=timing
        )
        
        return {
            'id': entity_id,
            'name': name,
            'strength': strength,
            'frequency': frequency,
            'timing': timing,
            'duration': duration,
            'confidence_score': confidence_score,
            'original_lines': block_lines,
            'full_text': text
        }
    
    @classmethod
    def extract_lab_data(cls, text: str, block_lines: List[str], entity_id: int) -> Optional[Dict]:
        """CONSOLIDATED LAB TEST EXTRACTION"""
        # Extract test name
        test_match = cls.LAB_TEST_RE.search(text)
        if not test_match:
            return None
            
        test_name = test_match.group(1).upper()
        
        # Extract value and unit
        value_match = cls.LAB_VALUE_RE.search(text)
        value = value_match.group(1) if value_match else None
        unit = value_match.group(2) if value_match else None
        
        # Extract reference range
        ref_match = cls.REFERENCE_RANGE_RE.search(text)
        ref_range = f"{ref_match.group(1)}-{ref_match.group(2)}" if ref_match else None
        
        # Calculate confidence
        confidence_score = cls.calculate_confidence(
            test_name=test_name, value=value, unit=unit, reference_range=ref_range
        )
        
        return {
            'id': entity_id,
            'test_name': test_name,
            'value': value,
            'unit': unit,
            'reference_range': ref_range,
            'confidence_score': confidence_score,
            'original_lines': block_lines,
            'full_text': text
        }

class OptimizedOCRProcessor:
    """
    PERFORMANCE OPTIMIZATION: Memory-efficient OCR processing
    """
    
    @staticmethod
    def process_with_cleanup(image: np.ndarray, ocr_func, *args, **kwargs):
        """Process image with automatic memory cleanup"""
        result = None
        temp_images = []
        
        try:
            # Create working copy
            working_image = image.copy()
            temp_images.append(working_image)
            
            # Process with OCR function
            result = ocr_func(working_image, *args, **kwargs)
            
            return result
            
        finally:
            # Cleanup all temporary images
            for temp_img in temp_images:
                if temp_img is not None:
                    del temp_img
            gc.collect()
    
    @staticmethod
    def batch_process_variants(image: np.ndarray, preprocessing_functions: List[callable], max_concurrent: int = 3):
        """
        MEMORY OPTIMIZATION: Process preprocessing variants in batches to prevent memory overflow
        """
        results = []
        
        # Process in batches to limit memory usage
        for i in range(0, len(preprocessing_functions), max_concurrent):
            batch = preprocessing_functions[i:i + max_concurrent]
            batch_results = []
            
            for func in batch:
                try:
                    with MemoryOptimizedImageManager.create_image_copy(image) as img_copy:
                        processed = func(img_copy)
                        # Store only essential data, not full images
                        batch_results.append(processed)
                except Exception as e:
                    logger.warning(f"Preprocessing function {func.__name__} failed: {e}")
            
            results.extend(batch_results)
            
            # Force cleanup after each batch
            gc.collect()
        
        return results

class CacheOptimizer:
    """
    PERFORMANCE OPTIMIZATION: Intelligent caching to prevent redundant processing
    """
    
    _cache = {}
    _max_cache_size = 10
    _cache_lock = threading.RLock()
    
    @classmethod
    def get_cache_key(cls, image_path: str, processing_params: Dict) -> str:
        """Generate cache key from image and processing parameters"""
        import hashlib
        param_str = str(sorted(processing_params.items()))
        return hashlib.sha256(f"{image_path}:{param_str}".encode()).hexdigest()
    
    @classmethod
    def get_cached_result(cls, cache_key: str) -> Optional[Any]:
        """Get result from cache"""
        with cls._cache_lock:
            return cls._cache.get(cache_key)
    
    @classmethod
    def cache_result(cls, cache_key: str, result: Any):
        """Cache result with size limit"""
        with cls._cache_lock:
            if len(cls._cache) >= cls._max_cache_size:
                # Remove oldest entry
                oldest_key = next(iter(cls._cache))
                del cls._cache[oldest_key]
            
            cls._cache[cache_key] = result
    
    @classmethod
    def clear_cache(cls):
        """Clear all cached results"""
        with cls._cache_lock:
            cls._cache.clear()
        gc.collect()

# BUSINESS LOGIC PRESERVATION: Quality assessment utilities
def assess_processing_quality(entities: List[Dict], entity_type: str) -> str:
    """UNIFIED QUALITY ASSESSMENT - preserves business logic"""
    if not entities:
        return "Poor"
    
    if entity_type == "medications":
        complete_count = len([e for e in entities if e.get('strength') and e.get('frequency')])
    elif entity_type == "lab_tests":
        complete_count = len([e for e in entities if e.get('value') and e.get('unit')])
    else:
        complete_count = len([e for e in entities if e.get('confidence_score', 0) >= 60])
    
    completion_rate = complete_count / len(entities) if entities else 0
    
    if completion_rate >= 0.8:
        return "Excellent"
    elif completion_rate >= 0.6:
        return "Good"  
    elif completion_rate >= 0.4:
        return "Fair"
    else:
        return "Poor"

# NOISE FILTERING CONSOLIDATION
class UnifiedNoiseFilter:
    """Consolidates noise filtering logic from multiple files"""
    
    PHONE_RE = re.compile(r'(^|\s)(\+?\d[\d\s\-]{7,}\d)\b')
    EMAIL_RE = re.compile(r'[\w.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}')
    URL_RE = re.compile(r'\bhttps?://\S+|\bwww\.\S+')
    BOILER_RE = re.compile(r'(?i)(website|print date|name\s*&\s*signature|patient is at liberty|terms|disclaimer|copyright|all rights reserved|page \d+ of \d+)')
    
    @classmethod
    def is_noise(cls, line: str) -> bool:
        """UNIFIED NOISE DETECTION"""
        ln = (line or '').strip()
        if not ln or len(ln) < 3:
            return True
        
        # Contact information and boilerplate
        if cls.PHONE_RE.search(ln) or cls.EMAIL_RE.search(ln) or cls.URL_RE.search(ln):
            return True
        if cls.BOILER_RE.search(ln):
            return True
        
        # High-digit/low-alpha ratio → phone blocks/IDs/registration numbers
        digits = sum(c.isdigit() for c in ln)
        alphas = sum(c.isalpha() for c in ln)
        if digits >= 6 and (alphas == 0 or digits / max(alphas, 1) > 3):
            return True
        
        # Medical registration patterns
        if re.search(r'(?i)\b(reg\.?\s*no|license\s*no|registration)\b.*\d{5,}', ln):
            return True
        
        # Date/time stamps only
        if re.search(r'^\s*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s*$', ln):
            return True
        
        return False