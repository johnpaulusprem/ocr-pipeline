#!/usr/bin/env python3
"""
Test Utilities and Helper Functions

Common utilities for healthcare OCR testing:
- Image manipulation utilities
- Text comparison helpers
- Performance measurement tools
- Error simulation utilities
- Mock object generators
"""

import os
import time
import json
import hashlib
import tempfile
import functools
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Callable, Tuple
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import pytest
from contextlib import contextmanager


class ImageTestUtils:
    """Utilities for image manipulation and testing"""
    
    @staticmethod
    def create_test_image(width: int = 800, height: int = 600, 
                         background_color: str = 'white') -> Image.Image:
        """Create a basic test image"""
        return Image.new('RGB', (width, height), color=background_color)
    
    @staticmethod
    def add_text_to_image(image: Image.Image, text: str, 
                         position: Tuple[int, int] = (50, 50),
                         font_size: int = 16, color: str = 'black') -> Image.Image:
        """Add text to an image"""
        draw = ImageDraw.Draw(image)
        
        try:
            font = ImageFont.truetype("arial.ttf", font_size)
        except OSError:
            font = ImageFont.load_default()
        
        draw.text(position, text, font=font, fill=color)
        return image
    
    @staticmethod
    def add_noise_to_image(image: Image.Image, noise_level: float = 0.1) -> Image.Image:
        """Add noise to simulate scanning artifacts"""
        import random
        
        pixels = image.load()
        width, height = image.size
        
        for x in range(width):
            for y in range(height):
                if random.random() < noise_level:
                    # Add random noise
                    pixel = pixels[x, y]
                    if isinstance(pixel, tuple):
                        # RGB image
                        noise = tuple(
                            max(0, min(255, c + random.randint(-20, 20))) 
                            for c in pixel
                        )
                        pixels[x, y] = noise
                    else:
                        # Grayscale image
                        noise = max(0, min(255, pixel + random.randint(-20, 20)))
                        pixels[x, y] = noise
        
        return image
    
    @staticmethod
    def blur_image(image: Image.Image, blur_radius: float = 1.0) -> Image.Image:
        """Apply blur to simulate poor image quality"""
        return image.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    
    @staticmethod
    def skew_image(image: Image.Image, angle: float = 5.0) -> Image.Image:
        """Apply skew to simulate scanning issues"""
        # Simple rotation for skew simulation
        return image.rotate(angle, expand=True, fillcolor='white')
    
    @staticmethod
    def adjust_contrast(image: Image.Image, factor: float = 1.2) -> Image.Image:
        """Adjust image contrast"""
        from PIL import ImageEnhance
        enhancer = ImageEnhance.Contrast(image)
        return enhancer.enhance(factor)
    
    @staticmethod
    def adjust_brightness(image: Image.Image, factor: float = 1.1) -> Image.Image:
        """Adjust image brightness"""
        from PIL import ImageEnhance
        enhancer = ImageEnhance.Brightness(image)
        return enhancer.enhance(factor)
    
    @staticmethod
    def save_image_to_temp(image: Image.Image, suffix: str = '.png') -> Path:
        """Save image to temporary file and return path"""
        temp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        image.save(temp_file.name)
        return Path(temp_file.name)


class TextComparisonUtils:
    """Utilities for comparing OCR text results"""
    
    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalize text for comparison"""
        import re
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove leading/trailing whitespace
        text = text.strip()
        
        # Normalize common OCR errors
        corrections = {
            '0': 'o',  # Zero to letter O in some contexts
            '1': 'i',  # One to letter I in some contexts
            '5': 's',  # Five to letter S in some contexts
        }
        
        # Apply corrections carefully (context-dependent)
        # This is a simplified version
        return text
    
    @staticmethod
    def calculate_edit_distance(text1: str, text2: str) -> int:
        """Calculate Levenshtein edit distance"""
        if len(text1) < len(text2):
            return TextComparisonUtils.calculate_edit_distance(text2, text1)
        
        if len(text2) == 0:
            return len(text1)
        
        previous_row = list(range(len(text2) + 1))
        for i, c1 in enumerate(text1):
            current_row = [i + 1]
            for j, c2 in enumerate(text2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    @staticmethod
    def calculate_similarity(text1: str, text2: str) -> float:
        """Calculate similarity ratio between two texts"""
        distance = TextComparisonUtils.calculate_edit_distance(text1, text2)
        max_length = max(len(text1), len(text2))
        
        if max_length == 0:
            return 1.0
        
        return 1.0 - (distance / max_length)
    
    @staticmethod
    def extract_medical_terms(text: str) -> List[str]:
        """Extract medical terms from text"""
        import re
        
        # Common medical term patterns
        patterns = [
            r'\b\w+mg\b',       # Dosages like "10mg"
            r'\b\w+mcg\b',      # Micro dosages
            r'\b\w+ml\b',       # Volume measurements
            r'\b\w+/\w+\b',     # Ratios like "120/80"
            r'\bDr\.\s+\w+\b',  # Doctor names
        ]
        
        medical_terms = []
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            medical_terms.extend(matches)
        
        return medical_terms
    
    @staticmethod
    def validate_medical_format(text: str, format_type: str) -> bool:
        """Validate medical text format"""
        import re
        
        patterns = {
            'mrn': r'^MRN\d{6,10}$',
            'prescription_id': r'^RX\d{8,12}$',
            'npi': r'^\d{10}$',
            'dea': r'^[A-Z]{2}\d{7}$',
            'date': r'^\d{1,2}/\d{1,2}/\d{4}$',
            'phone': r'^\(\d{3}\)\s*\d{3}-\d{4}$',
            'dosage': r'^\d+(\.\d+)?\s*(mg|mcg|ml|g)$'
        }
        
        pattern = patterns.get(format_type.lower())
        if pattern:
            return bool(re.match(pattern, text.strip()))
        
        return False


class PerformanceTestUtils:
    """Utilities for performance testing and measurement"""
    
    @staticmethod
    @contextmanager
    def measure_time():
        """Context manager to measure execution time"""
        start_time = time.time()
        yield lambda: time.time() - start_time
        end_time = time.time()
    
    @staticmethod
    def measure_memory_usage(func: Callable) -> Tuple[Any, float]:
        """Measure memory usage of a function"""
        import psutil
        import gc
        
        # Force garbage collection before measurement
        gc.collect()
        
        # Get initial memory
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Execute function
        result = func()
        
        # Force garbage collection after execution
        gc.collect()
        
        # Get final memory
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_used = final_memory - initial_memory
        
        return result, memory_used
    
    @staticmethod
    def create_performance_report(metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Create a standardized performance report"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'metrics': metrics,
            'summary': {
                'total_time': metrics.get('total_time', 0),
                'peak_memory': metrics.get('peak_memory', 0),
                'avg_processing_time': metrics.get('avg_processing_time', 0)
            }
        }
        
        # Add performance grade
        total_time = metrics.get('total_time', 0)
        if total_time < 5:
            report['grade'] = 'Excellent'
        elif total_time < 10:
            report['grade'] = 'Good'
        elif total_time < 20:
            report['grade'] = 'Fair'
        else:
            report['grade'] = 'Poor'
        
        return report
    
    @staticmethod
    def benchmark_function(func: Callable, iterations: int = 10) -> Dict[str, float]:
        """Benchmark a function over multiple iterations"""
        times = []
        
        for _ in range(iterations):
            start_time = time.time()
            func()
            end_time = time.time()
            times.append(end_time - start_time)
        
        return {
            'min_time': min(times),
            'max_time': max(times),
            'avg_time': sum(times) / len(times),
            'total_time': sum(times),
            'iterations': iterations
        }


class ErrorSimulationUtils:
    """Utilities for simulating various error conditions"""
    
    @staticmethod
    def simulate_network_error(error_type: str = "timeout") -> Exception:
        """Simulate network-related errors"""
        error_types = {
            "timeout": TimeoutError("Connection timed out"),
            "connection_refused": ConnectionRefusedError("Connection refused"),
            "network_unreachable": OSError("Network is unreachable"),
            "dns_failure": OSError("Name resolution failed")
        }
        
        return error_types.get(error_type, Exception("Unknown network error"))
    
    @staticmethod
    def simulate_file_error(error_type: str = "not_found") -> Exception:
        """Simulate file-related errors"""
        error_types = {
            "not_found": FileNotFoundError("File not found"),
            "permission_denied": PermissionError("Permission denied"),
            "is_directory": IsADirectoryError("Is a directory"),
            "disk_full": OSError("No space left on device"),
            "corrupted": ValueError("File is corrupted or invalid")
        }
        
        return error_types.get(error_type, Exception("Unknown file error"))
    
    @staticmethod
    def simulate_memory_error() -> MemoryError:
        """Simulate memory-related errors"""
        return MemoryError("Unable to allocate memory")
    
    @staticmethod
    def create_corrupted_file(file_path: Path, corruption_type: str = "truncated"):
        """Create a corrupted file for testing"""
        if corruption_type == "truncated":
            # Create file with incomplete data
            with open(file_path, 'wb') as f:
                f.write(b"PNG\r\n\x1a\n")  # Incomplete PNG header
        
        elif corruption_type == "wrong_extension":
            # Create text file with image extension
            with open(file_path, 'w') as f:
                f.write("This is not an image file")
        
        elif corruption_type == "binary_garbage":
            # Create file with random binary data
            import random
            with open(file_path, 'wb') as f:
                garbage = bytes([random.randint(0, 255) for _ in range(1024)])
                f.write(garbage)


class MockObjectUtils:
    """Utilities for creating mock objects for testing"""
    
    @staticmethod
    def create_mock_ocr_result(text: str, confidence: float = 0.95) -> Dict[str, Any]:
        """Create a mock OCR result"""
        return {
            'text': text,
            'confidence': confidence,
            'processing_time': 2.5,
            'engine': 'tesseract',
            'word_confidences': [confidence] * len(text.split()),
            'bounding_boxes': [],
            'timestamp': datetime.now().isoformat()
        }
    
    @staticmethod
    def create_mock_api_response(status: str = "success", data: Any = None) -> Dict[str, Any]:
        """Create a mock API response"""
        return {
            'status': status,
            'timestamp': datetime.now().isoformat(),
            'data': data or {},
            'message': f"Operation {status}",
            'request_id': f"req_{int(time.time())}"
        }
    
    @staticmethod
    def create_mock_patient_data() -> Dict[str, Any]:
        """Create mock patient data"""
        return {
            'patient_id': 'P123456',
            'name': 'John Doe',
            'date_of_birth': '1980-01-15',
            'gender': 'Male',
            'mrn': 'MRN12345678',
            'address': '123 Test St, Test City, TC 12345',
            'phone': '(555) 123-4567',
            'email': 'john.doe@test.com'
        }
    
    @staticmethod
    def create_mock_prescription_data() -> Dict[str, Any]:
        """Create mock prescription data"""
        return {
            'prescription_id': 'RX123456789',
            'patient_id': 'P123456',
            'prescriber': 'Dr. Jane Smith',
            'medication': 'Lisinopril',
            'strength': '10mg',
            'quantity': '30',
            'directions': 'Take once daily',
            'refills': 2,
            'date_prescribed': datetime.now().strftime('%m/%d/%Y'),
            'npi': '1234567890',
            'dea': 'BS1234567'
        }


class ConfigTestUtils:
    """Utilities for testing configuration and settings"""
    
    @staticmethod
    def create_test_config(overrides: Dict[str, Any] = None) -> Dict[str, Any]:
        """Create test configuration with optional overrides"""
        default_config = {
            'ocr_engine': 'tesseract',
            'preprocessing': {
                'dpi_normalization': True,
                'skew_correction': True,
                'noise_reduction': True
            },
            'api': {
                'host': 'localhost',
                'port': 8000,
                'timeout': 30,
                'max_file_size': 50 * 1024 * 1024  # 50MB
            },
            'security': {
                'jwt_secret': 'test_secret_key',
                'token_expiry': 3600,
                'rate_limit': 100
            },
            'logging': {
                'level': 'INFO',
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            }
        }
        
        if overrides:
            # Deep merge overrides
            config = default_config.copy()
            for key, value in overrides.items():
                if isinstance(value, dict) and key in config:
                    config[key].update(value)
                else:
                    config[key] = value
            return config
        
        return default_config
    
    @staticmethod
    def validate_config(config: Dict[str, Any]) -> List[str]:
        """Validate configuration and return list of errors"""
        errors = []
        
        # Required sections
        required_sections = ['ocr_engine', 'preprocessing', 'api', 'security']
        for section in required_sections:
            if section not in config:
                errors.append(f"Missing required section: {section}")
        
        # API validation
        if 'api' in config:
            api_config = config['api']
            if 'port' in api_config and not (1 <= api_config['port'] <= 65535):
                errors.append("API port must be between 1 and 65535")
            
            if 'timeout' in api_config and api_config['timeout'] <= 0:
                errors.append("API timeout must be positive")
        
        # Security validation
        if 'security' in config:
            security_config = config['security']
            if 'jwt_secret' in security_config and len(security_config['jwt_secret']) < 8:
                errors.append("JWT secret must be at least 8 characters")
        
        return errors


class DataValidationUtils:
    """Utilities for validating healthcare data"""
    
    @staticmethod
    def validate_patient_data(patient_data: Dict[str, Any]) -> List[str]:
        """Validate patient data and return validation errors"""
        errors = []
        required_fields = ['patient_id', 'name', 'date_of_birth']
        
        for field in required_fields:
            if field not in patient_data or not patient_data[field]:
                errors.append(f"Missing required field: {field}")
        
        # Validate date format
        if 'date_of_birth' in patient_data:
            dob = patient_data['date_of_birth']
            try:
                datetime.strptime(dob, '%Y-%m-%d')
            except ValueError:
                errors.append("Invalid date of birth format (expected YYYY-MM-DD)")
        
        # Validate MRN format if present
        if 'mrn' in patient_data:
            mrn = patient_data['mrn']
            if not mrn.startswith('MRN') or len(mrn) < 9:
                errors.append("Invalid MRN format")
        
        return errors
    
    @staticmethod
    def validate_prescription_data(prescription_data: Dict[str, Any]) -> List[str]:
        """Validate prescription data and return validation errors"""
        errors = []
        required_fields = ['prescription_id', 'patient_id', 'medication', 'strength']
        
        for field in required_fields:
            if field not in prescription_data or not prescription_data[field]:
                errors.append(f"Missing required field: {field}")
        
        # Validate prescription ID format
        if 'prescription_id' in prescription_data:
            rx_id = prescription_data['prescription_id']
            if not rx_id.startswith('RX') or len(rx_id) < 10:
                errors.append("Invalid prescription ID format")
        
        # Validate refills
        if 'refills' in prescription_data:
            refills = prescription_data['refills']
            if not isinstance(refills, int) or refills < 0 or refills > 12:
                errors.append("Refills must be integer between 0 and 12")
        
        return errors
    
    @staticmethod
    def sanitize_phi(data: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize PHI from data for logging/testing"""
        sensitive_fields = ['name', 'ssn', 'date_of_birth', 'address', 'phone', 'email']
        sanitized = data.copy()
        
        for field in sensitive_fields:
            if field in sanitized:
                if field == 'name':
                    sanitized[field] = '*** ***'
                elif field == 'ssn':
                    sanitized[field] = '***-**-****'
                elif field == 'phone':
                    sanitized[field] = '(***) ***-****'
                elif field == 'email':
                    sanitized[field] = '***@***.***'
                else:
                    sanitized[field] = '***'
        
        return sanitized


# Decorator utilities for testing
def retry_on_failure(max_retries: int = 3, delay: float = 1.0):
    """Decorator to retry test functions on failure"""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        time.sleep(delay)
                    continue
            
            raise last_exception
        return wrapper
    return decorator


def timeout_test(seconds: float):
    """Decorator to add timeout to test functions"""
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            import signal
            
            def timeout_handler(signum, frame):
                raise TimeoutError(f"Test timed out after {seconds} seconds")
            
            # Set up timeout
            old_handler = signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(int(seconds))
            
            try:
                result = func(*args, **kwargs)
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, old_handler)
            
            return result
        return wrapper
    return decorator


if __name__ == "__main__":
    # Test utilities
    print("Testing image utilities...")
    img_utils = ImageTestUtils()
    test_img = img_utils.create_test_image()
    test_img = img_utils.add_text_to_image(test_img, "Test OCR Text")
    print("Image utilities working")
    
    print("Testing text comparison utilities...")
    text_utils = TextComparisonUtils()
    similarity = text_utils.calculate_similarity("hello world", "helo world")
    print(f"Text similarity: {similarity}")
    
    print("Testing performance utilities...")
    perf_utils = PerformanceTestUtils()
    
    def test_function():
        time.sleep(0.1)
        return "completed"
    
    benchmark = perf_utils.benchmark_function(test_function, iterations=3)
    print(f"Benchmark results: {benchmark}")
    
    print("All utilities working correctly!")