"""
Text extraction module using Tesseract OCR
"""

import pytesseract
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
from pathlib import Path
import json

from ...core.models import OCRResult, BoundingBox
from ...core.exceptions import OCRException
from ...core.config import config

logger = logging.getLogger(__name__)

class TextExtractor:
    """Handles text extraction using Tesseract OCR"""
    
    def __init__(self):
        self.config = config.ocr
        self.tesseract_config = self.config.tesseract_config
        
        # Verify Tesseract installation
        self._verify_tesseract()
    
    def _verify_tesseract(self):
        """Verify Tesseract is installed and accessible"""
        try:
            version = pytesseract.get_tesseract_version()
            logger.info(f"Tesseract version: {version}")
        except Exception as e:
            raise OCRException(f"Tesseract not found: {str(e)}")
    
    def extract_text(self, image: np.ndarray, language: str = 'eng') -> str:
        """
        Extract text from image using Tesseract
        
        Args:
            image: Preprocessed image
            language: OCR language code
            
        Returns:
            Extracted text
        """
        try:
            text = pytesseract.image_to_string(
                image,
                lang=language,
                config=self.tesseract_config
            )
            return text.strip()
            
        except Exception as e:
            logger.error(f"Text extraction failed: {str(e)}")
            raise OCRException(f"Failed to extract text: {str(e)}")
    
    def extract_data(self, image: np.ndarray, language: str = 'eng') -> Dict[str, Any]:
        """
        Extract detailed OCR data including confidence scores
        
        Args:
            image: Preprocessed image
            language: OCR language code
            
        Returns:
            Dictionary containing OCR data with confidence scores
        """
        try:
            data = pytesseract.image_to_data(
                image,
                lang=language,
                config=self.tesseract_config,
                output_type=pytesseract.Output.DICT
            )
            
            # Process and structure the data
            return self._process_ocr_data(data)
            
        except Exception as e:
            logger.error(f"Data extraction failed: {str(e)}")
            raise OCRException(f"Failed to extract OCR data: {str(e)}")
    
    def extract_with_coordinates(self, image: np.ndarray, language: str = 'eng') -> List[Dict[str, Any]]:
        """
        Extract text with bounding box coordinates
        
        Args:
            image: Preprocessed image
            language: OCR language code
            
        Returns:
            List of text blocks with coordinates
        """
        data = pytesseract.image_to_data(
            image,
            lang=language,
            config=self.tesseract_config,
            output_type=pytesseract.Output.DICT
        )
        
        results = []
        n_boxes = len(data['text'])
        
        for i in range(n_boxes):
            text = data['text'][i].strip()
            if text:
                confidence = int(data['conf'][i])
                if confidence > 0:  # Filter out low confidence
                    results.append({
                        'text': text,
                        'confidence': confidence,
                        'bbox': BoundingBox(
                            x=data['left'][i],
                            y=data['top'][i],
                            width=data['width'][i],
                            height=data['height'][i]
                        ),
                        'level': data['level'][i],
                        'page_num': data['page_num'][i] if 'page_num' in data else 1,
                        'block_num': data['block_num'][i],
                        'line_num': data['line_num'][i],
                        'word_num': data['word_num'][i]
                    })
        
        return results
    
    def extract_paragraphs(self, image: np.ndarray, language: str = 'eng') -> List[str]:
        """
        Extract text organized by paragraphs
        
        Args:
            image: Preprocessed image
            language: OCR language code
            
        Returns:
            List of paragraphs
        """
        # Use different PSM for paragraph detection
        config = '--oem 1 --psm 4'  # PSM 4: single column of text
        
        text = pytesseract.image_to_string(
            image,
            lang=language,
            config=config
        )
        
        # Split into paragraphs
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        return paragraphs
    
    def extract_lines(self, image: np.ndarray, language: str = 'eng') -> List[str]:
        """
        Extract text line by line
        
        Args:
            image: Preprocessed image
            language: OCR language code
            
        Returns:
            List of text lines
        """
        text = pytesseract.image_to_string(
            image,
            lang=language,
            config=self.tesseract_config
        )
        
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        return lines
    
    def calculate_confidence(self, image: np.ndarray, language: str = 'eng') -> float:
        """
        Calculate overall OCR confidence score
        
        Args:
            image: Preprocessed image
            language: OCR language code
            
        Returns:
            Average confidence score (0-100)
        """
        data = pytesseract.image_to_data(
            image,
            lang=language,
            config=self.tesseract_config,
            output_type=pytesseract.Output.DICT
        )
        
        confidences = []
        for i, conf in enumerate(data['conf']):
            if int(conf) > 0 and data['text'][i].strip():
                confidences.append(int(conf))
        
        if confidences:
            return sum(confidences) / len(confidences)
        
        return 0.0
    
    def _process_ocr_data(self, data: Dict[str, List]) -> Dict[str, Any]:
        """Process raw OCR data into structured format"""
        processed = {
            'text': '',
            'words': [],
            'lines': [],
            'blocks': [],
            'confidence': 0.0
        }
        
        current_line = []
        current_block = []
        last_line_num = -1
        last_block_num = -1
        confidences = []
        
        n_boxes = len(data['text'])
        
        for i in range(n_boxes):
            text = data['text'][i].strip()
            
            if text:
                conf = int(data['conf'][i])
                if conf > 0:
                    confidences.append(conf)
                    
                    word_data = {
                        'text': text,
                        'confidence': conf,
                        'left': data['left'][i],
                        'top': data['top'][i],
                        'width': data['width'][i],
                        'height': data['height'][i]
                    }
                    
                    processed['words'].append(word_data)
                    
                    # Group by lines
                    if data['line_num'][i] != last_line_num:
                        if current_line:
                            processed['lines'].append(' '.join(current_line))
                        current_line = [text]
                        last_line_num = data['line_num'][i]
                    else:
                        current_line.append(text)
                    
                    # Group by blocks
                    if data['block_num'][i] != last_block_num:
                        if current_block:
                            processed['blocks'].append('\n'.join(current_block))
                        current_block = []
                        last_block_num = data['block_num'][i]
        
        # Add remaining line and block
        if current_line:
            processed['lines'].append(' '.join(current_line))
        if current_block:
            processed['blocks'].append('\n'.join(current_block))
        
        # Calculate overall confidence
        if confidences:
            processed['confidence'] = sum(confidences) / len(confidences)
        
        # Combine all text
        processed['text'] = '\n'.join(processed['blocks'])
        
        return processed
    
    def detect_orientation(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Detect text orientation and script
        
        Args:
            image: Input image
            
        Returns:
            Orientation and script information
        """
        try:
            osd = pytesseract.image_to_osd(image)
            
            # Parse OSD output
            orientation_data = {}
            for line in osd.split('\n'):
                if ':' in line:
                    key, value = line.split(':', 1)
                    orientation_data[key.strip()] = value.strip()
            
            return orientation_data
            
        except Exception as e:
            logger.warning(f"Orientation detection failed: {str(e)}")
            return {}
    
    def extract_with_multiple_configs(self, image: np.ndarray, language: str = 'eng') -> Dict[str, str]:
        """
        Extract text using multiple Tesseract configurations optimized for medical prescriptions
        
        Args:
            image: Preprocessed image
            language: OCR language code
            
        Returns:
            Dictionary with different OCR approaches and their results
        """
        results = {}
        
        # Configuration for different document types
        configs = {
            'mixed_content': '--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:;-/()[]{}+ ',
            'prescription_form': '--oem 1 --psm 4 -c preserve_interword_spaces=1',
            'handwritten_mixed': '--oem 1 --psm 8 -c tessedit_char_blacklist=|@#$%^&*~`',
            'single_column': '--oem 1 --psm 4',
            'sparse_text': '--oem 1 --psm 11',
            'single_line': '--oem 1 --psm 7',
            'default_enhanced': '--oem 1 --psm 3 -c preserve_interword_spaces=1'
        }
        
        for config_name, config in configs.items():
            try:
                text = pytesseract.image_to_string(
                    image,
                    lang=language,
                    config=config
                ).strip()
                
                if text:  # Only add if we got some text
                    results[config_name] = text
                    
            except Exception as e:
                logger.warning(f"Config {config_name} failed: {str(e)}")
                
        return results
    
    def extract_prescription_data(self, image: np.ndarray, language: str = 'eng') -> Dict[str, Any]:
        """
        Specialized extraction for medical prescriptions with confidence scoring
        
        Args:
            image: Preprocessed image
            language: OCR language code
            
        Returns:
            Dictionary with extracted text and metadata
        """
        try:
            # Get detailed OCR data
            data = pytesseract.image_to_data(
                image,
                lang=language,
                config='--oem 1 --psm 6 -c preserve_interword_spaces=1',
                output_type=pytesseract.Output.DICT
            )
            
            # Process the data to reconstruct text with better formatting
            lines = {}
            words_by_line = {}
            
            n_boxes = len(data['text'])
            for i in range(n_boxes):
                if int(data['conf'][i]) > 30:  # Filter low confidence
                    line_num = data['line_num'][i]
                    block_num = data['block_num'][i]
                    text = data['text'][i].strip()
                    
                    if text:
                        line_key = f"{block_num}_{line_num}"
                        if line_key not in words_by_line:
                            words_by_line[line_key] = []
                            
                        words_by_line[line_key].append({
                            'text': text,
                            'left': data['left'][i],
                            'top': data['top'][i],
                            'conf': data['conf'][i]
                        })
            
            # Sort words by position and reconstruct lines
            reconstructed_lines = []
            for line_key in sorted(words_by_line.keys()):
                words = words_by_line[line_key]
                # Sort by horizontal position
                words.sort(key=lambda x: x['left'])
                line_text = ' '.join([w['text'] for w in words])
                avg_conf = sum([w['conf'] for w in words]) / len(words)
                
                reconstructed_lines.append({
                    'text': line_text,
                    'confidence': avg_conf,
                    'words': len(words)
                })
            
            # Sort lines by vertical position (top coordinate)
            if reconstructed_lines:
                full_text = '\n'.join([line['text'] for line in reconstructed_lines])
                avg_confidence = sum([line['confidence'] for line in reconstructed_lines]) / len(reconstructed_lines)
            else:
                full_text = ""
                avg_confidence = 0
                
            return {
                'text': full_text,
                'confidence': avg_confidence,
                'lines': reconstructed_lines,
                'total_words': sum([line['words'] for line in reconstructed_lines])
            }
            
        except Exception as e:
            logger.error(f"Prescription extraction failed: {str(e)}")
            return {
                'text': '',
                'confidence': 0,
                'lines': [],
                'total_words': 0
            }
    
    def find_best_ocr_result(self, image: np.ndarray, language: str = 'eng') -> Dict[str, Any]:
        """
        Try multiple OCR approaches and return the best result based on confidence and content length
        
        Args:
            image: Input image
            language: OCR language code
            
        Returns:
            Best OCR result with metadata
        """
        results = {}
        
        # Try multiple configurations
        config_results = self.extract_with_multiple_configs(image, language)
        
        for config_name, text in config_results.items():
            if text.strip():
                # Calculate a simple quality score
                word_count = len(text.split())
                char_count = len(text.strip())
                
                # Get confidence for this specific config
                try:
                    data = pytesseract.image_to_data(
                        image, lang=language,
                        config=self._get_config_string(config_name),
                        output_type=pytesseract.Output.DICT
                    )
                    
                    confidences = [int(conf) for conf in data['conf'] if int(conf) > 0]
                    avg_conf = sum(confidences) / len(confidences) if confidences else 0
                    
                except Exception:
                    avg_conf = 50  # Default confidence
                
                quality_score = (avg_conf * 0.6) + (min(word_count, 50) * 0.4)
                
                results[config_name] = {
                    'text': text,
                    'confidence': avg_conf,
                    'word_count': word_count,
                    'char_count': char_count,
                    'quality_score': quality_score
                }
        
        # Find best result
        if results:
            best_config = max(results.keys(), key=lambda k: results[k]['quality_score'])
            best_result = results[best_config]
            best_result['best_approach'] = best_config
            best_result['all_results'] = results
            return best_result
        
        return {
            'text': '',
            'confidence': 0,
            'word_count': 0,
            'char_count': 0,
            'quality_score': 0,
            'best_approach': 'none',
            'all_results': {}
        }
    
    def _get_config_string(self, config_name: str) -> str:
        """Get Tesseract config string for a given configuration name"""
        configs = {
            'mixed_content': '--oem 1 --psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.,:;-/()[]{}+ ',
            'prescription_form': '--oem 1 --psm 4 -c preserve_interword_spaces=1',
            'handwritten_mixed': '--oem 1 --psm 8 -c tessedit_char_blacklist=|@#$%^&*~`',
            'single_column': '--oem 1 --psm 4',
            'sparse_text': '--oem 1 --psm 11',
            'single_line': '--oem 1 --psm 7',
            'default_enhanced': '--oem 1 --psm 3 -c preserve_interword_spaces=1',
            # PATCH: Prescription-optimized configurations
            'prescription_no_dict': '--oem 1 --psm 4 -c preserve_interword_spaces=1 -c load_system_dawg=0 -c load_freq_dawg=0 --dpi 300',
            'forms_sparse': '--oem 1 --psm 11 -c preserve_interword_spaces=1 --dpi 300',
            'medical_branded': '--oem 1 --psm 6 -c load_system_dawg=0 -c load_freq_dawg=0 --dpi 300',
            'eng_best': '--oem 1 --psm 4 -l eng_best --dpi 300' if self._check_tessdata_best() else '--oem 1 --psm 4 -l eng --dpi 300'
        }
        return configs.get(config_name, self.tesseract_config)
    
    def _check_tessdata_best(self) -> bool:
        """Check if tessdata_best models are available"""
        try:
            # Try a quick test with eng_best
            import tempfile
            import cv2
            
            test_img = np.ones((50, 200), dtype=np.uint8) * 255
            cv2.putText(test_img, "TEST", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
            
            pytesseract.image_to_string(test_img, config='--oem 1 --psm 7 -l eng_best')
            return True
        except:
            return False