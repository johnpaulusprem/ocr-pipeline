"""
Engine Configuration Adapter
Implements Flow 6: Parameter Adaptation & Engine Interface from workflow diagrams
"""

import logging
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass
import numpy as np

# Import engine-specific types
from ..core.engines.tesseract_engine import OCRConfig, FieldType, TesseractOEM, TesseractPSM


class EngineConfigAdapter:
    """
    Adapts raw configuration dictionaries to proper engine method signatures.
    
    This solves the integration issue where orchestrator passes:
    engine.recognize_text(image, **config)  # Wrong - arbitrary kwargs
    
    But engines expect:
    engine.recognize_text(image, region_type=None, field_type=None, custom_config=None)
    """
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def adapt_tesseract_config(self, raw_config: Dict[str, Any], document_profile: Any = None) -> Tuple[Optional[str], Optional[FieldType], Optional[OCRConfig], Any]:
        """
        Convert Tesseract raw config to recognize_text parameters.

        Raw config format: {'oem': 1, 'psm': 6, 'language': 'eng', 'config_options': {}}
        Engine signature: recognize_text(image, region_type=None, field_type=None, custom_config=None, document_profile=None)

        Returns:
            Tuple of (region_type, field_type, custom_config, document_profile)
        """
        try:
            # Extract parameters from raw config
            oem = raw_config.get('oem', 1)
            psm = raw_config.get('psm', 6)
            language = raw_config.get('language', 'eng')
            config_options = raw_config.get('config_options', {})
            
            # Map OEM values to enum
            oem_mapping = {
                0: TesseractOEM.LEGACY_ONLY,
                1: TesseractOEM.NEURAL_NETS_LSTM_ONLY,
                2: TesseractOEM.LEGACY_PLUS_LSTM,
                3: TesseractOEM.DEFAULT
            }
            
            # Map PSM values to enum (using actual enum names)
            psm_mapping = {
                0: TesseractPSM.OSD_ONLY,
                1: TesseractPSM.AUTO_OSD,
                2: TesseractPSM.AUTO_ONLY,
                3: TesseractPSM.AUTO,
                4: TesseractPSM.SINGLE_COLUMN,
                5: TesseractPSM.SINGLE_VERTICAL_BLOCK,
                6: TesseractPSM.SINGLE_UNIFORM_BLOCK,
                7: TesseractPSM.SINGLE_TEXT_LINE,
                8: TesseractPSM.SINGLE_WORD,
                9: TesseractPSM.SINGLE_WORD_CIRCLE,
                10: TesseractPSM.SINGLE_CHARACTER,
                11: TesseractPSM.SPARSE_TEXT,
                12: TesseractPSM.SPARSE_TEXT_OSD,
                13: TesseractPSM.RAW_LINE_NO_SPACES
            }
            
            # Create OCRConfig object
            custom_config = OCRConfig(
                oem=oem_mapping.get(oem, TesseractOEM.NEURAL_NETS_LSTM_ONLY),
                psm=psm_mapping.get(psm, TesseractPSM.SINGLE_UNIFORM_BLOCK),
                language=language,
                custom_config=config_options
            )
            
            # Map PSM to region type for context
            region_type = self._psm_to_region_type(psm)
            
            # For now, default field type (could be enhanced later)
            field_type = FieldType.FREE_TEXT
            
            self.logger.debug(f"Adapted Tesseract config: region_type={region_type}, field_type={field_type}, config={custom_config}, has_profile={document_profile is not None}")

            return region_type, field_type, custom_config, document_profile

        except Exception as e:
            self.logger.error(f"Failed to adapt Tesseract config: {e}")
            # Return safe defaults
            return "document", FieldType.FREE_TEXT, OCRConfig(), None
    
    def adapt_easyocr_config(self, raw_config: Dict[str, Any]) -> Tuple[Optional[str], Optional[FieldType], Optional[Dict]]:
        """
        Convert EasyOCR raw config to recognize_text parameters.
        
        Raw config format: {'lang_list': ['en'], 'gpu': False, ...}
        Note: EasyOCR engine likely has different signature - need to check
        """
        try:
            # For now, create a compatible structure
            # The actual EasyOCR engine interface may need adjustment
            lang_list = raw_config.get('lang_list', ['en'])
            gpu = raw_config.get('gpu', False)
            
            region_type = "multilingual" if len(lang_list) > 1 else "single_language"
            field_type = FieldType.FREE_TEXT
            
            # Create config dict (since EasyOCR may not use OCRConfig dataclass)
            custom_config = {
                'lang_list': lang_list,
                'gpu': gpu,
                'model_storage_directory': raw_config.get('model_storage_directory'),
                'download_enabled': raw_config.get('download_enabled', True)
            }
            
            self.logger.debug(f"Adapted EasyOCR config: region_type={region_type}, config={custom_config}")
            
            return region_type, field_type, custom_config
            
        except Exception as e:
            self.logger.error(f"Failed to adapt EasyOCR config: {e}")
            return "document", FieldType.FREE_TEXT, {'lang_list': ['en'], 'gpu': False}
    
    def adapt_surya_config(self, raw_config: Dict[str, Any]) -> Tuple[Optional[str], Optional[bool], Optional[bool]]:
        """
        Convert Surya raw config to recognize_text parameters.

        Raw config format: {'region_bbox': None, 'detect_layout': True, 'reading_order': True, ...}

        Returns:
            Tuple of (region_bbox, detect_layout, reading_order)
        """
        try:
            region_bbox = raw_config.get('region_bbox', None)
            detect_layout = raw_config.get('detect_layout', True)
            reading_order = raw_config.get('reading_order', True)

            self.logger.debug(f"Adapted Surya config: region_bbox={region_bbox}, detect_layout={detect_layout}, reading_order={reading_order}")

            return region_bbox, detect_layout, reading_order

        except Exception as e:
            self.logger.error(f"Failed to adapt Surya config: {e}")
            return None, True, True
    
    def _psm_to_region_type(self, psm: int) -> str:
        """Map Tesseract PSM modes to region types."""
        psm_region_map = {
            0: "osd_only",
            1: "auto_osd", 
            2: "auto_only",
            3: "document",
            4: "single_column",
            5: "single_vertical_block",
            6: "single_uniform_block",
            7: "single_text_line",
            8: "single_word",
            9: "single_word_circle", 
            10: "single_character",
            11: "sparse_text",
            12: "sparse_text_osd",
            13: "raw_line_no_spaces"
        }
        return psm_region_map.get(psm, "document")
    
    def call_engine_with_adapted_config(
        self,
        engine_module: Any,
        engine_name: str,
        image: np.ndarray,
        raw_config: Dict[str, Any],
        document_profile: Any = None
    ) -> Dict[str, Any]:
        """
        Call engine with properly adapted configuration and convert result to dict.

        This is the main method that replaces the problematic:
        engine_module.recognize_text(image, **raw_config)

        Args:
            engine_module: OCR engine instance
            engine_name: Name of the engine ('tesseract', 'easyocr', etc.)
            image: Input image as numpy array
            raw_config: Raw configuration dictionary
            document_profile: DocumentProfile for intelligent PSM routing (NEW!)

        Returns:
            Dictionary with 'text' and 'confidence' keys expected by orchestrator
        """
        try:
            # Call engine with adapted configuration
            if engine_name.lower() == 'tesseract':
                region_type, field_type, custom_config, profile = self.adapt_tesseract_config(raw_config, document_profile)
                # Pass document_profile to enable intelligent PSM routing (CR-1 fix)
                ocr_result = engine_module.recognize_text(
                    image,
                    region_type=region_type,
                    field_type=field_type,
                    custom_config=custom_config,
                    document_profile=profile
                )
            
            elif engine_name.lower() == 'easyocr':
                region_type, field_type, custom_config = self.adapt_easyocr_config(raw_config)
                # EasyOCR uses different parameter names: region_bbox, auto_rotate
                auto_rotate = custom_config.get('auto_rotate', True)
                ocr_result = engine_module.recognize_text(image, region_bbox=None, auto_rotate=auto_rotate)
            
            elif engine_name.lower() == 'surya':
                region_bbox, detect_layout, reading_order = self.adapt_surya_config(raw_config)
                # Surya uses region_bbox, detect_layout, reading_order
                ocr_result = engine_module.recognize_text(image, region_bbox=region_bbox, detect_layout=detect_layout, reading_order=reading_order)
            
            else:
                self.logger.warning(f"Unknown engine type: {engine_name}, attempting direct call")
                ocr_result = engine_module.recognize_text(image)
            
            # Convert dataclass result to dictionary format expected by orchestrator
            return self._convert_result_to_dict(ocr_result, engine_name)
                
        except Exception as e:
            self.logger.error(f"Engine call failed for {engine_name}: {e}")
            raise
    
    def _convert_result_to_dict(self, ocr_result: Any, engine_name: str) -> Dict[str, Any]:
        """
        Convert engine-specific dataclass results to dictionary format expected by orchestrator.
        
        Args:
            ocr_result: Dataclass result from OCR engine (OCRResult, EasyOCRResult, SuryaResult)
            engine_name: Name of the engine for logging
            
        Returns:
            Dictionary with standardized keys: 'text', 'confidence', 'metadata'
        """
        try:
            if engine_name.lower() == 'tesseract':
                # OCRResult dataclass
                return {
                    'text': getattr(ocr_result, 'text', ''),
                    'confidence': getattr(ocr_result, 'confidence', 0.0),
                    'processing_time': getattr(ocr_result, 'processing_time', 0.0),
                    'word_count': len(getattr(ocr_result, 'text', '').split()),
                    'word_confidences': getattr(ocr_result, 'word_confidences', []),
                    'bbox': getattr(ocr_result, 'bbox', (0, 0, 0, 0)),
                    'word_bboxes': getattr(ocr_result, 'word_bboxes', []),
                    'config_used': getattr(ocr_result, 'config_used', None),
                    'metadata': getattr(ocr_result, 'metadata', {})
                }
            
            elif engine_name.lower() == 'easyocr':
                # EasyOCRResult dataclass
                full_text = getattr(ocr_result, 'full_text', '')
                detections = getattr(ocr_result, 'detections', [])
                
                # Calculate average confidence from detections
                avg_confidence = 0.0
                if detections:
                    total_confidence = sum(getattr(det, 'confidence', 0.0) for det in detections)
                    avg_confidence = total_confidence / len(detections)
                
                return {
                    'text': full_text,
                    'confidence': avg_confidence,
                    'processing_time': getattr(ocr_result, 'processing_time', 0.0),
                    'word_count': len(full_text.split()),
                    'detections': len(detections),
                    'orientation_info': getattr(ocr_result, 'orientation_info', {}),
                    'config_used': getattr(ocr_result, 'config_used', None),
                    'metadata': getattr(ocr_result, 'metadata', {})
                }
            
            elif engine_name.lower() == 'surya':
                # SuryaResult dataclass
                return {
                    'text': getattr(ocr_result, 'text', ''),
                    'confidence': getattr(ocr_result, 'confidence', 0.0),
                    'processing_time': getattr(ocr_result, 'processing_time', 0.0),
                    'word_count': len(getattr(ocr_result, 'text', '').split()),
                    'layout_detected': getattr(ocr_result, 'layout_detected', False),
                    'reading_order': getattr(ocr_result, 'reading_order', []),
                    'text_lines': getattr(ocr_result, 'text_lines', []),
                    'metadata': getattr(ocr_result, 'metadata', {})
                }
            
            else:
                # Generic fallback - try to extract basic fields
                self.logger.warning(f"Unknown engine result type for {engine_name}, using generic conversion")
                
                # Try common attribute names
                text = ''
                confidence = 0.0
                
                if hasattr(ocr_result, 'text'):
                    text = ocr_result.text
                elif hasattr(ocr_result, 'full_text'):
                    text = ocr_result.full_text
                elif isinstance(ocr_result, dict):
                    text = ocr_result.get('text', ocr_result.get('full_text', ''))
                
                if hasattr(ocr_result, 'confidence'):
                    confidence = ocr_result.confidence
                elif isinstance(ocr_result, dict):
                    confidence = ocr_result.get('confidence', 0.0)
                
                return {
                    'text': text,
                    'confidence': confidence,
                    'processing_time': getattr(ocr_result, 'processing_time', 0.0),
                    'word_count': len(text.split()),
                    'metadata': getattr(ocr_result, 'metadata', {}) if hasattr(ocr_result, 'metadata') else {}
                }
                
        except Exception as e:
            self.logger.error(f"Failed to convert result to dict for {engine_name}: {e}")
            # Return safe fallback
            return {
                'text': '',
                'confidence': 0.0,
                'processing_time': 0.0,
                'word_count': 0,
                'metadata': {},
                'error': str(e)
            }


# Global adapter instance
engine_adapter = EngineConfigAdapter()