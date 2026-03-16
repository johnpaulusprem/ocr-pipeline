"""
Multi-format document loader for healthcare documents.
Orchestrates input detection, PDF extraction, DPI normalization, and geometry processing.
"""

import logging
import time
from pathlib import Path
from typing import Union, List, Dict, Optional, Tuple
from dataclasses import dataclass
from PIL import Image
import tempfile
import shutil

from ..detectors.input_detector import InputTypeDetector, InputDetectionResult, InputFormat
from ..extraction.pdf_handler import PDFPageExtractor, PDFExtraction
from .dpi_normalizer import DPINormalizer, DPIEstimator, DPINormalizationResult
from .geometry_processor import GeometryProcessor, GeometryNormalization

from ...core.exceptions import (
    DocumentInvalidException, EngineFailureException,
    HealthcareOCRException, ConfigurationException
)
from ...core.io_utils import temp_directory, ensure_directory
from ...core.smart_temp_directory import SmartTempDirectory, ProcessingStage
from ...core.resource_manager import ResourceManager, CleanupEvent

logger = logging.getLogger(__name__)


@dataclass
class LoadedPage:
    """Single loaded and processed page"""
    page_number: int
    image: Image.Image
    original_path: Optional[Path]
    input_format: InputFormat
    original_dpi: int
    final_dpi: int
    processing_stats: Dict[str, float]
    metadata: Dict[str, any]


@dataclass
class DocumentIngestionResult:
    """Complete document ingestion result"""
    source_file: Path
    document_type: Optional[str]
    total_pages: int
    loaded_pages: List[LoadedPage]
    input_detection: InputDetectionResult
    processing_pipeline: List[str]
    total_processing_time: float
    success_rate: float
    quality_metrics: Dict[str, float]
    temp_directory: Optional[Path] = None
    smart_temp: Optional[SmartTempDirectory] = None
    cleanup_statistics: Optional[Dict[str, any]] = None

    def cleanup(self):
        """Clean up temporary files (legacy method)"""
        if self.smart_temp:
            # Use smart cleanup
            self.smart_temp.cleanup_all()
            self.cleanup_statistics = self.smart_temp.get_all_statistics()
        elif self.temp_directory and self.temp_directory.exists():
            # Fallback to legacy cleanup
            try:
                shutil.rmtree(self.temp_directory)
                logger.debug(f"Cleaned up temp directory: {self.temp_directory}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp directory: {e}")

    def cleanup_stage(self, stage: str) -> bool:
        """Clean up specific processing stage immediately"""
        if self.smart_temp:
            return self.smart_temp.cleanup_stage(stage)
        return False

    def get_cleanup_statistics(self) -> Dict[str, any]:
        """Get cleanup statistics"""
        if self.smart_temp:
            return self.smart_temp.get_all_statistics()
        return {}


class DocumentLoader:
    """
    Professional multi-format document loader for healthcare OCR.
    Handles PDFs, images, TIFF, and fax documents with optimal processing.
    """
    
    def __init__(self,
                 target_dpi: int = 300,
                 auto_orient: bool = True,
                 force_grayscale: bool = True,
                 enable_pdf_extraction: bool = True,
                 temp_dir: Optional[Path] = None,
                 enable_event_cleanup: bool = True):
        """
        Initialize document loader with processing components

        Args:
            target_dpi: Target DPI for normalization
            auto_orient: Enable automatic orientation correction
            force_grayscale: Convert all images to grayscale
            enable_pdf_extraction: Enable PDF page extraction
            temp_dir: Custom temporary directory
            enable_event_cleanup: Enable event-based cleanup (recommended)
        """
        self.target_dpi = target_dpi
        self.auto_orient = auto_orient
        self.force_grayscale = force_grayscale
        self.enable_pdf_extraction = enable_pdf_extraction
        self.temp_dir = temp_dir
        self.enable_event_cleanup = enable_event_cleanup

        # Initialize resource manager for event-based cleanup
        self.resource_manager = ResourceManager() if enable_event_cleanup else None

        # Initialize processing components
        try:
            self.input_detector = InputTypeDetector()
            self.dpi_normalizer = DPINormalizer(target_dpi=target_dpi)
            self.geometry_processor = GeometryProcessor(
                auto_orient=auto_orient,
                force_grayscale=force_grayscale
            )

            if enable_pdf_extraction:
                self.pdf_extractor = PDFPageExtractor(target_dpi=target_dpi)
            else:
                self.pdf_extractor = None

        except Exception as e:
            raise ConfigurationException(
                f"Failed to initialize document loader components: {str(e)}",
                context={"target_dpi": target_dpi}
            )

        logger.info(f"Document loader initialized: DPI={target_dpi}, "
                   f"orient={auto_orient}, grayscale={force_grayscale}, "
                   f"event_cleanup={enable_event_cleanup}")
    
    def load_document(self, 
                      file_path: Union[str, Path],
                      document_type: Optional[str] = None,
                      page_range: Optional[Tuple[int, int]] = None) -> DocumentIngestionResult:
        """
        Load and process a healthcare document
        
        Args:
            file_path: Path to document file
            document_type: Optional document type hint
            page_range: Optional page range (start, end) for PDFs
            
        Returns:
            DocumentIngestionResult with loaded and processed pages
            
        Raises:
            DocumentInvalidException: If document is invalid
            EngineFailureException: If processing fails
        """
        start_time = time.time()
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise DocumentInvalidException(
                f"Document file not found: {file_path}",
                context={"file_path": str(file_path)}
            )
        
        logger.info(f"Loading document: {file_path.name}")

        # Initialize smart temp directory for event-based cleanup
        smart_temp = None
        temp_dir = None

        try:
            # Step 1: Detect input type
            input_detection = self.input_detector.detect_input_type(file_path)
            logger.info(f"Detected: {input_detection.format.value} "
                       f"({input_detection.confidence:.2f} confidence)")

            # Step 2: Create temp workspace (smart or legacy)
            if self.enable_event_cleanup:
                smart_temp = SmartTempDirectory(
                    prefix="doc_load_",
                    resource_manager=self.resource_manager
                )
                temp_dir = smart_temp.get_stage_dir(ProcessingStage.INPUT.value)
                logger.debug(f"Using SmartTempDirectory: {smart_temp.base_dir}")
            else:
                if self.temp_dir:
                    temp_dir = ensure_directory(self.temp_dir / f"load_{int(time.time())}")
                else:
                    temp_dir = Path(tempfile.mkdtemp(prefix="doc_load_"))
                logger.debug(f"Using legacy temp directory: {temp_dir}")

            # Step 3: Extract pages based on format
            raw_pages = self._extract_pages(
                file_path, input_detection, temp_dir, page_range, smart_temp
            )

            # Cleanup extraction stage (extracted pages → move to preprocessing)
            if smart_temp:
                smart_temp.advance_stage(
                    ProcessingStage.EXTRACTED.value,
                    ProcessingStage.PREPROCESSED.value
                )
                logger.debug("✓ Cleaned up extraction stage")

            # Step 4: Process each page through the pipeline
            pipeline_steps = self._determine_pipeline(input_detection)

            loaded_pages = []
            processing_stats = {step: [] for step in pipeline_steps}

            for page_info in raw_pages:
                try:
                    processed_page = self._process_page(
                        page_info, pipeline_steps, document_type, processing_stats, smart_temp
                    )
                    loaded_pages.append(processed_page)

                except Exception as e:
                    logger.error(f"Failed to process page {page_info.get('page_number', '?')}: {e}")
                    # Continue with other pages
                    continue

            # Cleanup preprocessing stage
            if smart_temp:
                smart_temp.advance_stage(
                    ProcessingStage.PREPROCESSED.value,
                    ProcessingStage.OUTPUT.value
                )
                logger.debug("✓ Cleaned up preprocessing stage")

            # Step 5: Calculate final metrics
            total_time = time.time() - start_time
            success_rate = len(loaded_pages) / len(raw_pages) * 100 if raw_pages else 0

            quality_metrics = self._calculate_overall_quality_metrics(
                loaded_pages, processing_stats
            )

            result = DocumentIngestionResult(
                source_file=file_path,
                document_type=document_type,
                total_pages=len(raw_pages),
                loaded_pages=loaded_pages,
                input_detection=input_detection,
                processing_pipeline=pipeline_steps,
                total_processing_time=total_time,
                success_rate=success_rate,
                quality_metrics=quality_metrics,
                temp_directory=temp_dir if not smart_temp else smart_temp.base_dir,
                smart_temp=smart_temp
            )

            logger.info(f"Document loading complete: {len(loaded_pages)}/{len(raw_pages)} pages "
                       f"({success_rate:.1f}% success) in {total_time:.2f}s")

            # Log cleanup statistics
            if smart_temp:
                stats = smart_temp.get_all_statistics()
                logger.info(f"Cleanup stats: {stats['total_files']} files, "
                           f"{stats['total_size_mb']:.2f} MB remaining")

            return result
            
        except Exception as e:
            if isinstance(e, HealthcareOCRException):
                raise
            raise EngineFailureException(
                engine_name="document_loader",
                message=f"Document loading failed: {str(e)}",
                context={"file_path": str(file_path)}
            )
    
    def _extract_pages(self,
                      file_path: Path,
                      input_detection: InputDetectionResult,
                      temp_dir: Path,
                      page_range: Optional[Tuple[int, int]],
                      smart_temp: Optional[SmartTempDirectory] = None) -> List[Dict]:
        """Extract pages based on input format"""

        format_type = input_detection.format

        # Use appropriate extraction directory
        if smart_temp:
            extraction_dir = smart_temp.get_stage_dir(ProcessingStage.EXTRACTED.value)
        else:
            extraction_dir = temp_dir

        if format_type in [InputFormat.BORN_DIGITAL_PDF, InputFormat.SCANNED_PDF, InputFormat.FAX_PDF]:
            return self._extract_pdf_pages(file_path, extraction_dir, page_range)

        elif format_type == InputFormat.MULTIPAGE_TIFF:
            return self._extract_tiff_pages(file_path, extraction_dir)

        else:
            # Single image formats
            return self._extract_single_image(file_path, input_detection)
    
    def _extract_pdf_pages(self, 
                          file_path: Path, 
                          temp_dir: Path,
                          page_range: Optional[Tuple[int, int]]) -> List[Dict]:
        """Extract pages from PDF"""
        
        if not self.pdf_extractor:
            raise ConfigurationException("PDF extraction disabled but PDF document provided")
        
        try:
            pdf_extraction = self.pdf_extractor.extract_pages(
                file_path, temp_dir, page_range
            )
            
            pages = []
            for extracted_page in pdf_extraction.extracted_pages:
                pages.append({
                    'page_number': extracted_page.page_number,
                    'image_path': extracted_page.image_path,
                    'original_dpi': extracted_page.dpi,
                    'extraction_method': extracted_page.extraction_method,
                    'original_size': (extracted_page.original_width, extracted_page.original_height),
                    'extracted_size': (extracted_page.extracted_width, extracted_page.extracted_height)
                })
            
            return pages
            
        except Exception as e:
            raise EngineFailureException(
                engine_name="pdf_extractor",
                message=f"PDF page extraction failed: {str(e)}",
                context={"file_path": str(file_path)}
            )
    
    def _extract_tiff_pages(self, file_path: Path, temp_dir: Path) -> List[Dict]:
        """Extract pages from multi-page TIFF"""
        
        try:
            with Image.open(file_path) as img:
                pages = []
                page_num = 1
                
                while True:
                    try:
                        img.seek(page_num - 1)
                        
                        # Save page to temp directory
                        page_path = temp_dir / f"page_{page_num:04d}.png"
                        img.save(page_path, 'PNG')
                        
                        # Extract DPI if available
                        dpi = 300  # Default
                        if hasattr(img, 'info') and 'dpi' in img.info:
                            dpi_info = img.info['dpi']
                            if isinstance(dpi_info, (tuple, list)):
                                dpi = int(dpi_info[0])
                            else:
                                dpi = int(dpi_info)
                        
                        pages.append({
                            'page_number': page_num,
                            'image_path': page_path,
                            'original_dpi': dpi,
                            'extraction_method': 'pil_multipage',
                            'original_size': img.size,
                            'extracted_size': img.size
                        })
                        
                        page_num += 1
                        
                    except EOFError:
                        # End of pages
                        break
            
            logger.info(f"Extracted {len(pages)} pages from multi-page TIFF")
            return pages
            
        except Exception as e:
            raise EngineFailureException(
                engine_name="tiff_extractor",
                message=f"TIFF page extraction failed: {str(e)}",
                context={"file_path": str(file_path)}
            )
    
    def _extract_single_image(self, 
                             file_path: Path,
                             input_detection: InputDetectionResult) -> List[Dict]:
        """Handle single image files"""
        
        try:
            with Image.open(file_path) as img:
                # Extract DPI
                dpi = input_detection.dpi or 300
                
                return [{
                    'page_number': 1,
                    'image_path': file_path,
                    'original_dpi': dpi,
                    'extraction_method': 'direct_load',
                    'original_size': img.size,
                    'extracted_size': img.size
                }]
                
        except Exception as e:
            raise DocumentInvalidException(
                f"Failed to load image file: {str(e)}",
                context={"file_path": str(file_path)}
            )
    
    def _determine_pipeline(self, input_detection: InputDetectionResult) -> List[str]:
        """Determine processing pipeline based on input characteristics"""
        
        pipeline = []
        
        # Always apply DPI normalization
        pipeline.append('dpi_normalization')
        
        # Geometry processing for most document types
        pipeline.append('geometry_processing')
        
        # Additional steps based on input format and characteristics
        if input_detection.format in [InputFormat.CAMERA_PHONE, InputFormat.FAX_TIFF]:
            # These typically need more aggressive processing
            pipeline.insert(-1, 'orientation_correction')
        
        if input_detection.dpi and input_detection.dpi < 200:
            # Low DPI documents benefit from enhancement
            pipeline.insert(-1, 'quality_enhancement')
        
        return pipeline
    
    def _process_page(self,
                     page_info: Dict,
                     pipeline_steps: List[str],
                     document_type: Optional[str],
                     processing_stats: Dict[str, List[float]],
                     smart_temp: Optional[SmartTempDirectory] = None) -> LoadedPage:
        """Process a single page through the pipeline"""

        page_number = page_info['page_number']
        image_path = page_info['image_path']
        original_dpi = page_info['original_dpi']

        logger.debug(f"Processing page {page_number}: {pipeline_steps}")
        
        # Load image
        current_image = Image.open(image_path)
        step_stats = {}
        
        final_dpi = original_dpi
        
        for step in pipeline_steps:
            step_start = time.time()
            
            try:
                if step == 'dpi_normalization':
                    current_image, dpi_result = self.dpi_normalizer.normalize_dpi(
                        current_image, original_dpi, document_type
                    )
                    final_dpi = dpi_result.final_dpi
                    
                elif step == 'geometry_processing':
                    current_image, geo_result = self.geometry_processor.process_geometry(
                        current_image, document_type
                    )
                    
                elif step == 'orientation_correction':
                    # This is handled within geometry processing
                    pass
                    
                elif step == 'quality_enhancement':
                    # Placeholder for future quality enhancement
                    pass
                
                step_time = time.time() - step_start
                step_stats[step] = step_time
                processing_stats[step].append(step_time)
                
                logger.debug(f"Page {page_number} {step}: {step_time:.3f}s")
                
            except Exception as e:
                logger.error(f"Page {page_number} {step} failed: {e}")
                # Continue with remaining steps
                continue
        
        # Build metadata
        metadata = {
            'extraction_method': page_info['extraction_method'],
            'original_size': page_info['original_size'],
            'extracted_size': page_info.get('extracted_size', page_info['original_size']),
            'pipeline_stats': step_stats
        }
        
        return LoadedPage(
            page_number=page_number,
            image=current_image,
            original_path=Path(image_path) if isinstance(image_path, (str, Path)) else None,
            input_format=InputFormat.IMAGE_PNG,  # Processed format
            original_dpi=original_dpi,
            final_dpi=final_dpi,
            processing_stats=step_stats,
            metadata=metadata
        )
    
    def _calculate_overall_quality_metrics(self,
                                          loaded_pages: List[LoadedPage],
                                          processing_stats: Dict[str, List[float]]) -> Dict[str, float]:
        """Calculate overall quality metrics for the document"""
        
        if not loaded_pages:
            return {}
        
        metrics = {}
        
        try:
            # Average processing times
            for step, times in processing_stats.items():
                if times:
                    metrics[f'avg_{step}_time'] = sum(times) / len(times)
            
            # DPI consistency
            dpi_values = [page.final_dpi for page in loaded_pages]
            if dpi_values:
                metrics['dpi_std_dev'] = float(np.std(dpi_values))
                metrics['target_dpi_compliance'] = sum(
                    1 for dpi in dpi_values 
                    if abs(dpi - self.target_dpi) <= 50
                ) / len(dpi_values)
            
            # Size consistency
            sizes = [page.image.size for page in loaded_pages]
            if sizes:
                widths = [s[0] for s in sizes]
                heights = [s[1] for s in sizes]
                metrics['size_consistency'] = 1.0 - (
                    (max(widths) - min(widths)) / max(widths) +
                    (max(heights) - min(heights)) / max(heights)
                ) / 2
            
            # Overall quality score (0-1)
            metrics['overall_quality'] = min(1.0, (
                metrics.get('target_dpi_compliance', 0.5) * 0.4 +
                metrics.get('size_consistency', 0.5) * 0.3 +
                (1.0 if processing_stats else 0.0) * 0.3
            ))
            
        except Exception as e:
            logger.debug(f"Quality metrics calculation failed: {e}")
            metrics['overall_quality'] = 0.5  # Default
        
        return metrics
    
    def load_batch(self, 
                   file_paths: List[Union[str, Path]],
                   document_type: Optional[str] = None,
                   max_workers: int = 4) -> List[DocumentIngestionResult]:
        """
        Load multiple documents in batch
        
        Args:
            file_paths: List of document file paths
            document_type: Optional document type hint for all documents
            max_workers: Maximum number of concurrent workers
            
        Returns:
            List of DocumentIngestionResult objects
        """
        import concurrent.futures
        
        logger.info(f"Batch loading {len(file_paths)} documents with {max_workers} workers")
        
        results = []
        
        def load_single(file_path):
            try:
                return self.load_document(file_path, document_type)
            except Exception as e:
                logger.error(f"Batch load failed for {file_path}: {e}")
                return None
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_path = {
                executor.submit(load_single, path): path 
                for path in file_paths
            }
            
            for future in concurrent.futures.as_completed(future_to_path):
                result = future.result()
                if result:
                    results.append(result)
        
        success_count = len(results)
        logger.info(f"Batch loading complete: {success_count}/{len(file_paths)} successful")
        
        return results


def create_document_loader(target_dpi: int = 300,
                          auto_orient: bool = True,
                          force_grayscale: bool = True) -> DocumentLoader:
    """Factory function to create document loader"""
    return DocumentLoader(
        target_dpi=target_dpi,
        auto_orient=auto_orient,
        force_grayscale=force_grayscale
    )


# Fix missing import
import numpy as np