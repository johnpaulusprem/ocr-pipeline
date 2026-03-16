#!/usr/bin/env python3
"""
Parallel Document Processor for Multi-Page Documents

This module provides high-performance parallel processing capabilities for multi-page
documents including PDFs, TIFFs, and document collections. It implements intelligent
work distribution, memory management, and result aggregation for optimal performance.

Features:
- Concurrent page processing with thread/process pools
- Memory-aware chunking and load balancing
- Progress tracking and error handling
- Result aggregation and document reconstruction
- Support for various input formats (PDF, TIFF, image collections)
- Adaptive scheduling based on system resources
"""

import asyncio
import logging
import multiprocessing
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Callable, Tuple
from queue import Queue, Empty
import psutil
import numpy as np
from PIL import Image
import fitz  # PyMuPDF

from ...core.optimized_base import MemoryOptimizedImageManager, OptimizedOCRProcessor
from ..dynamic_orchestrator.core.orchestrator import OCROrchestrator, OrchestrationResult


class ProcessingMode(Enum):
    """Processing execution modes"""
    THREAD_POOL = "thread_pool"      # IO-bound tasks, shared memory
    PROCESS_POOL = "process_pool"    # CPU-bound tasks, isolated memory
    ASYNC_CONCURRENT = "async"       # Async/await based concurrency
    HYBRID = "hybrid"                # Adaptive thread/process selection


class DocumentType(Enum):
    """Supported multi-page document types"""
    PDF = "pdf"
    TIFF = "tiff"
    IMAGE_COLLECTION = "image_collection"
    MIXED = "mixed"


@dataclass
class ProcessingConfig:
    """Configuration for parallel document processing"""
    max_workers: Optional[int] = None           # Auto-detect based on CPU cores
    processing_mode: ProcessingMode = ProcessingMode.HYBRID
    chunk_size: int = 4                         # Pages per processing chunk
    memory_limit_mb: int = 2048                 # Memory limit per worker
    timeout_per_page: int = 120                 # Timeout per page in seconds
    enable_progress_tracking: bool = True       # Real-time progress updates
    preserve_page_order: bool = True            # Maintain original page order
    fail_fast: bool = False                     # Stop on first error
    temp_dir: Optional[Path] = None             # Temporary file directory

    def __post_init__(self):
        """Auto-configure based on system resources"""
        if self.max_workers is None:
            # Conservative approach: use 75% of available cores
            self.max_workers = max(1, int(multiprocessing.cpu_count() * 0.75))


@dataclass
class PageProcessingTask:
    """Individual page processing task"""
    document_id: str
    page_number: int
    page_path: Optional[Path] = None            # For pre-extracted pages
    page_data: Optional[bytes] = None           # For in-memory page data
    page_image: Optional[np.ndarray] = None     # For pre-loaded images
    metadata: Dict[str, Any] = field(default_factory=dict)
    priority: int = 0                           # Higher values = higher priority


@dataclass
class PageProcessingResult:
    """Result from processing a single page"""
    document_id: str
    page_number: int
    success: bool
    processing_time: float
    memory_used_mb: float
    result: Optional[OrchestrationResult] = None
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DocumentProcessingResult:
    """Complete result from processing a multi-page document"""
    document_id: str
    document_path: Path
    total_pages: int
    successful_pages: int
    failed_pages: int
    total_processing_time: float
    peak_memory_usage_mb: float
    page_results: List[PageProcessingResult]
    aggregated_text: str
    aggregated_confidence: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)


class ProgressTracker:
    """Thread-safe progress tracking for parallel processing"""

    def __init__(self, total_pages: int, enable_tracking: bool = True):
        self.total_pages = total_pages
        self.enable_tracking = enable_tracking
        self.completed_pages = 0
        self.failed_pages = 0
        self.start_time = time.time()
        self._lock = threading.Lock()
        self._callbacks: List[Callable] = []

    def add_callback(self, callback: Callable[[Dict], None]):
        """Add progress update callback"""
        self._callbacks.append(callback)

    def update_progress(self, success: bool = True, page_number: Optional[int] = None):
        """Update progress counters"""
        if not self.enable_tracking:
            return

        with self._lock:
            if success:
                self.completed_pages += 1
            else:
                self.failed_pages += 1

            elapsed_time = time.time() - self.start_time
            progress_data = {
                'total_pages': self.total_pages,
                'completed_pages': self.completed_pages,
                'failed_pages': self.failed_pages,
                'remaining_pages': self.total_pages - self.completed_pages - self.failed_pages,
                'progress_percentage': (self.completed_pages + self.failed_pages) / self.total_pages * 100,
                'elapsed_time': elapsed_time,
                'estimated_remaining_time': self._estimate_remaining_time(elapsed_time),
                'pages_per_second': (self.completed_pages + self.failed_pages) / elapsed_time if elapsed_time > 0 else 0,
                'current_page': page_number
            }

            # Notify callbacks
            for callback in self._callbacks:
                try:
                    callback(progress_data)
                except Exception as e:
                    logging.warning(f"Progress callback failed: {e}")

    def _estimate_remaining_time(self, elapsed_time: float) -> float:
        """Estimate remaining processing time"""
        completed_total = self.completed_pages + self.failed_pages
        if completed_total == 0:
            return 0

        rate = completed_total / elapsed_time
        remaining_pages = self.total_pages - completed_total
        return remaining_pages / rate if rate > 0 else 0

    def get_summary(self) -> Dict[str, Any]:
        """Get final processing summary"""
        with self._lock:
            elapsed_time = time.time() - self.start_time
            return {
                'total_pages': self.total_pages,
                'successful_pages': self.completed_pages,
                'failed_pages': self.failed_pages,
                'success_rate': self.completed_pages / self.total_pages if self.total_pages > 0 else 0,
                'total_time': elapsed_time,
                'average_time_per_page': elapsed_time / self.total_pages if self.total_pages > 0 else 0,
                'pages_per_second': self.total_pages / elapsed_time if elapsed_time > 0 else 0
            }


class DocumentExtractor:
    """Extract pages from multi-page documents"""

    def __init__(self, temp_dir: Optional[Path] = None):
        self.temp_dir = temp_dir or Path("temp_pages")
        self.temp_dir.mkdir(exist_ok=True)
        self.logger = logging.getLogger(__name__)

    def extract_pdf_pages(self, pdf_path: Path, dpi: int = 300) -> List[PageProcessingTask]:
        """Extract pages from PDF document"""
        tasks = []

        try:
            doc = fitz.open(str(pdf_path))
            document_id = pdf_path.stem

            for page_num in range(doc.page_count):
                page = doc[page_num]

                # Render page to image
                mat = fitz.Matrix(dpi / 72, dpi / 72)  # 72 is default DPI
                pix = page.get_pixmap(matrix=mat)
                img_data = pix.tobytes("png")

                # Create task
                task = PageProcessingTask(
                    document_id=document_id,
                    page_number=page_num + 1,
                    page_data=img_data,
                    metadata={
                        'original_path': str(pdf_path),
                        'dpi': dpi,
                        'page_width': pix.width,
                        'page_height': pix.height
                    }
                )
                tasks.append(task)

            doc.close()
            self.logger.info(f"Extracted {len(tasks)} pages from PDF: {pdf_path.name}")

        except Exception as e:
            self.logger.error(f"Failed to extract PDF pages from {pdf_path}: {e}")
            raise

        return tasks

    def extract_tiff_pages(self, tiff_path: Path) -> List[PageProcessingTask]:
        """Extract pages from multi-page TIFF"""
        tasks = []

        try:
            with Image.open(tiff_path) as img:
                document_id = tiff_path.stem
                page_num = 1

                try:
                    while True:
                        # Convert to RGB if needed
                        if img.mode != 'RGB':
                            page_img = img.convert('RGB')
                        else:
                            page_img = img.copy()

                        # Convert to numpy array
                        img_array = np.array(page_img)

                        task = PageProcessingTask(
                            document_id=document_id,
                            page_number=page_num,
                            page_image=img_array,
                            metadata={
                                'original_path': str(tiff_path),
                                'image_mode': img.mode,
                                'image_size': img.size
                            }
                        )
                        tasks.append(task)

                        # Move to next page
                        img.seek(page_num)
                        page_num += 1

                except EOFError:
                    # End of TIFF pages
                    pass

            self.logger.info(f"Extracted {len(tasks)} pages from TIFF: {tiff_path.name}")

        except Exception as e:
            self.logger.error(f"Failed to extract TIFF pages from {tiff_path}: {e}")
            raise

        return tasks

    def create_image_collection_tasks(self, image_paths: List[Path]) -> List[PageProcessingTask]:
        """Create tasks from collection of image files"""
        tasks = []
        document_id = f"collection_{int(time.time())}"

        for idx, img_path in enumerate(sorted(image_paths)):
            task = PageProcessingTask(
                document_id=document_id,
                page_number=idx + 1,
                page_path=img_path,
                metadata={
                    'original_path': str(img_path),
                    'collection_size': len(image_paths)
                }
            )
            tasks.append(task)

        self.logger.info(f"Created {len(tasks)} tasks from image collection")
        return tasks

    def cleanup_temp_files(self):
        """Clean up temporary files"""
        try:
            for file in self.temp_dir.glob("*"):
                file.unlink()
            self.temp_dir.rmdir()
        except Exception as e:
            self.logger.warning(f"Failed to cleanup temp files: {e}")


class ParallelDocumentProcessor:
    """
    High-performance parallel processor for multi-page documents

    Supports concurrent processing of document pages with intelligent
    work distribution, memory management, and result aggregation.
    """

    def __init__(self, config: Optional[ProcessingConfig] = None):
        """Initialize parallel document processor"""
        self.config = config or ProcessingConfig()
        self.logger = logging.getLogger(__name__)

        # Initialize components
        self.memory_manager = MemoryOptimizedImageManager()
        self.extractor = DocumentExtractor(self.config.temp_dir)
        self.ocr_orchestrator = OCROrchestrator()

        # Resource monitoring
        self.initial_memory = psutil.virtual_memory().used
        self.peak_memory_usage = 0

        self.logger.info(f"ParallelDocumentProcessor initialized with {self.config.max_workers} workers")

    async def process_document(self,
                             document_path: Union[str, Path],
                             progress_callback: Optional[Callable] = None) -> DocumentProcessingResult:
        """
        Process a multi-page document with parallel processing

        Args:
            document_path: Path to the document (PDF, TIFF, or directory of images)
            progress_callback: Optional callback for progress updates

        Returns:
            DocumentProcessingResult with aggregated results
        """
        document_path = Path(document_path)
        start_time = time.time()

        try:
            self.logger.info(f"Starting parallel processing of: {document_path.name}")

            # Extract pages and create processing tasks
            tasks = await self._extract_document_pages(document_path)

            if not tasks:
                raise ValueError(f"No pages extracted from document: {document_path}")

            # Initialize progress tracker
            progress_tracker = ProgressTracker(
                total_pages=len(tasks),
                enable_tracking=self.config.enable_progress_tracking
            )

            if progress_callback:
                progress_tracker.add_callback(progress_callback)

            # Process pages in parallel
            page_results = await self._process_pages_parallel(tasks, progress_tracker)

            # Aggregate results
            result = await self._aggregate_results(
                document_path, tasks, page_results, start_time
            )

            # Cleanup
            self.extractor.cleanup_temp_files()

            self.logger.info(
                f"Completed processing {document_path.name}: "
                f"{result.successful_pages}/{result.total_pages} pages successful, "
                f"total time: {result.total_processing_time:.2f}s"
            )

            return result

        except Exception as e:
            self.logger.error(f"Document processing failed: {e}")
            raise

    async def _extract_document_pages(self, document_path: Path) -> List[PageProcessingTask]:
        """Extract pages from document based on type"""

        if document_path.is_dir():
            # Directory of images
            image_extensions = {'.png', '.jpg', '.jpeg', '.tiff', '.tif', '.bmp'}
            image_files = [
                f for f in document_path.glob("*")
                if f.suffix.lower() in image_extensions
            ]
            return self.extractor.create_image_collection_tasks(image_files)

        elif document_path.suffix.lower() == '.pdf':
            # PDF document
            return self.extractor.extract_pdf_pages(document_path)

        elif document_path.suffix.lower() in {'.tiff', '.tif'}:
            # Multi-page TIFF
            return self.extractor.extract_tiff_pages(document_path)

        else:
            raise ValueError(f"Unsupported document type: {document_path.suffix}")

    async def _process_pages_parallel(self,
                                    tasks: List[PageProcessingTask],
                                    progress_tracker: ProgressTracker) -> List[PageProcessingResult]:
        """Process pages using parallel execution"""

        # Choose processing mode
        if self.config.processing_mode == ProcessingMode.HYBRID:
            processing_mode = self._select_optimal_processing_mode(tasks)
        else:
            processing_mode = self.config.processing_mode

        self.logger.info(f"Using processing mode: {processing_mode.value}")

        # Execute based on selected mode
        if processing_mode == ProcessingMode.PROCESS_POOL:
            return await self._process_with_process_pool(tasks, progress_tracker)
        elif processing_mode == ProcessingMode.THREAD_POOL:
            return await self._process_with_thread_pool(tasks, progress_tracker)
        elif processing_mode == ProcessingMode.ASYNC_CONCURRENT:
            return await self._process_with_async(tasks, progress_tracker)
        else:
            raise ValueError(f"Unsupported processing mode: {processing_mode}")

    def _select_optimal_processing_mode(self, tasks: List[PageProcessingTask]) -> ProcessingMode:
        """Select optimal processing mode based on system resources and task characteristics"""

        # System resources
        cpu_count = multiprocessing.cpu_count()
        available_memory_gb = psutil.virtual_memory().available / (1024**3)

        # Task characteristics
        task_count = len(tasks)
        estimated_memory_per_task = 256  # MB estimate

        # Decision logic
        if task_count > cpu_count * 2 and available_memory_gb > 4:
            # Many tasks, sufficient memory - use process pool for CPU isolation
            return ProcessingMode.PROCESS_POOL
        elif available_memory_gb < 2:
            # Limited memory - use thread pool for shared memory
            return ProcessingMode.THREAD_POOL
        else:
            # Balanced approach - use async for IO efficiency
            return ProcessingMode.ASYNC_CONCURRENT

    async def _process_with_process_pool(self,
                                       tasks: List[PageProcessingTask],
                                       progress_tracker: ProgressTracker) -> List[PageProcessingResult]:
        """Process pages using process pool executor"""

        results = []
        failed_tasks = []

        with ProcessPoolExecutor(max_workers=self.config.max_workers) as executor:
            # Submit all tasks
            future_to_task = {
                executor.submit(self._process_single_page_worker, task): task
                for task in tasks
            }

            # Collect results as they complete
            for future in as_completed(future_to_task, timeout=self.config.timeout_per_page * len(tasks)):
                task = future_to_task[future]

                try:
                    result = future.result()
                    results.append(result)
                    progress_tracker.update_progress(True, task.page_number)

                except Exception as e:
                    self.logger.error(f"Page {task.page_number} processing failed: {e}")

                    error_result = PageProcessingResult(
                        document_id=task.document_id,
                        page_number=task.page_number,
                        success=False,
                        processing_time=0,
                        memory_used_mb=0,
                        error_message=str(e)
                    )
                    results.append(error_result)
                    failed_tasks.append(task)
                    progress_tracker.update_progress(False, task.page_number)

                    if self.config.fail_fast:
                        break

        return results

    async def _process_with_thread_pool(self,
                                      tasks: List[PageProcessingTask],
                                      progress_tracker: ProgressTracker) -> List[PageProcessingResult]:
        """Process pages using thread pool executor"""

        results = []

        with ThreadPoolExecutor(max_workers=self.config.max_workers) as executor:
            # Submit all tasks
            futures = []
            for task in tasks:
                future = executor.submit(self._process_single_page_sync, task)
                futures.append((future, task))

            # Collect results
            for future, task in futures:
                try:
                    result = future.result(timeout=self.config.timeout_per_page)
                    results.append(result)
                    progress_tracker.update_progress(True, task.page_number)

                except Exception as e:
                    self.logger.error(f"Page {task.page_number} processing failed: {e}")

                    error_result = PageProcessingResult(
                        document_id=task.document_id,
                        page_number=task.page_number,
                        success=False,
                        processing_time=0,
                        memory_used_mb=0,
                        error_message=str(e)
                    )
                    results.append(error_result)
                    progress_tracker.update_progress(False, task.page_number)

        return results

    async def _process_with_async(self,
                                tasks: List[PageProcessingTask],
                                progress_tracker: ProgressTracker) -> List[PageProcessingResult]:
        """Process pages using async/await concurrency"""

        semaphore = asyncio.Semaphore(self.config.max_workers)

        async def process_with_semaphore(task: PageProcessingTask) -> PageProcessingResult:
            async with semaphore:
                try:
                    result = await self._process_single_page_async(task)
                    progress_tracker.update_progress(True, task.page_number)
                    return result
                except Exception as e:
                    self.logger.error(f"Page {task.page_number} processing failed: {e}")
                    progress_tracker.update_progress(False, task.page_number)
                    return PageProcessingResult(
                        document_id=task.document_id,
                        page_number=task.page_number,
                        success=False,
                        processing_time=0,
                        memory_used_mb=0,
                        error_message=str(e)
                    )

        # Execute all tasks concurrently
        results = await asyncio.gather(
            *[process_with_semaphore(task) for task in tasks],
            return_exceptions=False
        )

        return results

    def _process_single_page_worker(self, task: PageProcessingTask) -> PageProcessingResult:
        """Worker function for process pool execution"""
        # This runs in a separate process, so we need a new orchestrator instance
        orchestrator = OCROrchestrator()
        return self._process_single_page_sync_internal(task, orchestrator)

    def _process_single_page_sync(self, task: PageProcessingTask) -> PageProcessingResult:
        """Synchronous page processing for thread pool"""
        return self._process_single_page_sync_internal(task, self.ocr_orchestrator)

    def _process_single_page_sync_internal(self,
                                         task: PageProcessingTask,
                                         orchestrator: OCROrchestrator) -> PageProcessingResult:
        """Internal synchronous page processing"""
        start_time = time.time()
        memory_before = psutil.Process().memory_info().rss / 1024 / 1024  # MB

        try:
            # Prepare input for OCR
            if task.page_path:
                # Process from file path
                input_data = task.page_path
            elif task.page_data:
                # Process from byte data
                temp_path = self.extractor.temp_dir / f"page_{task.document_id}_{task.page_number}.png"
                temp_path.write_bytes(task.page_data)
                input_data = temp_path
            elif task.page_image is not None:
                # Process from numpy array
                temp_path = self.extractor.temp_dir / f"page_{task.document_id}_{task.page_number}.png"
                Image.fromarray(task.page_image).save(temp_path)
                input_data = temp_path
            else:
                raise ValueError("No valid input data for page processing")

            # Run OCR processing synchronously
            # Note: We need to adapt the async method to sync
            import asyncio
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                ocr_result = loop.run_until_complete(
                    orchestrator.process_document(input_data)
                )
            finally:
                loop.close()

            processing_time = time.time() - start_time
            memory_after = psutil.Process().memory_info().rss / 1024 / 1024  # MB
            memory_used = max(0, memory_after - memory_before)

            return PageProcessingResult(
                document_id=task.document_id,
                page_number=task.page_number,
                success=ocr_result.success,
                processing_time=processing_time,
                memory_used_mb=memory_used,
                result=ocr_result,
                metadata={
                    'confidence': ocr_result.confidence_score,
                    'text_length': len(ocr_result.final_text),
                    'engines_used': ocr_result.selected_engines
                }
            )

        except Exception as e:
            processing_time = time.time() - start_time
            return PageProcessingResult(
                document_id=task.document_id,
                page_number=task.page_number,
                success=False,
                processing_time=processing_time,
                memory_used_mb=0,
                error_message=str(e)
            )

    async def _process_single_page_async(self, task: PageProcessingTask) -> PageProcessingResult:
        """Asynchronous page processing"""
        start_time = time.time()
        memory_before = psutil.Process().memory_info().rss / 1024 / 1024  # MB

        try:
            # Prepare input for OCR
            if task.page_path:
                input_data = task.page_path
            elif task.page_data:
                temp_path = self.extractor.temp_dir / f"page_{task.document_id}_{task.page_number}.png"
                temp_path.write_bytes(task.page_data)
                input_data = temp_path
            elif task.page_image is not None:
                temp_path = self.extractor.temp_dir / f"page_{task.document_id}_{task.page_number}.png"
                Image.fromarray(task.page_image).save(temp_path)
                input_data = temp_path
            else:
                raise ValueError("No valid input data for page processing")

            # Process with OCR orchestrator
            ocr_result = await self.ocr_orchestrator.process_document(input_data)

            processing_time = time.time() - start_time
            memory_after = psutil.Process().memory_info().rss / 1024 / 1024  # MB
            memory_used = max(0, memory_after - memory_before)

            return PageProcessingResult(
                document_id=task.document_id,
                page_number=task.page_number,
                success=ocr_result.success,
                processing_time=processing_time,
                memory_used_mb=memory_used,
                result=ocr_result,
                metadata={
                    'confidence': ocr_result.confidence_score,
                    'text_length': len(ocr_result.final_text),
                    'engines_used': ocr_result.selected_engines
                }
            )

        except Exception as e:
            processing_time = time.time() - start_time
            return PageProcessingResult(
                document_id=task.document_id,
                page_number=task.page_number,
                success=False,
                processing_time=processing_time,
                memory_used_mb=0,
                error_message=str(e)
            )

    async def _aggregate_results(self,
                               document_path: Path,
                               tasks: List[PageProcessingTask],
                               page_results: List[PageProcessingResult],
                               start_time: float) -> DocumentProcessingResult:
        """Aggregate page results into document result"""

        # Sort results by page number if order preservation is enabled
        if self.config.preserve_page_order:
            page_results.sort(key=lambda r: r.page_number)

        # Calculate statistics
        successful_results = [r for r in page_results if r.success]
        failed_results = [r for r in page_results if not r.success]

        total_processing_time = time.time() - start_time
        peak_memory = max([r.memory_used_mb for r in page_results], default=0)

        # Aggregate text and confidence
        aggregated_text = ""
        total_confidence = 0
        confidence_count = 0

        for result in page_results:
            if result.success and result.result:
                if aggregated_text:
                    aggregated_text += "\n\n"  # Page separator
                aggregated_text += f"--- Page {result.page_number} ---\n"
                aggregated_text += result.result.final_text

                total_confidence += result.result.confidence_score
                confidence_count += 1

        aggregated_confidence = total_confidence / confidence_count if confidence_count > 0 else 0

        # Collect errors
        errors = [r.error_message for r in failed_results if r.error_message]

        return DocumentProcessingResult(
            document_id=document_path.stem,
            document_path=document_path,
            total_pages=len(tasks),
            successful_pages=len(successful_results),
            failed_pages=len(failed_results),
            total_processing_time=total_processing_time,
            peak_memory_usage_mb=peak_memory,
            page_results=page_results,
            aggregated_text=aggregated_text,
            aggregated_confidence=aggregated_confidence,
            metadata={
                'processing_mode': self.config.processing_mode.value,
                'max_workers': self.config.max_workers,
                'average_page_time': sum(r.processing_time for r in page_results) / len(page_results),
                'pages_per_second': len(page_results) / total_processing_time if total_processing_time > 0 else 0
            },
            errors=errors
        )

    def cleanup(self):
        """Cleanup resources"""
        try:
            self.extractor.cleanup_temp_files()
            if hasattr(self.ocr_orchestrator, 'shutdown'):
                asyncio.create_task(self.ocr_orchestrator.shutdown())
        except Exception as e:
            self.logger.warning(f"Cleanup failed: {e}")


# Factory function for easy instantiation
def create_parallel_processor(
    max_workers: Optional[int] = None,
    processing_mode: ProcessingMode = ProcessingMode.HYBRID,
    memory_limit_mb: int = 2048,
    enable_progress_tracking: bool = True
) -> ParallelDocumentProcessor:
    """
    Factory function to create a parallel document processor with common configurations
    """
    config = ProcessingConfig(
        max_workers=max_workers,
        processing_mode=processing_mode,
        memory_limit_mb=memory_limit_mb,
        enable_progress_tracking=enable_progress_tracking
    )

    return ParallelDocumentProcessor(config)