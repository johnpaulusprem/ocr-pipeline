"""
Concurrent processing support for OCR pipeline
Implements ProcessPoolExecutor for parallel document processing
"""

import logging
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed, TimeoutError
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
import os

logger = logging.getLogger(__name__)


@dataclass
class ProcessingResult:
    """Result from processing a single file"""
    file_path: str
    success: bool
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    processing_time: float = 0.0


class ConcurrentOCRProcessor:
    """
    Process multiple documents concurrently using ProcessPoolExecutor
    
    This class handles parallel processing of OCR documents to maximize
    throughput on multi-core systems.
    """
    
    def __init__(self, max_workers: Optional[int] = None,
                 timeout_per_file: int = 300,
                 use_cpu_percent: float = 0.75):
        """
        Initialize concurrent processor
        
        Args:
            max_workers: Maximum number of worker processes (None for auto)
            timeout_per_file: Timeout in seconds for processing each file
            use_cpu_percent: Percentage of CPU cores to use (0.0-1.0)
        """
        if max_workers is None:
            # Use a percentage of available CPU cores
            cpu_count = mp.cpu_count()
            max_workers = max(1, int(cpu_count * use_cpu_percent))
        
        self.max_workers = max_workers
        self.timeout_per_file = timeout_per_file
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'total_time': 0.0
        }
        
        logger.info(f"Initialized concurrent processor with {self.max_workers} workers")
    
    def process_batch(self, file_paths: List[Path],
                     processor_func: Optional[Callable] = None,
                     progress_callback: Optional[Callable] = None) -> List[ProcessingResult]:
        """
        Process multiple files concurrently
        
        Args:
            file_paths: List of file paths to process
            processor_func: Function to process each file (default: process_single)
            progress_callback: Optional callback for progress updates
            
        Returns:
            List of ProcessingResult objects
        """
        if not file_paths:
            return []
        
        if processor_func is None:
            processor_func = process_single_document
        
        results = []
        start_time = time.time()
        
        logger.info(f"Starting batch processing of {len(file_paths)} files")
        
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit all tasks
            future_to_file = {
                executor.submit(processor_func, str(file_path)): file_path
                for file_path in file_paths
            }
            
            # Process completed tasks
            completed = 0
            for future in as_completed(future_to_file):
                file_path = future_to_file[future]
                completed += 1
                
                try:
                    # Get result with timeout
                    result = future.result(timeout=self.timeout_per_file)
                    results.append(result)
                    
                    # Update stats
                    self.stats['total_processed'] += 1
                    if result.success:
                        self.stats['successful'] += 1
                    else:
                        self.stats['failed'] += 1
                    
                    # Progress callback
                    if progress_callback:
                        progress_callback(completed, len(file_paths), result)
                    
                    logger.info(f"Processed {file_path.name} ({completed}/{len(file_paths)})")
                    
                except TimeoutError:
                    error_msg = f"Timeout after {self.timeout_per_file}s"
                    results.append(ProcessingResult(
                        file_path=str(file_path),
                        success=False,
                        error=error_msg
                    ))
                    self.stats['failed'] += 1
                    logger.error(f"Timeout processing {file_path}: {error_msg}")
                    
                except Exception as e:
                    error_msg = str(e)
                    results.append(ProcessingResult(
                        file_path=str(file_path),
                        success=False,
                        error=error_msg
                    ))
                    self.stats['failed'] += 1
                    logger.error(f"Error processing {file_path}: {error_msg}")
        
        # Calculate total time
        self.stats['total_time'] = time.time() - start_time
        
        # Log summary
        logger.info(
            f"Batch processing complete: "
            f"{self.stats['successful']} successful, "
            f"{self.stats['failed']} failed, "
            f"total time: {self.stats['total_time']:.2f}s"
        )
        
        # Calculate throughput
        if self.stats['total_time'] > 0:
            throughput = len(file_paths) / self.stats['total_time']
            logger.info(f"Throughput: {throughput:.2f} files/second")
        
        return results
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        stats = self.stats.copy()
        
        # Calculate additional metrics
        if stats['total_processed'] > 0:
            stats['success_rate'] = stats['successful'] / stats['total_processed']
            stats['avg_time_per_file'] = stats['total_time'] / stats['total_processed']
        else:
            stats['success_rate'] = 0.0
            stats['avg_time_per_file'] = 0.0
        
        return stats
    
    def reset_stats(self):
        """Reset processing statistics"""
        self.stats = {
            'total_processed': 0,
            'successful': 0,
            'failed': 0,
            'total_time': 0.0
        }


def process_single_document(file_path: str) -> ProcessingResult:
    """
    Process a single document (runs in separate process) with proper temp file management
    
    This function is designed to be pickle-able for multiprocessing.
    It creates its own processor instance to avoid sharing state.
    
    Args:
        file_path: Path to document to process
        
    Returns:
        ProcessingResult object
    """
    from ...core.io_utils import temp_processing_context
    from pathlib import Path
    
    start_time = time.time()
    
    try:
        # Import here to avoid circular imports and ensure pickle-ability
        from ..pipeline.pipeline_orchestrator import HealthcarePipelineOrchestrator
        
        # Use temp processing context for safe processing
        with temp_processing_context(Path(file_path), prefix="worker_proc_") as (input_path, temp_work, temp_output):
            # Create processor instance (one per worker process)
            processor = HealthcarePipelineOrchestrator()
            
            # Process document with temp directory context
            result = processor.process_document(str(input_path))
            
            # Convert to dict for serialization
            result_dict = result.to_dict() if hasattr(result, 'to_dict') else dict(result)
            
            processing_time = time.time() - start_time
            
            return ProcessingResult(
                file_path=file_path,
                success=True,
                result=result_dict,
                processing_time=processing_time
            )
        # Temp directory automatically cleaned up here
        
    except Exception as e:
        processing_time = time.time() - start_time
        logger.error(f"Processing failed for {file_path}: {e}")
        
        return ProcessingResult(
            file_path=file_path,
            success=False,
            error=str(e),
            processing_time=processing_time
        )


class OCREnginePool:
    """
    Manage a pool of OCR engines for reuse across processes
    
    This implements the PERF-004 requirement for engine reuse.
    """
    
    _engines = {}
    
    @classmethod
    def get_engine(cls, worker_id: Optional[int] = None):
        """
        Get or create an OCR engine for the current worker
        
        Args:
            worker_id: Optional worker identifier
            
        Returns:
            OCR engine instance
        """
        if worker_id is None:
            # Use process ID as worker ID
            worker_id = os.getpid()
        
        if worker_id not in cls._engines:
            # Create new engine for this worker
            from ..ocr.text_extractor import TextExtractor
            cls._engines[worker_id] = TextExtractor()
            logger.debug(f"Created OCR engine for worker {worker_id}")
        
        return cls._engines[worker_id]
    
    @classmethod
    def cleanup(cls):
        """Clean up all cached engines"""
        cls._engines.clear()


def process_batch_with_progress(file_paths: List[Path],
                               output_dir: Optional[Path] = None,
                               max_workers: Optional[int] = None) -> Dict[str, Any]:
    """
    High-level function to process a batch of files with progress reporting
    
    Args:
        file_paths: List of files to process
        output_dir: Optional directory to save results
        max_workers: Number of worker processes
        
    Returns:
        Summary dictionary with results
    """
    
    def progress_callback(completed: int, total: int, result: ProcessingResult):
        """Progress callback function"""
        percent = (completed / total) * 100
        status = "✓" if result.success else "✗"
        print(f"[{completed}/{total}] {percent:.1f}% - {status} {Path(result.file_path).name}")
    
    # Create processor
    processor = ConcurrentOCRProcessor(max_workers=max_workers)
    
    # Process files
    results = processor.process_batch(
        file_paths,
        progress_callback=progress_callback
    )
    
    # Save results if output directory specified
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for result in results:
            if result.success and result.result:
                output_file = output_dir / f"{Path(result.file_path).stem}_result.json"
                
                # Use atomic write from io_utils
                from ...core.io_utils import atomic_write_json
                atomic_write_json(result.result, output_file)
    
    # Return summary
    stats = processor.get_stats()
    return {
        'stats': stats,
        'results': results,
        'output_dir': str(output_dir) if output_dir else None
    }


# Performance monitoring decorator
def with_performance_metrics(func):
    """
    Decorator to add performance metrics to processing functions
    
    Implements PERF-005 requirement for timing metrics.
    """
    from functools import wraps
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        
        try:
            result = func(*args, **kwargs)
            elapsed = time.perf_counter() - start_time
            
            logger.info(
                f"{func.__name__} completed in {elapsed:.3f}s "
                f"({1/elapsed:.2f} ops/sec)"
            )
            
            # Add metrics to result if it's a dict
            if isinstance(result, dict):
                result['_performance_metrics'] = {
                    'function': func.__name__,
                    'duration_seconds': elapsed,
                    'throughput_per_second': 1/elapsed if elapsed > 0 else 0
                }
            
            return result
            
        except Exception as e:
            elapsed = time.perf_counter() - start_time
            logger.error(f"{func.__name__} failed after {elapsed:.3f}s: {e}")
            raise
    
    return wrapper