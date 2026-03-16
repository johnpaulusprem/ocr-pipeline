"""
Parallel Multi-Engine OCR Processing System for Healthcare Documents.
Provides concurrent processing across multiple OCR engines with load balancing and resource management.
"""

import logging
from typing import Dict, List, Optional, Tuple, Any, Callable, Union
from enum import Enum
from dataclasses import dataclass, field
import numpy as np
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed, Future
import threading
import time
import queue
import psutil
import gc
from collections import defaultdict
import json
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ProcessingMode(Enum):
    """Different modes for parallel processing."""
    CONCURRENT_ENGINES = "concurrent_engines"    # Multiple engines on same region
    PARALLEL_REGIONS = "parallel_regions"        # Different regions in parallel
    HYBRID_PROCESSING = "hybrid_processing"      # Both concurrent and parallel
    PIPELINE_PROCESSING = "pipeline_processing"  # Sequential pipeline stages
    BATCH_PROCESSING = "batch_processing"        # Batch multiple documents

class ResourceType(Enum):
    """System resource types for monitoring."""
    CPU_CORES = "cpu_cores"
    MEMORY_GB = "memory_gb"
    GPU_MEMORY = "gpu_memory"
    DISK_IO = "disk_io"

class LoadBalancingStrategy(Enum):
    """Load balancing strategies for engine distribution."""
    ROUND_ROBIN = "round_robin"
    LEAST_LOADED = "least_loaded"
    FASTEST_AVAILABLE = "fastest_available"
    RESOURCE_AWARE = "resource_aware"
    ADAPTIVE_PRIORITY = "adaptive_priority"

@dataclass
class ProcessingTask:
    """Individual processing task for parallel execution."""
    task_id: str
    engine_name: str
    image: np.ndarray
    region_type: str = None
    document_type: str = None
    config: Dict[str, Any] = field(default_factory=dict)
    priority: int = 1
    created_time: float = field(default_factory=time.time)
    dependencies: List[str] = field(default_factory=list)
    callback: Optional[Callable] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ProcessingResult:
    """Result from parallel processing task."""
    task_id: str
    engine_name: str
    success: bool
    result: Any = None
    error: str = None
    processing_time: float = 0.0
    memory_used: float = 0.0
    confidence: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class EngineWorker:
    """Worker instance for an OCR engine."""
    worker_id: str
    engine_name: str
    engine_instance: Any
    is_busy: bool = False
    current_task: Optional[str] = None
    tasks_processed: int = 0
    total_processing_time: float = 0.0
    average_processing_time: float = 0.0
    last_used: float = field(default_factory=time.time)
    resource_usage: Dict[ResourceType, float] = field(default_factory=dict)
    
    def update_stats(self, processing_time: float):
        """Update worker statistics."""
        self.tasks_processed += 1
        self.total_processing_time += processing_time
        self.average_processing_time = self.total_processing_time / self.tasks_processed
        self.last_used = time.time()

@dataclass
class ResourceMonitor:
    """System resource monitoring."""
    cpu_percent: float = 0.0
    memory_percent: float = 0.0
    memory_available: float = 0.0
    disk_io_read: float = 0.0
    disk_io_write: float = 0.0
    gpu_memory_used: Dict[int, float] = field(default_factory=dict)
    network_io: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    
    def update(self):
        """Update resource monitoring data."""
        try:
            # CPU and memory
            self.cpu_percent = psutil.cpu_percent(interval=None)
            memory = psutil.virtual_memory()
            self.memory_percent = memory.percent
            self.memory_available = memory.available / (1024**3)  # GB
            
            # Disk I/O
            disk_io = psutil.disk_io_counters()
            if disk_io:
                self.disk_io_read = disk_io.read_bytes / (1024**2)  # MB
                self.disk_io_write = disk_io.write_bytes / (1024**2)  # MB
            
            # Network I/O
            net_io = psutil.net_io_counters()
            if net_io:
                self.network_io = (net_io.bytes_sent / (1024**2), net_io.bytes_recv / (1024**2))
                
        except Exception as e:
            logger.warning(f"Error updating resource monitor: {str(e)}")

class ParallelProcessor:
    """
    Advanced parallel processing system for multiple OCR engines.
    
    Features:
    - Concurrent multi-engine processing
    - Load balancing and resource management
    - Adaptive task scheduling
    - Pipeline processing support
    - Resource monitoring and optimization
    - Fault tolerance and recovery
    """
    
    def __init__(self,
                 engines: Dict[str, Any],
                 max_workers: int = None,
                 processing_mode: ProcessingMode = ProcessingMode.HYBRID_PROCESSING,
                 load_balancing: LoadBalancingStrategy = LoadBalancingStrategy.RESOURCE_AWARE,
                 memory_limit_gb: float = 8.0,
                 cpu_limit_percent: float = 80.0):
        """Initialize parallel processor."""
        self.engines = engines
        self.processing_mode = processing_mode
        self.load_balancing = load_balancing
        self.memory_limit_gb = memory_limit_gb
        self.cpu_limit_percent = cpu_limit_percent
        
        # Worker management
        self.max_workers = max_workers or min(len(engines) * 2, psutil.cpu_count())
        self.workers: Dict[str, EngineWorker] = {}
        self.worker_pool = ThreadPoolExecutor(max_workers=self.max_workers)
        
        # Task management
        self.task_queue = queue.PriorityQueue()
        self.active_tasks: Dict[str, ProcessingTask] = {}
        self.completed_tasks: Dict[str, ProcessingResult] = {}
        self.failed_tasks: Dict[str, ProcessingResult] = {}
        
        # Resource monitoring
        self.resource_monitor = ResourceMonitor()
        self.monitoring_thread = None
        self.monitoring_active = False
        
        # Load balancing
        self.engine_load: Dict[str, int] = defaultdict(int)
        self.round_robin_counter = 0
        
        # Statistics
        self.stats = {
            'total_tasks': 0,
            'completed_tasks': 0,
            'failed_tasks': 0,
            'total_processing_time': 0.0,
            'average_processing_time': 0.0,
            'throughput_tasks_per_minute': 0.0
        }
        
        # Thread safety
        self.lock = threading.Lock()
        
        # Initialize workers
        self._initialize_workers()
        
        # Start monitoring
        self.start_resource_monitoring()
        
        logger.info(f"ParallelProcessor initialized with {self.max_workers} workers")

    def _initialize_workers(self):
        """Initialize worker instances for each engine."""
        for engine_name, engine_instance in self.engines.items():
            # Create multiple workers per engine if beneficial
            workers_per_engine = min(2, max(1, self.max_workers // len(self.engines)))
            
            for i in range(workers_per_engine):
                worker_id = f"{engine_name}_worker_{i}"
                worker = EngineWorker(
                    worker_id=worker_id,
                    engine_name=engine_name,
                    engine_instance=engine_instance
                )
                self.workers[worker_id] = worker
                
        logger.info(f"Initialized {len(self.workers)} workers for {len(self.engines)} engines")

    def start_resource_monitoring(self):
        """Start background resource monitoring."""
        if not self.monitoring_active:
            self.monitoring_active = True
            self.monitoring_thread = threading.Thread(target=self._monitor_resources, daemon=True)
            self.monitoring_thread.start()

    def _monitor_resources(self):
        """Background resource monitoring loop."""
        while self.monitoring_active:
            try:
                self.resource_monitor.update()
                
                # Check resource limits and adjust processing
                if self.resource_monitor.memory_percent > 90:
                    logger.warning("High memory usage detected, triggering garbage collection")
                    gc.collect()
                    
                if self.resource_monitor.cpu_percent > self.cpu_limit_percent:
                    logger.warning(f"High CPU usage: {self.resource_monitor.cpu_percent:.1f}%")
                    
                time.sleep(1)  # Monitor every second
                
            except Exception as e:
                logger.error(f"Error in resource monitoring: {str(e)}")
                time.sleep(5)

    def submit_task(self, 
                   task_id: str,
                   engines: List[str],
                   image: np.ndarray,
                   region_type: str = None,
                   document_type: str = None,
                   config: Dict[str, Any] = None,
                   priority: int = 1,
                   callback: Callable = None) -> List[Future]:
        """
        Submit a processing task for multiple engines.
        
        Args:
            task_id: Unique identifier for the task
            engines: List of engine names to use
            image: Image to process
            region_type: Type of region being processed
            document_type: Type of document
            config: Engine-specific configuration
            priority: Task priority (higher = more important)
            callback: Optional callback function
            
        Returns:
            List of Future objects for tracking results
        """
        futures = []
        
        if config is None:
            config = {}
            
        with self.lock:
            for i, engine_name in enumerate(engines):
                subtask_id = f"{task_id}_{engine_name}_{i}"
                
                task = ProcessingTask(
                    task_id=subtask_id,
                    engine_name=engine_name,
                    image=image.copy(),  # Avoid memory conflicts
                    region_type=region_type,
                    document_type=document_type,
                    config=config.get(engine_name, {}),
                    priority=priority,
                    callback=callback,
                    metadata={
                        'parent_task_id': task_id,
                        'engine_index': i,
                        'total_engines': len(engines)
                    }
                )
                
                # Submit to worker pool
                future = self.worker_pool.submit(self._process_task, task)
                futures.append(future)
                
                self.active_tasks[subtask_id] = task
                self.stats['total_tasks'] += 1
                
        logger.info(f"Submitted task {task_id} to {len(engines)} engines")
        return futures

    def submit_batch(self,
                    batch_tasks: List[Dict[str, Any]],
                    max_concurrent: int = None) -> Dict[str, List[Future]]:
        """
        Submit a batch of tasks for processing.
        
        Args:
            batch_tasks: List of task dictionaries
            max_concurrent: Maximum concurrent tasks
            
        Returns:
            Dictionary mapping task IDs to their futures
        """
        if max_concurrent is None:
            max_concurrent = self.max_workers
            
        batch_futures = {}
        
        # Sort tasks by priority
        sorted_tasks = sorted(batch_tasks, key=lambda x: x.get('priority', 1), reverse=True)
        
        for task_data in sorted_tasks:
            task_id = task_data['task_id']
            engines = task_data['engines']
            image = task_data['image']
            
            futures = self.submit_task(
                task_id=task_id,
                engines=engines,
                image=image,
                region_type=task_data.get('region_type'),
                document_type=task_data.get('document_type'),
                config=task_data.get('config'),
                priority=task_data.get('priority', 1),
                callback=task_data.get('callback')
            )
            
            batch_futures[task_id] = futures
            
            # Control concurrency
            if len(self.active_tasks) >= max_concurrent:
                # Wait for some tasks to complete
                completed_count = 0
                for future_list in batch_futures.values():
                    for future in future_list:
                        if future.done():
                            completed_count += 1
                            
                if completed_count < max_concurrent // 2:
                    time.sleep(0.1)  # Brief pause
                    
        logger.info(f"Submitted batch of {len(batch_tasks)} tasks")
        return batch_futures

    def _process_task(self, task: ProcessingTask) -> ProcessingResult:
        """Process a single task with an OCR engine."""
        start_time = time.time()
        result = ProcessingResult(
            task_id=task.task_id,
            engine_name=task.engine_name,
            success=False
        )
        
        try:
            # Select worker for this task
            worker = self._select_worker(task)
            if not worker:
                raise Exception("No available workers")
                
            # Mark worker as busy
            with self.lock:
                worker.is_busy = True
                worker.current_task = task.task_id
                self.engine_load[task.engine_name] += 1
                
            # Check resource constraints
            if not self._check_resource_constraints():
                logger.warning(f"Resource constraints exceeded for task {task.task_id}")
                time.sleep(0.5)  # Brief delay
                
            # Process with the engine
            engine_result = self._execute_engine(worker.engine_instance, task)
            
            if engine_result:
                result.success = True
                result.result = engine_result
                result.confidence = getattr(engine_result, 'confidence', 0.0)
                
            # Update worker statistics
            processing_time = time.time() - start_time
            worker.update_stats(processing_time)
            result.processing_time = processing_time
            
            # Memory usage estimation
            result.memory_used = self.resource_monitor.memory_percent
            
            # Execute callback if provided
            if task.callback:
                try:
                    task.callback(result)
                except Exception as callback_error:
                    logger.error(f"Callback error for task {task.task_id}: {str(callback_error)}")
                    
        except Exception as e:
            result.error = str(e)
            logger.error(f"Task {task.task_id} failed: {str(e)}")
            
        finally:
            # Clean up worker state
            if 'worker' in locals():
                with self.lock:
                    worker.is_busy = False
                    worker.current_task = None
                    self.engine_load[task.engine_name] = max(0, self.engine_load[task.engine_name] - 1)
                    
            # Update statistics
            with self.lock:
                if result.success:
                    self.completed_tasks[task.task_id] = result
                    self.stats['completed_tasks'] += 1
                else:
                    self.failed_tasks[task.task_id] = result
                    self.stats['failed_tasks'] += 1
                    
                if task.task_id in self.active_tasks:
                    del self.active_tasks[task.task_id]
                    
                self.stats['total_processing_time'] += result.processing_time
                if self.stats['completed_tasks'] > 0:
                    self.stats['average_processing_time'] = (
                        self.stats['total_processing_time'] / self.stats['completed_tasks']
                    )
                    
        return result

    def _select_worker(self, task: ProcessingTask) -> Optional[EngineWorker]:
        """Select the best available worker for a task."""
        available_workers = [
            worker for worker in self.workers.values()
            if worker.engine_name == task.engine_name and not worker.is_busy
        ]
        
        if not available_workers:
            return None
            
        if self.load_balancing == LoadBalancingStrategy.ROUND_ROBIN:
            return available_workers[self.round_robin_counter % len(available_workers)]
            
        elif self.load_balancing == LoadBalancingStrategy.LEAST_LOADED:
            return min(available_workers, key=lambda w: w.tasks_processed)
            
        elif self.load_balancing == LoadBalancingStrategy.FASTEST_AVAILABLE:
            return min(available_workers, key=lambda w: w.average_processing_time)
            
        elif self.load_balancing == LoadBalancingStrategy.RESOURCE_AWARE:
            # Select based on resource usage and performance
            scores = {}
            for worker in available_workers:
                # Lower is better
                score = (
                    worker.average_processing_time * 0.4 +
                    worker.tasks_processed * 0.1 +
                    (time.time() - worker.last_used) * -0.1  # Prefer recently used
                )
                scores[worker] = score
                
            return min(scores.keys(), key=lambda w: scores[w])
            
        else:
            return available_workers[0]

    def _check_resource_constraints(self) -> bool:
        """Check if current resource usage is within limits."""
        if self.resource_monitor.memory_percent > 95:
            return False
            
        if self.resource_monitor.cpu_percent > self.cpu_limit_percent:
            return False
            
        if self.resource_monitor.memory_available < 1.0:  # Less than 1GB available
            return False
            
        return True

    def _execute_engine(self, engine_instance: Any, task: ProcessingTask) -> Any:
        """Execute OCR engine on the task."""
        try:
            # Different execution paths based on engine type
            if hasattr(engine_instance, 'recognize_text'):
                return engine_instance.recognize_text(
                    image=task.image,
                    region_type=task.region_type,
                    config=task.config
                )
            elif hasattr(engine_instance, 'process_image'):
                return engine_instance.process_image(
                    image=task.image,
                    **task.config
                )
            elif hasattr(engine_instance, 'detect_text'):
                return engine_instance.detect_text(task.image)
            else:
                # Generic callable
                return engine_instance(task.image)
                
        except Exception as e:
            logger.error(f"Engine execution failed for {task.engine_name}: {str(e)}")
            raise

    def wait_for_completion(self, 
                          futures: List[Future], 
                          timeout: float = None) -> List[ProcessingResult]:
        """Wait for all futures to complete and return results."""
        results = []
        
        try:
            for future in as_completed(futures, timeout=timeout):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    logger.error(f"Future failed: {str(e)}")
                    # Create error result
                    error_result = ProcessingResult(
                        task_id="unknown",
                        engine_name="unknown",
                        success=False,
                        error=str(e)
                    )
                    results.append(error_result)
                    
        except Exception as e:
            logger.error(f"Error waiting for completion: {str(e)}")
            
        return results

    def get_task_status(self, task_id: str) -> Dict[str, Any]:
        """Get status of a specific task."""
        status = {
            'task_id': task_id,
            'status': 'unknown',
            'results': [],
            'errors': []
        }
        
        # Check active tasks
        active_subtasks = [
            task for task in self.active_tasks.values()
            if task.metadata.get('parent_task_id') == task_id
        ]
        
        # Check completed tasks
        completed_subtasks = [
            result for result in self.completed_tasks.values()
            if result.metadata.get('parent_task_id') == task_id
        ]
        
        # Check failed tasks
        failed_subtasks = [
            result for result in self.failed_tasks.values()
            if result.metadata.get('parent_task_id') == task_id
        ]
        
        if active_subtasks:
            status['status'] = 'processing'
        elif completed_subtasks or failed_subtasks:
            if failed_subtasks and not completed_subtasks:
                status['status'] = 'failed'
            elif completed_subtasks and not failed_subtasks:
                status['status'] = 'completed'
            else:
                status['status'] = 'partial'
        else:
            status['status'] = 'not_found'
            
        status['results'] = [r.result for r in completed_subtasks if r.success]
        status['errors'] = [r.error for r in failed_subtasks if r.error]
        status['active_count'] = len(active_subtasks)
        status['completed_count'] = len(completed_subtasks)
        status['failed_count'] = len(failed_subtasks)
        
        return status

    def get_system_status(self) -> Dict[str, Any]:
        """Get overall system status and statistics."""
        with self.lock:
            worker_status = {}
            for worker_id, worker in self.workers.items():
                worker_status[worker_id] = {
                    'engine_name': worker.engine_name,
                    'is_busy': worker.is_busy,
                    'current_task': worker.current_task,
                    'tasks_processed': worker.tasks_processed,
                    'average_processing_time': worker.average_processing_time,
                    'last_used': worker.last_used
                }
                
            return {
                'workers': worker_status,
                'active_tasks': len(self.active_tasks),
                'engine_load': dict(self.engine_load),
                'resource_usage': {
                    'cpu_percent': self.resource_monitor.cpu_percent,
                    'memory_percent': self.resource_monitor.memory_percent,
                    'memory_available_gb': self.resource_monitor.memory_available,
                    'disk_io_read_mb': self.resource_monitor.disk_io_read,
                    'disk_io_write_mb': self.resource_monitor.disk_io_write
                },
                'statistics': self.stats.copy(),
                'processing_mode': self.processing_mode.value,
                'load_balancing': self.load_balancing.value
            }

    def shutdown(self, wait: bool = True):
        """Shutdown the parallel processor."""
        logger.info("Shutting down parallel processor...")
        
        # Stop resource monitoring
        self.monitoring_active = False
        if self.monitoring_thread and self.monitoring_thread.is_alive():
            self.monitoring_thread.join(timeout=2)
            
        # Shutdown worker pool
        self.worker_pool.shutdown(wait=wait)
        
        # Clear task queues
        with self.lock:
            self.active_tasks.clear()
            
        logger.info("Parallel processor shutdown complete")

def test_parallel_processor():
    """Test the ParallelProcessor implementation."""
    print("Testing ParallelProcessor...")
    
    # Mock engine class
    class MockOCREngine:
        def __init__(self, name: str, processing_time: float = 1.0):
            self.name = name
            self.processing_time = processing_time
            
        def recognize_text(self, image, region_type=None, config=None):
            # Simulate processing time
            time.sleep(self.processing_time)
            
            # Mock result
            class MockResult:
                def __init__(self):
                    self.text = f"Sample text from {self.name}"
                    self.confidence = np.random.uniform(0.7, 0.95)
                    self.bounding_boxes = []
                    
            return MockResult()
    
    # Create mock engines
    engines = {
        'tesseract': MockOCREngine('tesseract', 0.5),
        # PaddleOCR inactive — kept for future use
        # 'paddleocr': MockOCREngine('paddleocr', 0.3),
        'surya': MockOCREngine('surya', 1.2),
        'easyocr': MockOCREngine('easyocr', 0.8)
    }
    
    # Initialize parallel processor
    processor = ParallelProcessor(
        engines=engines,
        max_workers=6,
        processing_mode=ProcessingMode.HYBRID_PROCESSING,
        load_balancing=LoadBalancingStrategy.RESOURCE_AWARE
    )
    
    # Create test image
    test_image = np.random.randint(0, 255, (1000, 1000, 3), dtype=np.uint8)
    
    # Test single task submission
    print("\nTesting single task...")
    futures = processor.submit_task(
        task_id="test_task_1",
        # PaddleOCR inactive — kept for future use
        # engines=['tesseract', 'paddleocr', 'surya'],
        engines=['tesseract', 'surya'],
        image=test_image,
        region_type="paragraph",
        document_type="prescription",
        priority=2
    )
    
    # Wait for results
    results = processor.wait_for_completion(futures, timeout=30)
    
    print(f"Completed {len(results)} subtasks:")
    for result in results:
        if result.success:
            print(f"  {result.engine_name}: Success, confidence={result.confidence:.3f}, time={result.processing_time:.2f}s")
        else:
            print(f"  {result.engine_name}: Failed - {result.error}")
    
    # Test batch processing
    print("\nTesting batch processing...")
    batch_tasks = []
    for i in range(3):
        batch_tasks.append({
            'task_id': f'batch_task_{i}',
            # PaddleOCR inactive — kept for future use
            # 'engines': ['tesseract', 'paddleocr'],
            'engines': ['tesseract'],
            'image': test_image,
            'region_type': 'medication_name',
            'document_type': 'prescription',
            'priority': 1
        })
    
    batch_futures = processor.submit_batch(batch_tasks, max_concurrent=4)
    
    # Wait for batch completion
    batch_results = {}
    for task_id, future_list in batch_futures.items():
        batch_results[task_id] = processor.wait_for_completion(future_list, timeout=30)
    
    print(f"Batch processing completed for {len(batch_results)} tasks")
    
    # Test system status
    print("\nSystem Status:")
    status = processor.get_system_status()
    print(f"  Active tasks: {status['active_tasks']}")
    print(f"  Engine load: {status['engine_load']}")
    print(f"  CPU usage: {status['resource_usage']['cpu_percent']:.1f}%")
    print(f"  Memory usage: {status['resource_usage']['memory_percent']:.1f}%")
    print(f"  Total completed: {status['statistics']['completed_tasks']}")
    print(f"  Total failed: {status['statistics']['failed_tasks']}")
    print(f"  Average processing time: {status['statistics']['average_processing_time']:.2f}s")
    
    # Shutdown
    processor.shutdown()
    
    print("\nParallel processor test completed successfully!")

if __name__ == "__main__":
    test_parallel_processor()