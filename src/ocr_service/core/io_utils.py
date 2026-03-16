"""
I/O utilities for safe file operations
Provides atomic writes, buffered I/O, and temporary file management
"""

import os
import json
import tempfile
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union, List
from contextlib import contextmanager
import shutil

logger = logging.getLogger(__name__)


class IOError(Exception):
    """Custom exception for I/O operations"""
    pass


def atomic_write_json(data: Dict[str, Any], target: Union[str, Path], 
                      encoding: str = 'utf-8', indent: int = 2) -> None:
    """
    Atomically write JSON data to file
    
    This ensures the file is either fully written or not written at all,
    preventing partial writes that could corrupt data.
    
    Args:
        data: Dictionary to write as JSON
        target: Target file path
        encoding: File encoding (default: utf-8)
        indent: JSON indentation level (default: 2)
        
    Raises:
        IOError: If write operation fails
    """
    target = Path(target)
    
    # Ensure parent directory exists
    target.parent.mkdir(parents=True, exist_ok=True)
    
    # Write to temporary file first
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            dir=target.parent,
            delete=False,
            encoding=encoding,
            suffix='.tmp',
            prefix=f'.{target.stem}_'
        ) as tmp:
            json.dump(data, tmp, indent=indent, default=str, ensure_ascii=False)
            tmp.flush()
            os.fsync(tmp.fileno())  # Force write to disk
            temp_name = tmp.name
        
        # Atomic replace - this is atomic on POSIX and Windows
        os.replace(temp_name, target)
        logger.debug(f"Atomically wrote JSON to {target}")
        
    except Exception as e:
        # Clean up temp file if it exists
        if 'temp_name' in locals() and Path(temp_name).exists():
            try:
                os.unlink(temp_name)
            except (OSError, PermissionError):
                # Ignore cleanup errors - temp file will be cleaned by OS
                pass
        logger.error(f"Failed to write JSON to {target}: {e}")
        raise IOError(f"Atomic JSON write failed: {e}")


def atomic_write_text(content: str, target: Union[str, Path], 
                     encoding: str = 'utf-8') -> None:
    """
    Atomically write text content to file
    
    Args:
        content: Text content to write
        target: Target file path
        encoding: File encoding (default: utf-8)
        
    Raises:
        IOError: If write operation fails
    """
    target = Path(target)
    
    # Ensure parent directory exists
    target.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        with tempfile.NamedTemporaryFile(
            mode='w',
            dir=target.parent,
            delete=False,
            encoding=encoding,
            suffix='.tmp',
            prefix=f'.{target.stem}_'
        ) as tmp:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())  # Force write to disk
            temp_name = tmp.name
        
        # Atomic replace
        os.replace(temp_name, target)
        logger.debug(f"Atomically wrote text to {target}")
        
    except Exception as e:
        # Clean up temp file if it exists
        if 'temp_name' in locals() and Path(temp_name).exists():
            try:
                os.unlink(temp_name)
            except (OSError, PermissionError):
                # Ignore cleanup errors - temp file will be cleaned by OS
                pass
        logger.error(f"Failed to write text to {target}: {e}")
        raise IOError(f"Atomic text write failed: {e}")


def atomic_write_bytes(content: bytes, target: Union[str, Path]) -> None:
    """
    Atomically write binary content to file
    
    Args:
        content: Binary content to write
        target: Target file path
        
    Raises:
        IOError: If write operation fails
    """
    target = Path(target)
    
    # Ensure parent directory exists
    target.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        with tempfile.NamedTemporaryFile(
            mode='wb',
            dir=target.parent,
            delete=False,
            suffix='.tmp',
            prefix=f'.{target.stem}_'
        ) as tmp:
            tmp.write(content)
            tmp.flush()
            os.fsync(tmp.fileno())  # Force write to disk
            temp_name = tmp.name
        
        # Atomic replace
        os.replace(temp_name, target)
        logger.debug(f"Atomically wrote bytes to {target}")
        
    except Exception as e:
        # Clean up temp file if it exists
        if 'temp_name' in locals() and Path(temp_name).exists():
            try:
                os.unlink(temp_name)
            except (OSError, PermissionError):
                # Ignore cleanup errors - temp file will be cleaned by OS
                pass
        logger.error(f"Failed to write bytes to {target}: {e}")
        raise IOError(f"Atomic byte write failed: {e}")


@contextmanager
def temp_directory(prefix: str = "ocr_", cleanup: bool = True):
    """
    Context manager for temporary directory with automatic cleanup
    
    Args:
        prefix: Prefix for temporary directory name
        cleanup: Whether to clean up on exit (default: True)
        
    Yields:
        Path to temporary directory
    """
    temp_dir = None
    try:
        temp_dir = tempfile.mkdtemp(prefix=prefix)
        logger.debug(f"Created temporary directory: {temp_dir}")
        yield Path(temp_dir)
    finally:
        if temp_dir and cleanup and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
                logger.debug(f"Cleaned up temporary directory: {temp_dir}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp directory {temp_dir}: {e}")


@contextmanager
def temp_file(suffix: str = "", prefix: str = "ocr_", mode: str = 'w',
              encoding: Optional[str] = 'utf-8', cleanup: bool = True):
    """
    Context manager for temporary file with automatic cleanup
    
    Args:
        suffix: File suffix
        prefix: File prefix
        mode: File open mode
        encoding: File encoding (None for binary mode)
        cleanup: Whether to clean up on exit (default: True)
        
    Yields:
        Tuple of (file_object, Path_to_file)
    """
    temp_file = None
    temp_name = None
    try:
        if 'b' in mode:
            encoding = None
        
        temp_file = tempfile.NamedTemporaryFile(
            mode=mode,
            suffix=suffix,
            prefix=prefix,
            delete=False,
            encoding=encoding
        )
        temp_name = temp_file.name
        logger.debug(f"Created temporary file: {temp_name}")
        yield temp_file, Path(temp_name)
        
    finally:
        if temp_file:
            temp_file.close()
        if temp_name and cleanup and os.path.exists(temp_name):
            try:
                os.unlink(temp_name)
                logger.debug(f"Cleaned up temporary file: {temp_name}")
            except Exception as e:
                logger.warning(f"Failed to clean up temp file {temp_name}: {e}")


class BufferedFileWriter:
    """
    Buffered file writer for efficient batch writes
    """
    
    def __init__(self, file_path: Union[str, Path], 
                 buffer_size: int = 8192,
                 encoding: str = 'utf-8'):
        """
        Initialize buffered writer
        
        Args:
            file_path: Path to output file
            buffer_size: Buffer size in bytes
            encoding: File encoding
        """
        self.file_path = Path(file_path)
        self.buffer_size = buffer_size
        self.encoding = encoding
        self.buffer: List[str] = []
        self.buffer_bytes = 0
        self.file_handle = None
        self.temp_file = None
    
    def __enter__(self):
        """Enter context manager"""
        # Create temp file for atomic write
        self.temp_file = tempfile.NamedTemporaryFile(
            mode='w',
            dir=self.file_path.parent,
            delete=False,
            encoding=self.encoding,
            suffix='.tmp',
            prefix=f'.{self.file_path.stem}_'
        )
        self.file_handle = self.temp_file
        return self
    
    def __exit__(self, exc_type, _exc_val, _exc_tb):
        """Exit context manager with atomic file replacement"""
        try:
            if exc_type is None:
                # Flush any remaining buffer
                self.flush()
                # Close and sync
                self.file_handle.flush()
                os.fsync(self.file_handle.fileno())
                self.file_handle.close()
                # Atomic replace
                os.replace(self.temp_file.name, self.file_path)
                logger.debug(f"Buffered write complete: {self.file_path}")
            else:
                # Error occurred, clean up temp file
                self.file_handle.close()
                if os.path.exists(self.temp_file.name):
                    os.unlink(self.temp_file.name)
        except Exception as e:
            logger.error(f"Error in buffered writer cleanup: {e}")
    
    def write(self, content: str):
        """
        Write content to buffer
        
        Args:
            content: Content to write
        """
        self.buffer.append(content)
        self.buffer_bytes += len(content.encode(self.encoding))
        
        # Flush if buffer is full
        if self.buffer_bytes >= self.buffer_size:
            self.flush()
    
    def writelines(self, lines: List[str]):
        """
        Write multiple lines to buffer
        
        Args:
            lines: List of lines to write
        """
        for line in lines:
            self.write(line)
    
    def flush(self):
        """Flush buffer to file"""
        if self.buffer:
            self.file_handle.write(''.join(self.buffer))
            self.buffer.clear()
            self.buffer_bytes = 0


def safe_read_json(file_path: Union[str, Path], 
                   encoding: str = 'utf-8',
                   default: Optional[Dict] = None) -> Dict[str, Any]:
    """
    Safely read JSON file with error handling
    
    Args:
        file_path: Path to JSON file
        encoding: File encoding
        default: Default value if read fails
        
    Returns:
        Parsed JSON data or default value
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.warning(f"JSON file not found: {file_path}")
        return default or {}
    
    try:
        with open(file_path, 'r', encoding=encoding) as f:
            return json.load(f)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in {file_path}: {e}")
        return default or {}
    except Exception as e:
        logger.error(f"Error reading JSON from {file_path}: {e}")
        return default or {}


def safe_read_text(file_path: Union[str, Path],
                  encoding: str = 'utf-8',
                  default: str = '') -> str:
    """
    Safely read text file with error handling
    
    Args:
        file_path: Path to text file
        encoding: File encoding
        default: Default value if read fails
        
    Returns:
        File content or default value
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        logger.warning(f"Text file not found: {file_path}")
        return default
    
    try:
        with open(file_path, 'r', encoding=encoding) as f:
            return f.read()
    except Exception as e:
        logger.error(f"Error reading text from {file_path}: {e}")
        return default


def ensure_directory(directory: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if necessary
    
    Args:
        directory: Directory path
        
    Returns:
        Path object for directory
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def get_file_size(file_path: Union[str, Path]) -> int:
    """
    Get file size in bytes
    
    Args:
        file_path: Path to file
        
    Returns:
        File size in bytes, or -1 if error
    """
    try:
        return Path(file_path).stat().st_size
    except Exception as e:
        logger.error(f"Error getting file size for {file_path}: {e}")
        return -1


def is_file_locked(file_path: Union[str, Path]) -> bool:
    """
    Check if file is locked (being used by another process)
    
    Args:
        file_path: Path to file
        
    Returns:
        True if file appears to be locked
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        return False
    
    try:
        # Try to open file in exclusive mode
        with open(file_path, 'a'):
            return False
    except IOError:
        return True
    except Exception as e:
        logger.warning(f"Error checking file lock for {file_path}: {e}")
        return True


@contextmanager
def temp_processing_context(input_file: Path, prefix: str = "processing_"):
    """
    Context manager for processing operations that need temporary workspace
    
    Args:
        input_file: Input file being processed
        prefix: Prefix for temporary directory
        
    Yields:
        Tuple of (input_path, temp_dir, output_staging_dir)
    """
    try:
        with temp_directory(prefix=prefix) as temp_dir:
            # Create subdirectories for organized temp processing
            temp_input = temp_dir / "input"
            temp_output = temp_dir / "output" 
            temp_work = temp_dir / "work"
            
            temp_input.mkdir(exist_ok=True)
            temp_output.mkdir(exist_ok=True)
            temp_work.mkdir(exist_ok=True)
            
            logger.debug(f"Created temp processing context for {input_file}")
            yield input_file, temp_work, temp_output
            
    except Exception as e:
        logger.error(f"Error in temp processing context: {e}")
        raise


def safe_copy_to_temp(source: Path, temp_dir: Path) -> Path:
    """
    Safely copy a file to temporary directory
    
    Args:
        source: Source file path
        temp_dir: Temporary directory
        
    Returns:
        Path to copied file in temp directory
    """
    temp_file = temp_dir / source.name
    try:
        shutil.copy2(source, temp_file)
        logger.debug(f"Copied {source} to temp location {temp_file}")
        return temp_file
    except Exception as e:
        logger.error(f"Failed to copy {source} to temp: {e}")
        raise IOError(f"Temp file copy failed: {e}")


def cleanup_temp_files(pattern: str = "ocr_*", older_than_hours: int = 24):
    """
    Clean up old temporary files/directories matching pattern
    
    Args:
        pattern: Glob pattern for temp files/dirs to clean
        older_than_hours: Only clean files older than this many hours
    """
    import tempfile
    from datetime import datetime, timedelta
    
    temp_root = Path(tempfile.gettempdir())
    cutoff_time = datetime.now() - timedelta(hours=older_than_hours)
    cleaned = 0
    
    try:
        for temp_item in temp_root.glob(pattern):
            if temp_item.stat().st_mtime < cutoff_time.timestamp():
                try:
                    if temp_item.is_dir():
                        shutil.rmtree(temp_item)
                    else:
                        temp_item.unlink()
                    cleaned += 1
                    logger.debug(f"Cleaned up old temp item: {temp_item}")
                except (OSError, PermissionError) as e:
                    logger.warning(f"Could not clean up {temp_item}: {e}")
                    
        logger.info(f"Cleaned up {cleaned} old temporary items")
        
    except Exception as e:
        logger.error(f"Error during temp cleanup: {e}")