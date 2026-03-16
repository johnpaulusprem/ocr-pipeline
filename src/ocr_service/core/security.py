"""
Security utilities for OCR pipeline
Provides centralized security validation and file integrity checks

CR-4 Implementation: HIPAA-Compliant Audit Logging
- Comprehensive audit trail for all PHI access
- 7-year retention (HIPAA requirement)
- Tamper-proof integrity verification
- WHO, WHAT, WHEN, WHERE logging
"""

import os
import hashlib
import logging
import json
import uuid
from pathlib import Path
from typing import Set, Optional, List, Dict, Any
from datetime import datetime, timedelta
from enum import Enum
from dataclasses import dataclass, asdict

try:
    import magic
    HAS_MAGIC = True
except ImportError:
    HAS_MAGIC = False
    logging.warning("python-magic not installed. MIME type validation will be skipped.")

logger = logging.getLogger(__name__)


class SecurityError(Exception):
    """Raised when security validation fails"""
    pass


class SecurityManager:
    """Centralized security validation for file operations"""
    
    ALLOWED_EXTENSIONS: Set[str] = {'.pdf', '.png', '.jpg', '.jpeg', '.tif', '.tiff'}
    ALLOWED_MIMES: Set[str] = {
        'application/pdf',
        'image/png', 
        'image/jpeg',
        'image/tiff'
    }
    
    def __init__(self, allowed_dirs: Optional[List[Path]] = None):
        """
        Initialize security manager with allowed directories
        
        Args:
            allowed_dirs: List of allowed directories for file operations
        """
        self.allowed_dirs = allowed_dirs or self._get_default_allowed_dirs()
        # Resolve all paths to absolute
        self.allowed_dirs = [d.resolve() for d in self.allowed_dirs]
        
        # Create directories if they don't exist
        for directory in self.allowed_dirs:
            directory.mkdir(parents=True, exist_ok=True)
    
    def _get_default_allowed_dirs(self) -> List[Path]:
        """Get default allowed directories from environment or defaults"""
        # Get current working directory for project root access
        current_dir = Path.cwd().resolve()
        return [
            current_dir,  # Allow access to project root
            Path(os.environ.get('OCR_INPUT_DIR', './input')).resolve(),
            Path(os.environ.get('OCR_OUTPUT_DIR', './output')).resolve(),
            Path(os.environ.get('OCR_TEMP_DIR', './temp')).resolve(),
            Path(os.environ.get('OCR_CACHE_DIR', './cache')).resolve(),
        ]
    
    def validate_path(self, file_path: Path, operation: str = "access") -> Path:
        """
        Validate path is safe and within allowed directories
        
        Args:
            file_path: Path to validate
            operation: Type of operation (access, read, write)
            
        Returns:
            Resolved safe path
            
        Raises:
            SecurityError: If path validation fails
        """
        # Convert to Path object and resolve
        if not isinstance(file_path, Path):
            file_path = Path(file_path)
        
        resolved = file_path.resolve()
        
        # Check if path is within allowed directories
        is_allowed = False
        for allowed_dir in self.allowed_dirs:
            try:
                resolved.relative_to(allowed_dir)
                is_allowed = True
                break
            except ValueError:
                continue
        
        if not is_allowed:
            logger.error(f"Path traversal attempt detected: {resolved}")
            raise SecurityError(
                f"Path {resolved} not in allowed directories. "
                f"Operation '{operation}' denied for security reasons."
            )
        
        # Additional checks for write operations
        if operation == "write":
            # Ensure parent directory exists
            resolved.parent.mkdir(parents=True, exist_ok=True)
        
        logger.debug(f"Path validated for {operation}: {resolved}")
        return resolved
    
    def validate_file_type(self, file_path: Path) -> bool:
        """
        Validate file type by extension and MIME type
        
        Args:
            file_path: Path to file to validate
            
        Returns:
            True if file type is allowed
            
        Raises:
            ValueError: If file type is not allowed
        """
        # Check extension
        if file_path.suffix.lower() not in self.ALLOWED_EXTENSIONS:
            raise ValueError(
                f"File type {file_path.suffix} not allowed. "
                f"Allowed types: {', '.join(self.ALLOWED_EXTENSIONS)}"
            )
        
        # Check MIME type if python-magic is available
        if HAS_MAGIC and file_path.exists():
            try:
                mime = magic.from_file(str(file_path), mime=True)
                if mime not in self.ALLOWED_MIMES:
                    raise ValueError(
                        f"MIME type {mime} not allowed. "
                        f"Allowed MIME types: {', '.join(self.ALLOWED_MIMES)}"
                    )
            except Exception as e:
                logger.warning(f"Could not verify MIME type: {e}")
        
        return True
    
    def calculate_file_hash(self, file_path: Path, algorithm: str = 'sha256') -> str:
        """
        Calculate cryptographic hash of file
        
        Args:
            file_path: Path to file
            algorithm: Hash algorithm to use (sha256, sha512)
            
        Returns:
            Hex digest of file hash
        """
        # Validate path first
        file_path = self.validate_path(file_path, operation="read")
        
        # Select hash algorithm
        if algorithm == 'sha256':
            hash_obj = hashlib.sha256()
        elif algorithm == 'sha512':
            hash_obj = hashlib.sha512()
        elif algorithm == 'md5':
            raise ValueError("MD5 algorithm is no longer supported due to security concerns. Use 'sha256' or 'sha512'.")
        else:
            raise ValueError(f"Unsupported hash algorithm: {algorithm}")
        
        # Calculate hash
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(65536), b""):
                hash_obj.update(byte_block)
        
        return hash_obj.hexdigest()
    
    def validate_pdf_path(self, pdf_path: Path) -> Path:
        """
        Specialized validation for PDF files
        
        Args:
            pdf_path: Path to PDF file
            
        Returns:
            Validated PDF path
            
        Raises:
            SecurityError: If validation fails
            ValueError: If not a PDF file
        """
        # General path validation
        pdf_path = self.validate_path(pdf_path, operation="read")
        
        # Check PDF extension
        if pdf_path.suffix.lower() not in ['.pdf', '.PDF']:
            raise ValueError(f"Not a PDF file: {pdf_path}")
        
        # Additional PDF-specific checks could go here
        # e.g., check PDF header bytes, file size limits, etc.
        
        return pdf_path
    
    def sanitize_filename(self, filename: str) -> str:
        """
        Sanitize filename to prevent directory traversal and other issues
        
        Args:
            filename: Original filename
            
        Returns:
            Sanitized filename safe for filesystem operations
        """
        # Remove any path components
        filename = os.path.basename(filename)
        
        # Remove potentially dangerous characters
        dangerous_chars = ['..', '/', '\\', ':', '*', '?', '"', '<', '>', '|', '\0']
        for char in dangerous_chars:
            filename = filename.replace(char, '_')
        
        # Limit filename length
        max_length = 255
        if len(filename) > max_length:
            name, ext = os.path.splitext(filename)
            name = name[:max_length - len(ext) - 1]
            filename = name + ext
        
        # Ensure filename is not empty
        if not filename or filename == '.':
            filename = 'unnamed_file'
        
        return filename


class DuplicateChecker:
    """Check for duplicate files based on content hash"""
    
    def __init__(self, security_manager: Optional[SecurityManager] = None):
        """
        Initialize duplicate checker
        
        Args:
            security_manager: SecurityManager instance for validation
        """
        self.security_manager = security_manager or SecurityManager()
        self.seen_hashes: Set[str] = set()
        self.hash_to_path: dict = {}
    
    def is_duplicate(self, file_path: Path) -> tuple[bool, Optional[Path]]:
        """
        Check if file is a duplicate based on SHA-256 hash
        
        Args:
            file_path: Path to file to check
            
        Returns:
            Tuple of (is_duplicate, original_path)
        """
        # Calculate file hash
        file_hash = self.security_manager.calculate_file_hash(file_path)
        
        if file_hash in self.seen_hashes:
            original_path = self.hash_to_path.get(file_hash)
            logger.info(f"Duplicate file detected: {file_path} matches {original_path}")
            return True, original_path
        
        # Add to seen hashes
        self.seen_hashes.add(file_hash)
        self.hash_to_path[file_hash] = file_path
        return False, None
    
    def reset(self):
        """Reset duplicate tracking"""
        self.seen_hashes.clear()
        self.hash_to_path.clear()


# ============================================================================
# CR-4: HIPAA-Compliant Audit Logging
# ============================================================================


class AuditEventType(Enum):
    """Types of auditable events (HIPAA required)"""
    USER_LOGIN = "user_login"
    USER_LOGOUT = "user_logout"
    DOCUMENT_ACCESS = "document_access"
    DOCUMENT_UPLOAD = "document_upload"
    DOCUMENT_DELETE = "document_delete"
    PHI_ACCESS = "phi_access"
    PHI_EXPORT = "phi_export"
    SYSTEM_CONFIG_CHANGE = "system_configuration_change"
    USER_CREATION = "user_creation"
    USER_DELETION = "user_deletion"
    USER_ROLE_CHANGE = "user_role_change"
    FAILED_LOGIN_ATTEMPT = "failed_login_attempt"
    DATA_EXPORT = "data_export"
    OCR_PROCESSING = "ocr_processing"
    ENCRYPTION_OPERATION = "encryption_operation"
    AUDIT_LOG_ACCESS = "audit_log_access"


@dataclass
class AuditEvent:
    """
    Audit event structure (HIPAA compliant)

    Required fields per HIPAA:
    - WHO: user_id, ip_address, user_agent
    - WHAT: event_type, action, resource_type, resource_id
    - WHEN: timestamp
    - RESULT: success, error_message
    """
    # Unique identifier
    event_id: str

    # WHO accessed
    user_id: str
    ip_address: str

    # WHAT was accessed
    event_type: str  # AuditEventType value
    action: str  # read, write, delete, update, access
    resource_type: str  # document, user, config, phi

    # WHEN
    timestamp: str  # ISO 8601 format

    # RESULT
    success: bool

    # Optional fields (must come after required fields)
    user_agent: Optional[str] = None
    resource_id: Optional[str] = None
    error_message: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    integrity_hash: Optional[str] = None

    def __post_init__(self):
        """Generate integrity hash after initialization"""
        if self.integrity_hash is None:
            self.integrity_hash = self._calculate_integrity_hash()

    def _calculate_integrity_hash(self) -> str:
        """Calculate SHA256 hash for tamper detection"""
        # Create deterministic string representation
        data = {
            "event_id": self.event_id,
            "user_id": self.user_id,
            "ip_address": self.ip_address,
            "event_type": self.event_type,
            "action": self.action,
            "resource_type": self.resource_type,
            "resource_id": self.resource_id,
            "timestamp": self.timestamp,
            "success": self.success,
            "error_message": self.error_message
        }

        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()

    def verify_integrity(self) -> bool:
        """Verify audit event has not been tampered with"""
        if self.integrity_hash is None:
            return False

        current_hash = self._calculate_integrity_hash()
        return current_hash == self.integrity_hash

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'AuditEvent':
        """Create AuditEvent from dictionary"""
        return cls(**data)


class AuditLogger:
    """
    HIPAA-compliant audit logging system

    Features:
    - 7-year retention (2555 days)
    - Tamper-proof integrity verification
    - Append-only log storage
    - Automatic log rotation (monthly)
    - Comprehensive event tracking

    Usage:
        audit_logger = AuditLogger()
        audit_logger.log_event(
            user_id="user123",
            ip_address="192.168.1.1",
            event_type=AuditEventType.DOCUMENT_ACCESS,
            action="read",
            resource_type="document",
            resource_id="doc_456",
            success=True
        )
    """

    # HIPAA requirement: 7 years retention
    RETENTION_DAYS = 7 * 365  # 2555 days

    def __init__(self, log_dir: Optional[Path] = None):
        """
        Initialize audit logger

        Args:
            log_dir: Directory for audit log storage (default: ./audit_logs)
        """
        self.logger = logging.getLogger(__name__)

        # Set up log directory
        if log_dir is None:
            log_dir = Path(os.environ.get('AUDIT_LOG_DIR', './audit_logs'))

        self.log_dir = Path(log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"Audit logger initialized: {self.log_dir}")

    def log_event(
        self,
        user_id: str,
        ip_address: str,
        event_type: AuditEventType,
        action: str,
        resource_type: str,
        resource_id: Optional[str] = None,
        success: bool = True,
        error_message: Optional[str] = None,
        user_agent: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Log an audit event (HIPAA compliant)

        Args:
            user_id: User who performed the action
            ip_address: IP address of the request
            event_type: Type of event (from AuditEventType)
            action: Specific action (read, write, delete, etc.)
            resource_type: Type of resource accessed
            resource_id: Identifier of the resource
            success: Whether the action succeeded
            error_message: Error message if action failed
            user_agent: User agent string
            metadata: Additional metadata

        Returns:
            Event ID (UUID)

        Example:
            >>> audit_logger.log_event(
            ...     user_id="doctor_smith",
            ...     ip_address="192.168.1.100",
            ...     event_type=AuditEventType.PHI_ACCESS,
            ...     action="read",
            ...     resource_type="patient_record",
            ...     resource_id="patient_12345",
            ...     success=True,
            ...     metadata={"reason": "annual_checkup"}
            ... )
        """
        # Create audit event
        event = AuditEvent(
            event_id=str(uuid.uuid4()),
            user_id=user_id,
            ip_address=ip_address,
            user_agent=user_agent,
            event_type=event_type.value if isinstance(event_type, AuditEventType) else event_type,
            action=action,
            resource_type=resource_type,
            resource_id=resource_id,
            timestamp=datetime.now().isoformat(),
            success=success,
            error_message=error_message,
            metadata=metadata
        )

        # Write to log file (append-only)
        self._write_event(event)

        # Log to system logger for immediate visibility
        log_level = logging.INFO if success else logging.WARNING
        self.logger.log(
            log_level,
            f"Audit: {event_type.value if isinstance(event_type, AuditEventType) else event_type} | "
            f"user={user_id} | resource={resource_type}:{resource_id} | success={success}"
        )

        return event.event_id

    def _write_event(self, event: AuditEvent) -> None:
        """Write audit event to log file (append-only)"""
        # Get log file path (monthly rotation)
        log_file = self._get_log_file_path()

        # Write event as JSON line (append-only)
        try:
            with open(log_file, 'a') as f:
                json_line = json.dumps(event.to_dict())
                f.write(json_line + '\n')
        except Exception as e:
            self.logger.error(f"Failed to write audit event: {e}")
            raise SecurityError(f"Audit logging failed: {e}")

    def _get_log_file_path(self) -> Path:
        """Get log file path for current month (monthly rotation)"""
        now = datetime.now()
        filename = f"audit_{now.year}_{now.month:02d}.jsonl"
        return self.log_dir / filename

    def get_events(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        user_id: Optional[str] = None,
        event_type: Optional[AuditEventType] = None,
        resource_id: Optional[str] = None,
        success: Optional[bool] = None,
        limit: Optional[int] = None
    ) -> List[AuditEvent]:
        """
        Retrieve audit events with filtering

        Args:
            start_date: Filter events after this date
            end_date: Filter events before this date
            user_id: Filter by user ID
            event_type: Filter by event type
            resource_id: Filter by resource ID
            success: Filter by success status
            limit: Maximum number of events to return

        Returns:
            List of matching audit events
        """
        events = []

        # Get all log files in date range
        log_files = self._get_log_files_in_range(start_date, end_date)

        # Read and filter events
        for log_file in log_files:
            try:
                with open(log_file, 'r') as f:
                    for line in f:
                        if not line.strip():
                            continue

                        # Parse event
                        event_data = json.loads(line)
                        event = AuditEvent.from_dict(event_data)

                        # Apply filters
                        if not self._matches_filters(event, user_id, event_type, resource_id, success, start_date, end_date):
                            continue

                        events.append(event)

                        # Check limit
                        if limit and len(events) >= limit:
                            return events

            except Exception as e:
                self.logger.error(f"Error reading audit log {log_file}: {e}")

        return events

    def _get_log_files_in_range(
        self,
        start_date: Optional[datetime],
        end_date: Optional[datetime]
    ) -> List[Path]:
        """Get log files within date range"""
        all_log_files = sorted(self.log_dir.glob("audit_*.jsonl"))

        if not start_date and not end_date:
            return all_log_files

        filtered_files = []
        for log_file in all_log_files:
            # Parse year and month from filename
            try:
                parts = log_file.stem.split('_')
                if len(parts) >= 3:
                    year = int(parts[1])
                    month = int(parts[2])
                    file_date = datetime(year, month, 1)

                    # Check if file is in range
                    if start_date and file_date < start_date.replace(day=1):
                        continue
                    if end_date and file_date > end_date.replace(day=1):
                        continue

                    filtered_files.append(log_file)
            except (ValueError, IndexError):
                continue

        return filtered_files

    def _matches_filters(
        self,
        event: AuditEvent,
        user_id: Optional[str],
        event_type: Optional[AuditEventType],
        resource_id: Optional[str],
        success: Optional[bool],
        start_date: Optional[datetime],
        end_date: Optional[datetime]
    ) -> bool:
        """Check if event matches all filters"""
        if user_id and event.user_id != user_id:
            return False

        if event_type:
            filter_type = event_type.value if isinstance(event_type, AuditEventType) else event_type
            if event.event_type != filter_type:
                return False

        if resource_id and event.resource_id != resource_id:
            return False

        if success is not None and event.success != success:
            return False

        # Date filtering
        if start_date or end_date:
            event_time = datetime.fromisoformat(event.timestamp)
            if start_date and event_time < start_date:
                return False
            if end_date and event_time > end_date:
                return False

        return True

    def verify_log_integrity(self, log_file: Optional[Path] = None) -> Dict[str, Any]:
        """
        Verify integrity of audit logs (detect tampering)

        Args:
            log_file: Specific log file to verify (default: all logs)

        Returns:
            Dictionary with verification results
        """
        if log_file:
            log_files = [log_file]
        else:
            log_files = sorted(self.log_dir.glob("audit_*.jsonl"))

        results = {
            "total_events": 0,
            "verified_events": 0,
            "tampered_events": 0,
            "tampered_event_ids": []
        }

        for log_file in log_files:
            try:
                with open(log_file, 'r') as f:
                    for line in f:
                        if not line.strip():
                            continue

                        results["total_events"] += 1

                        # Parse and verify event
                        event_data = json.loads(line)
                        event = AuditEvent.from_dict(event_data)

                        if event.verify_integrity():
                            results["verified_events"] += 1
                        else:
                            results["tampered_events"] += 1
                            results["tampered_event_ids"].append(event.event_id)
                            self.logger.error(f"Tampered audit event detected: {event.event_id}")

            except Exception as e:
                self.logger.error(f"Error verifying audit log {log_file}: {e}")

        return results

    def cleanup_old_logs(self, retention_days: Optional[int] = None) -> int:
        """
        Clean up audit logs older than retention period

        Args:
            retention_days: Retention period in days (default: 7 years = 2555 days)

        Returns:
            Number of log files deleted

        Note:
            HIPAA requires 7-year retention for audit logs.
            Only call this method if you understand the compliance implications.
        """
        if retention_days is None:
            retention_days = self.RETENTION_DAYS

        cutoff_date = datetime.now() - timedelta(days=retention_days)
        deleted_count = 0

        # Find old log files
        for log_file in self.log_dir.glob("audit_*.jsonl"):
            try:
                # Parse date from filename
                parts = log_file.stem.split('_')
                if len(parts) >= 3:
                    year = int(parts[1])
                    month = int(parts[2])
                    file_date = datetime(year, month, 1)

                    # Delete if older than retention period
                    if file_date < cutoff_date:
                        log_file.unlink()
                        deleted_count += 1
                        self.logger.info(f"Deleted old audit log: {log_file.name}")

            except (ValueError, IndexError) as e:
                self.logger.warning(f"Could not parse log file date: {log_file.name} - {e}")

        return deleted_count

    def get_statistics(self, days: int = 30) -> Dict[str, Any]:
        """
        Get audit log statistics for the past N days

        Args:
            days: Number of days to analyze

        Returns:
            Dictionary with statistics
        """
        start_date = datetime.now() - timedelta(days=days)
        events = self.get_events(start_date=start_date)

        stats = {
            "total_events": len(events),
            "date_range_days": days,
            "events_by_type": {},
            "events_by_user": {},
            "success_rate": 0.0,
            "failed_events": 0,
            "unique_users": set(),
            "unique_resources": set()
        }

        # Analyze events
        successful_events = 0
        for event in events:
            # Count by type
            stats["events_by_type"][event.event_type] = \
                stats["events_by_type"].get(event.event_type, 0) + 1

            # Count by user
            stats["events_by_user"][event.user_id] = \
                stats["events_by_user"].get(event.user_id, 0) + 1

            # Track success
            if event.success:
                successful_events += 1
            else:
                stats["failed_events"] += 1

            # Track unique users and resources
            stats["unique_users"].add(event.user_id)
            if event.resource_id:
                stats["unique_resources"].add(event.resource_id)

        # Calculate success rate
        if len(events) > 0:
            stats["success_rate"] = successful_events / len(events)

        # Convert sets to counts
        stats["unique_users"] = len(stats["unique_users"])
        stats["unique_resources"] = len(stats["unique_resources"])

        return stats


# Singleton instance for easy access
_security_manager = None
_audit_logger = None

def get_security_manager() -> SecurityManager:
    """Get or create singleton SecurityManager instance"""
    global _security_manager
    if _security_manager is None:
        _security_manager = SecurityManager()
    return _security_manager


def get_audit_logger() -> AuditLogger:
    """Get or create singleton AuditLogger instance"""
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger


# Convenience functions - Security
def validate_path(file_path: Path, operation: str = "access") -> Path:
    """Convenience function to validate path"""
    return get_security_manager().validate_path(file_path, operation)


def validate_file_type(file_path: Path) -> bool:
    """Convenience function to validate file type"""
    return get_security_manager().validate_file_type(file_path)


def calculate_file_hash(file_path: Path, algorithm: str = 'sha256') -> str:
    """Convenience function to calculate file hash"""
    return get_security_manager().calculate_file_hash(file_path, algorithm)


def sanitize_filename(filename: str) -> str:
    """Convenience function to sanitize filename"""
    return get_security_manager().sanitize_filename(filename)


# Convenience functions - Audit Logging (CR-4)
def log_audit_event(
    user_id: str,
    ip_address: str,
    event_type: AuditEventType,
    action: str,
    resource_type: str,
    resource_id: Optional[str] = None,
    success: bool = True,
    error_message: Optional[str] = None,
    user_agent: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None
) -> str:
    """
    Convenience function to log audit event

    Example:
        >>> from ocr_service.core.security import log_audit_event, AuditEventType
        >>> log_audit_event(
        ...     user_id="doctor_smith",
        ...     ip_address="192.168.1.100",
        ...     event_type=AuditEventType.PHI_ACCESS,
        ...     action="read",
        ...     resource_type="patient_record",
        ...     resource_id="patient_12345",
        ...     success=True
        ... )
    """
    return get_audit_logger().log_event(
        user_id=user_id,
        ip_address=ip_address,
        event_type=event_type,
        action=action,
        resource_type=resource_type,
        resource_id=resource_id,
        success=success,
        error_message=error_message,
        user_agent=user_agent,
        metadata=metadata
    )


def get_audit_events(
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    user_id: Optional[str] = None,
    event_type: Optional[AuditEventType] = None,
    resource_id: Optional[str] = None,
    success: Optional[bool] = None,
    limit: Optional[int] = None
) -> List[AuditEvent]:
    """Convenience function to retrieve audit events"""
    return get_audit_logger().get_events(
        start_date=start_date,
        end_date=end_date,
        user_id=user_id,
        event_type=event_type,
        resource_id=resource_id,
        success=success,
        limit=limit
    )


def verify_audit_log_integrity(log_file: Optional[Path] = None) -> Dict[str, Any]:
    """Convenience function to verify audit log integrity"""
    return get_audit_logger().verify_log_integrity(log_file=log_file)


def cleanup_old_audit_logs(retention_days: Optional[int] = None) -> int:
    """Convenience function to cleanup old audit logs"""
    return get_audit_logger().cleanup_old_logs(retention_days=retention_days)


def get_audit_statistics(days: int = 30) -> Dict[str, Any]:
    """Convenience function to get audit statistics"""
    return get_audit_logger().get_statistics(days=days)