#!/usr/bin/env python3
"""
Comprehensive Exception Management for Healthcare OCR System
Professional exception handling for all OCR orchestration components
"""

import logging
from typing import Optional, Dict, Any, List
from enum import Enum
from dataclasses import dataclass

logger = logging.getLogger(__name__)

class ErrorSeverity(Enum):
    """Error severity levels for healthcare OCR operations"""
    LOW = "low"                    # Minor issues, system continues normally
    MEDIUM = "medium"              # Important issues, may affect quality
    HIGH = "high"                  # Critical issues, major functionality affected
    CRITICAL = "critical"          # System-breaking issues, immediate attention required

class ErrorCategory(Enum):
    """Categories of errors in healthcare OCR system"""
    CONFIGURATION = "configuration"     # Setup and config issues
    ENGINE_FAILURE = "engine_failure"   # OCR engine specific failures
    DOCUMENT_INVALID = "document_invalid"  # Invalid or corrupt documents
    PROCESSING = "processing"           # General processing errors
    MEMORY = "memory"                   # Memory allocation issues
    NETWORK = "network"                 # Network and download issues
    MEDICAL_VALIDATION = "medical_validation"  # Medical domain validation errors
    ORCHESTRATION = "orchestration"    # Multi-engine coordination errors
    PERFORMANCE = "performance"        # Performance and timeout issues
    SECURITY = "security"              # Security and HIPAA compliance issues

@dataclass
class ErrorContext:
    """Rich error context for healthcare OCR operations"""
    component: str
    operation: str
    document_id: Optional[str] = None
    engine_name: Optional[str] = None
    file_path: Optional[str] = None
    processing_stage: Optional[str] = None
    additional_data: Optional[Dict[str, Any]] = None

class HealthcareOCRException(Exception):
    """Enhanced base exception class for healthcare OCR system"""
    
    def __init__(
        self,
        message: str,
        category: Optional[ErrorCategory] = None,
        severity: Optional[ErrorSeverity] = None,
        context: Optional[ErrorContext] = None,
        original_exception: Optional[Exception] = None,
        recovery_suggestions: Optional[List[str]] = None
    ):
        super().__init__(message)
        self.message = message
        self.category = category or ErrorCategory.PROCESSING
        self.severity = severity or ErrorSeverity.MEDIUM
        self.context = context
        self.original_exception = original_exception
        self.recovery_suggestions = recovery_suggestions or []
        
        # Log the exception
        self._log_exception()
    
    def _log_exception(self):
        """Log the exception with appropriate level based on severity"""
        log_data = {
            'error_message': self.message,  # Changed from 'message' to avoid LogRecord conflict
            'category': self.category.value,
            'severity': self.severity.value,
            'component': self.context.component if self.context else 'unknown',
            'operation': self.context.operation if self.context else 'unknown'
        }
        
        if self.context and self.context.document_id:
            log_data['document_id'] = self.context.document_id
        
        if self.original_exception:
            log_data['original_error'] = str(self.original_exception)
        
        log_message = f"Healthcare OCR Error: {self.message}"
        
        if self.severity == ErrorSeverity.CRITICAL:
            logger.critical(log_message, extra=log_data)
        elif self.severity == ErrorSeverity.HIGH:
            logger.error(log_message, extra=log_data)
        elif self.severity == ErrorSeverity.MEDIUM:
            logger.warning(log_message, extra=log_data)
        else:
            logger.info(log_message, extra=log_data)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert exception to dictionary for API responses"""
        return {
            'error_type': self.__class__.__name__,
            'message': self.message,
            'category': self.category.value,
            'severity': self.severity.value,
            'context': {
                'component': self.context.component if self.context else None,
                'operation': self.context.operation if self.context else None,
                'document_id': self.context.document_id if self.context else None,
                'engine_name': self.context.engine_name if self.context else None,
                'file_path': self.context.file_path if self.context else None,
                'processing_stage': self.context.processing_stage if self.context else None,
                'additional_data': self.context.additional_data if self.context else None
            },
            'recovery_suggestions': self.recovery_suggestions,
            'original_exception': str(self.original_exception) if self.original_exception else None
        }

# Enhanced Existing Exception Classes

class OCRException(HealthcareOCRException):
    """Exception related to OCR processing"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None, 
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=message,
            category=ErrorCategory.PROCESSING,
            severity=ErrorSeverity.MEDIUM,
            context=context,
            original_exception=original_exception
        )

class PreprocessingException(OCRException):
    """Exception during image preprocessing"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=f"Preprocessing failed: {message}",
            context=context,
            original_exception=original_exception
        )

class ImageProcessingError(PreprocessingException):
    """Exception during image processing operations (layout analysis, enhancement, etc.)"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=message,  # Don't add prefix since PreprocessingException already does
            context=context,
            original_exception=original_exception
        )

class PDFException(OCRException):
    """Exception during PDF processing"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=f"PDF processing failed: {message}",
            context=context,
            original_exception=original_exception
        )

class NLPException(HealthcareOCRException):
    """Exception related to NLP processing"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=message,
            category=ErrorCategory.PROCESSING,
            severity=ErrorSeverity.MEDIUM,
            context=context,
            original_exception=original_exception
        )

class ModelLoadException(NLPException):
    """Exception when loading NLP models"""
    def __init__(self, model_name: str, message: str = "", context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=f"Failed to load model '{model_name}': {message}",
            context=context,
            original_exception=original_exception
        )

class EntityExtractionException(NLPException):
    """Exception during entity extraction"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=f"Entity extraction failed: {message}",
            context=context,
            original_exception=original_exception
        )

class ValidationException(HealthcareOCRException):
    """Exception during medical data validation"""
    def __init__(self, message: str, validation_type: str = "", context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=f"Validation failed {validation_type}: {message}",
            category=ErrorCategory.MEDICAL_VALIDATION,
            severity=ErrorSeverity.MEDIUM,
            context=context,
            original_exception=original_exception
        )

# Alias for compatibility with existing imports
ValidationError = ValidationException

class MemoryException(HealthcareOCRException):
    """Exception related to memory constraints"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=message,
            category=ErrorCategory.MEMORY,
            severity=ErrorSeverity.HIGH,
            context=context,
            original_exception=original_exception,
            recovery_suggestions=[
                "Reduce batch size",
                "Enable memory management",
                "Process documents sequentially",
                "Increase available system memory"
            ]
        )

class CacheException(HealthcareOCRException):
    """Exception related to caching operations"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=f"Cache operation failed: {message}",
            category=ErrorCategory.PROCESSING,
            severity=ErrorSeverity.LOW,
            context=context,
            original_exception=original_exception
        )

class PipelineException(HealthcareOCRException):
    """Exception in the processing pipeline"""
    def __init__(self, message: str, stage: str = "", context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=f"Pipeline failure {stage}: {message}",
            category=ErrorCategory.ORCHESTRATION,
            severity=ErrorSeverity.HIGH,
            context=context,
            original_exception=original_exception
        )

class ProcessingException(HealthcareOCRException):
    """Exception during document processing"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=message,
            category=ErrorCategory.PROCESSING,
            severity=ErrorSeverity.MEDIUM,
            context=context,
            original_exception=original_exception
        )

class ConfigurationException(HealthcareOCRException):
    """Exception related to configuration"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=message,
            category=ErrorCategory.CONFIGURATION,
            severity=ErrorSeverity.HIGH,
            context=context,
            original_exception=original_exception,
            recovery_suggestions=[
                "Check system configuration files",
                "Verify library installation",
                "Review environment variables",
                "Consult installation documentation"
            ]
        )

class ClassificationException(NLPException):
    """Exception during document classification"""
    def __init__(self, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None):
        super().__init__(
            message=f"Document classification failed: {message}",
            context=context,
            original_exception=original_exception
        )

# New Exception Classes for Orchestration

class EngineFailureException(HealthcareOCRException):
    """Exceptions related to OCR engine failures"""
    
    def __init__(self, engine_name: str, message: str, context: Optional[ErrorContext] = None,
                 original_exception: Optional[Exception] = None, can_fallback: bool = True):
        self.engine_name = engine_name
        self.can_fallback = can_fallback
        
        severity = ErrorSeverity.MEDIUM if can_fallback else ErrorSeverity.HIGH
        suggestions = [
            f"Try alternative OCR engine",
            f"Check {engine_name} configuration",
            "Verify input document format",
            "Review engine-specific parameters"
        ] if can_fallback else [
            f"Critical failure in {engine_name}",
            "Manual intervention required",
            "Check system resources",
            "Contact system administrator"
        ]
        
        super().__init__(
            message=f"{engine_name} engine failure: {message}",
            category=ErrorCategory.ENGINE_FAILURE,
            severity=severity,
            context=context,
            original_exception=original_exception,
            recovery_suggestions=suggestions
        )

class DocumentInvalidException(HealthcareOCRException):
    """Exceptions related to invalid or corrupt documents"""
    
    def __init__(self, message: str, file_path: Optional[str] = None,
                 context: Optional[ErrorContext] = None, original_exception: Optional[Exception] = None):
        super().__init__(
            message=message,
            category=ErrorCategory.DOCUMENT_INVALID,
            severity=ErrorSeverity.MEDIUM,
            context=context,
            original_exception=original_exception,
            recovery_suggestions=[
                "Verify document file integrity",
                "Check supported file formats",
                "Try document repair tools",
                "Obtain new copy of document"
            ]
        )

class OrchestrationException(HealthcareOCRException):
    """Exceptions related to multi-engine orchestration"""
    
    def __init__(self, message: str, failed_engines: Optional[List[str]] = None,
                 context: Optional[ErrorContext] = None, original_exception: Optional[Exception] = None):
        self.failed_engines = failed_engines or []
        
        super().__init__(
            message=message,
            category=ErrorCategory.ORCHESTRATION,
            severity=ErrorSeverity.HIGH,
            context=context,
            original_exception=original_exception,
            recovery_suggestions=[
                "Check individual engine status",
                "Review orchestration configuration",
                "Enable single-engine fallback",
                "Restart orchestration service"
            ]
        )

class PerformanceException(HealthcareOCRException):
    """Exceptions related to performance and timeouts"""
    
    def __init__(self, message: str, operation_timeout: Optional[float] = None,
                 context: Optional[ErrorContext] = None, original_exception: Optional[Exception] = None):
        self.operation_timeout = operation_timeout
        
        super().__init__(
            message=message,
            category=ErrorCategory.PERFORMANCE,
            severity=ErrorSeverity.MEDIUM,
            context=context,
            original_exception=original_exception,
            recovery_suggestions=[
                "Increase timeout limits",
                "Optimize processing parameters",
                "Use parallel processing",
                "Reduce document complexity"
            ]
        )

class SecurityException(HealthcareOCRException):
    """Exceptions related to security and HIPAA compliance"""
    
    def __init__(self, message: str, security_violation: Optional[str] = None,
                 context: Optional[ErrorContext] = None, original_exception: Optional[Exception] = None):
        super().__init__(
            message=message,
            category=ErrorCategory.SECURITY,
            severity=ErrorSeverity.CRITICAL,
            context=context,
            original_exception=original_exception,
            recovery_suggestions=[
                "Review security policies",
                "Check HIPAA compliance",
                "Verify access controls",
                "Contact security team"
            ]
        )

# Exception Management Utilities

class ExceptionManager:
    """Centralized exception management for healthcare OCR system"""
    
    def __init__(self):
        self.error_counts: Dict[str, int] = {}
        self.recovery_attempts: Dict[str, int] = {}
        self.max_recovery_attempts = 3
    
    def handle_exception(self, exception: Exception, context: Optional[ErrorContext] = None) -> HealthcareOCRException:
        """Convert any exception to HealthcareOCRException with proper context"""
        
        if isinstance(exception, HealthcareOCRException):
            return exception
        
        # Determine exception category based on exception type
        category = self._categorize_exception(exception)
        severity = self._determine_severity(exception, category)
        
        # Create context if not provided
        if context is None:
            context = ErrorContext(
                component="unknown",
                operation="unknown",
                additional_data={"exception_type": type(exception).__name__}
            )
        
        # Map common exceptions to specific healthcare OCR exceptions
        if isinstance(exception, (ImportError, ModuleNotFoundError)):
            return ConfigurationException(
                message=f"Library configuration error: {str(exception)}",
                context=context,
                original_exception=exception
            )
        elif isinstance(exception, FileNotFoundError):
            return DocumentInvalidException(
                message=f"Document file not found: {str(exception)}",
                context=context,
                original_exception=exception
            )
        elif isinstance(exception, MemoryError):
            return MemoryException(
                message=f"Memory allocation failed: {str(exception)}",
                context=context,
                original_exception=original_exception
            )
        elif isinstance(exception, TimeoutError):
            return PerformanceException(
                message=f"Operation timeout: {str(exception)}",
                context=context,
                original_exception=exception
            )
        else:
            return ProcessingException(
                message=f"Processing error: {str(exception)}",
                context=context,
                original_exception=exception
            )
    
    def _categorize_exception(self, exception: Exception) -> ErrorCategory:
        """Categorize exception based on type"""
        if isinstance(exception, (ImportError, ModuleNotFoundError)):
            return ErrorCategory.CONFIGURATION
        elif isinstance(exception, FileNotFoundError):
            return ErrorCategory.DOCUMENT_INVALID
        elif isinstance(exception, MemoryError):
            return ErrorCategory.MEMORY
        elif isinstance(exception, TimeoutError):
            return ErrorCategory.PERFORMANCE
        else:
            return ErrorCategory.PROCESSING
    
    def _determine_severity(self, exception: Exception, category: ErrorCategory) -> ErrorSeverity:
        """Determine severity based on exception and category"""
        if isinstance(exception, (MemoryError, SystemError)):
            return ErrorSeverity.CRITICAL
        elif isinstance(exception, (ImportError, ModuleNotFoundError)):
            return ErrorSeverity.HIGH
        elif isinstance(exception, (TimeoutError, ConnectionError)):
            return ErrorSeverity.MEDIUM
        else:
            return ErrorSeverity.LOW
    
    def can_retry(self, error_key: str) -> bool:
        """Check if operation can be retried"""
        attempts = self.recovery_attempts.get(error_key, 0)
        return attempts < self.max_recovery_attempts
    
    def record_recovery_attempt(self, error_key: str):
        """Record a recovery attempt"""
        self.recovery_attempts[error_key] = self.recovery_attempts.get(error_key, 0) + 1
    
    def reset_recovery_attempts(self, error_key: str):
        """Reset recovery attempts for successful operation"""
        if error_key in self.recovery_attempts:
            del self.recovery_attempts[error_key]
    
    def get_error_statistics(self) -> Dict[str, Any]:
        """Get error statistics for monitoring"""
        return {
            'total_errors': sum(self.error_counts.values()),
            'error_counts_by_type': self.error_counts.copy(),
            'active_recovery_attempts': len(self.recovery_attempts),
            'max_recovery_attempts': self.max_recovery_attempts
        }

# Decorator for exception handling
def handle_ocr_exceptions(component: str = "unknown", operation: str = "unknown"):
    """Decorator to automatically handle exceptions in OCR operations"""
    def decorator(func):
        def wrapper(*args, **kwargs):
            exception_manager = ExceptionManager()
            try:
                return func(*args, **kwargs)
            except Exception as e:
                context = ErrorContext(
                    component=component,
                    operation=operation,
                    additional_data={
                        'function': func.__name__,
                        'args_count': len(args),
                        'kwargs_keys': list(kwargs.keys())
                    }
                )
                ocr_exception = exception_manager.handle_exception(e, context)
                raise ocr_exception
        return wrapper
    return decorator