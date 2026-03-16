"""
Production Environment Configuration

HIPAA-compliant production settings for healthcare OCR system.
"""

import os
from .base_config import BaseConfig

class ProductionConfig(BaseConfig):
    """Production environment configuration"""
    
    # Environment
    ENVIRONMENT = "production"
    DEBUG = False
    LOG_LEVEL = "WARNING"
    
    # Security - MUST be set via environment variables
    SECRET_KEY = os.environ.get('SECRET_KEY')
    JWT_SECRET_KEY = os.environ.get('JWT_SECRET_KEY') 
    ENCRYPTION_KEY = os.environ.get('ENCRYPTION_KEY')
    
    # Database - Production database
    DATABASE_URL = os.environ.get('DATABASE_URL')
    REDIS_URL = os.environ.get('REDIS_URL')
    
    # HIPAA Compliance - Strict settings
    ENABLE_PHI_DETECTION = True
    ENABLE_AUDIT_LOGGING = True
    AUDIT_LOG_RETENTION_DAYS = 2555  # 7 years
    ENCRYPT_STORED_DATA = True
    MASK_PHI_IN_LOGS = True
    
    # Security headers
    SECURITY_HEADERS = {
        "X-Content-Type-Options": "nosniff",
        "X-Frame-Options": "DENY", 
        "X-XSS-Protection": "1; mode=block",
        "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
        "Content-Security-Policy": "default-src 'self'"
    }
    
    # Rate limiting - Conservative for production
    RATE_LIMIT_PER_MINUTE = 30
    RATE_LIMIT_PER_HOUR = 500
    
    # File processing - Secure limits
    MAX_FILE_SIZE_MB = 25
    PROCESSING_TIMEOUT_SECONDS = 180
    
    # Monitoring
    ENABLE_METRICS = True
    HEALTH_CHECK_INTERVAL = 60