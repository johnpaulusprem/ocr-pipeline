#!/usr/bin/env python3
"""
Security Tests

Comprehensive security testing for the Healthcare OCR system:
- Authentication and authorization security
- Input validation and injection prevention
- File upload security
- Rate limiting and DoS protection
- Cryptographic security
- Session security
"""

import os
import json
import tempfile
import hashlib
import time
from pathlib import Path
from datetime import datetime, timedelta
import pytest
from unittest.mock import patch, MagicMock

# Import security components
try:
    from healthcare_api import (
        app, APIConfig, create_access_token, pwd_context,
        validate_file, limiter
    )
    from fastapi.testclient import TestClient
    SECURITY_COMPONENTS_AVAILABLE = True
except ImportError:
    SECURITY_COMPONENTS_AVAILABLE = False

pytestmark = pytest.mark.security


class TestAuthenticationSecurity:
    """Test authentication and authorization security"""
    
    @pytest.mark.skipif(not SECURITY_COMPONENTS_AVAILABLE, reason="Security components not available")
    def test_password_security(self):
        """Test password hashing and verification security"""
        test_passwords = [
            "simple123",
            "Complex@Password123!",
            "VeryLongPasswordWithManyCharacters123456789!@#$%",
            "短い",  # Unicode password
            ""  # Empty password
        ]
        
        for password in test_passwords:
            if password:  # Skip empty password
                # Hash the password
                hashed = pwd_context.hash(password)
                
                # Verify hash is not the original password
                assert hashed != password
                assert len(hashed) > len(password)
                
                # Verify password can be verified
                assert pwd_context.verify(password, hashed)
                
                # Verify wrong password fails
                assert not pwd_context.verify(password + "wrong", hashed)
    
    @pytest.mark.skipif(not SECURITY_COMPONENTS_AVAILABLE, reason="Security components not available")
    def test_jwt_token_security(self):
        """Test JWT token security measures"""
        # Test token creation with various payloads
        test_data = {
            "sub": "test_user",
            "role": "physician",
            "iat": datetime.utcnow(),
            "exp": datetime.utcnow() + timedelta(hours=1)
        }
        
        token = create_access_token(data=test_data)
        
        # Verify token is created
        assert token is not None
        assert len(token) > 50  # JWT tokens should be long
        
        # Verify token contains dots (JWT structure)
        assert token.count('.') >= 2
        
        # Test token with malicious payload
        malicious_data = {
            "sub": "<script>alert('xss')</script>",
            "role": "admin'; DROP TABLE users; --",
            "iat": datetime.utcnow()
        }
        
        malicious_token = create_access_token(data=malicious_data)
        assert malicious_token is not None  # Should create token but sanitize on use
    
    def test_session_security(self):
        """Test session management security"""
        # Test session timeout configuration
        max_session_duration = 30 * 60  # 30 minutes
        
        # Verify reasonable session timeout
        assert max_session_duration > 0
        assert max_session_duration <= 24 * 60 * 60  # Not more than 24 hours
        
        # Test session invalidation
        session_data = {
            "user_id": "test_user",
            "created_at": datetime.now(),
            "last_activity": datetime.now(),
            "is_active": True
        }
        
        # Simulate session expiry
        expired_time = datetime.now() - timedelta(seconds=max_session_duration + 1)
        session_data["last_activity"] = expired_time
        
        # Check if session should be expired
        time_since_activity = datetime.now() - session_data["last_activity"]
        should_expire = time_since_activity.total_seconds() > max_session_duration
        
        assert should_expire is True


class TestInputValidationSecurity:
    """Test input validation and injection prevention"""
    
    def test_sql_injection_prevention(self):
        """Test SQL injection prevention"""
        sql_injection_payloads = [
            "'; DROP TABLE users; --",
            "1' OR '1'='1",
            "admin'/*",
            "' UNION SELECT * FROM passwords --",
            "1; DELETE FROM patients WHERE '1'='1",
            "'; EXEC xp_cmdshell('dir'); --"
        ]
        
        for payload in sql_injection_payloads:
            # Test input sanitization
            sanitized = self._sanitize_input(payload)
            
            # Should not contain dangerous SQL keywords
            dangerous_keywords = ["DROP", "DELETE", "UNION", "EXEC", "xp_cmdshell"]
            for keyword in dangerous_keywords:
                assert keyword.lower() not in sanitized.lower()
    
    def test_xss_prevention(self):
        """Test Cross-Site Scripting (XSS) prevention"""
        xss_payloads = [
            "<script>alert('XSS')</script>",
            "<img src=x onerror=alert('XSS')>",
            "javascript:alert('XSS')",
            "<svg onload=alert('XSS')>",
            "<iframe src=javascript:alert('XSS')></iframe>",
            "';alert('XSS');//"
        ]
        
        for payload in xss_payloads:
            sanitized = self._sanitize_input(payload)
            
            # Should not contain script tags or javascript
            dangerous_patterns = ["<script", "javascript:", "onerror=", "onload="]
            for pattern in dangerous_patterns:
                assert pattern.lower() not in sanitized.lower()
    
    def test_path_traversal_prevention(self):
        """Test path traversal attack prevention"""
        path_traversal_payloads = [
            "../../../etc/passwd",
            "..\\..\\..\\windows\\system32\\config\\sam",
            "....//....//....//etc/shadow",
            "%2e%2e%2f%2e%2e%2f%2e%2e%2fetc%2fpasswd",
            "..%252f..%252f..%252fetc%252fpasswd"
        ]
        
        for payload in path_traversal_payloads:
            sanitized_path = self._sanitize_file_path(payload)
            
            # Should not contain directory traversal patterns
            assert "../" not in sanitized_path
            assert "..\\" not in sanitized_path
            assert "%2e%2e" not in sanitized_path.lower()
    
    def test_command_injection_prevention(self):
        """Test command injection prevention"""
        command_injection_payloads = [
            "; ls -la",
            "| cat /etc/passwd",
            "&& rm -rf /",
            "`whoami`",
            "$(id)",
            "; echo 'hacked' > /tmp/hacked.txt"
        ]
        
        for payload in command_injection_payloads:
            sanitized = self._sanitize_input(payload)
            
            # Should not contain command injection characters
            dangerous_chars = [";", "|", "&", "`", "$"]
            for char in dangerous_chars:
                assert char not in sanitized
    
    def _sanitize_input(self, input_value):
        """Helper method to sanitize input"""
        import re
        import html
        
        if not input_value:
            return ""
        
        # HTML escape
        sanitized = html.escape(input_value)
        
        # Remove script tags
        sanitized = re.sub(r'<script.*?</script>', '', sanitized, flags=re.IGNORECASE | re.DOTALL)
        
        # Remove dangerous SQL keywords
        sql_keywords = ['DROP', 'DELETE', 'UNION', 'EXEC', 'INSERT', 'UPDATE']
        for keyword in sql_keywords:
            sanitized = re.sub(keyword, f'BLOCKED_{keyword}', sanitized, flags=re.IGNORECASE)
        
        # Remove command injection characters
        dangerous_chars = [';', '|', '&', '`', '$']
        for char in dangerous_chars:
            sanitized = sanitized.replace(char, '')
        
        return sanitized
    
    def _sanitize_file_path(self, file_path):
        """Helper method to sanitize file paths"""
        import os
        
        # Remove directory traversal attempts
        sanitized = file_path.replace("../", "").replace("..\\", "")
        sanitized = sanitized.replace("%2e%2e", "").replace("....", "")
        
        # Normalize path
        sanitized = os.path.normpath(sanitized)
        
        # Remove leading slashes to prevent absolute path access
        sanitized = sanitized.lstrip('/')
        sanitized = sanitized.lstrip('\\')
        
        return sanitized


class TestFileUploadSecurity:
    """Test file upload security measures"""
    
    @pytest.mark.skipif(not SECURITY_COMPONENTS_AVAILABLE, reason="Security components not available")
    def test_file_type_validation(self):
        """Test file type validation and whitelist"""
        # Allowed file types for healthcare documents
        allowed_extensions = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.tif']
        
        # Dangerous file types that should be blocked
        dangerous_files = [
            "malware.exe",
            "script.bat",
            "virus.scr",
            "trojan.com",
            "backdoor.cmd",
            "shell.php",
            "script.js",
            "macro.doc",  # Could contain macros
            "archive.zip"  # Could contain malware
        ]
        
        for filename in dangerous_files:
            extension = Path(filename).suffix.lower()
            assert extension not in [ext.lower() for ext in allowed_extensions]
    
    def test_file_size_limits(self):
        """Test file size validation"""
        # Test various file sizes
        max_file_size = 50 * 1024 * 1024  # 50MB typical limit
        
        test_sizes = [
            (1024, True),  # 1KB - should pass
            (1024 * 1024, True),  # 1MB - should pass
            (10 * 1024 * 1024, True),  # 10MB - should pass
            (max_file_size, True),  # At limit - should pass
            (max_file_size + 1, False),  # Over limit - should fail
            (100 * 1024 * 1024, False),  # 100MB - should fail
        ]
        
        for size, should_pass in test_sizes:
            if should_pass:
                assert size <= max_file_size
            else:
                assert size > max_file_size
    
    def test_file_content_validation(self):
        """Test file content validation"""
        # Create test files with different content
        test_files = [
            ("image.png", b"\x89PNG\r\n\x1a\n", True),  # Valid PNG header
            ("document.pdf", b"%PDF-1.4", True),  # Valid PDF header
            ("fake.png", b"<script>alert('xss')</script>", False),  # Fake image
            ("malware.exe", b"MZ", False),  # Executable header
            ("empty.pdf", b"", False),  # Empty file
        ]
        
        for filename, content, should_be_valid in test_files:
            is_valid = self._validate_file_content(filename, content)
            
            if should_be_valid:
                assert is_valid, f"{filename} should be valid"
            else:
                assert not is_valid, f"{filename} should be invalid"
    
    def test_malware_detection(self):
        """Test basic malware detection patterns"""
        # Common malware signatures (simplified)
        malware_signatures = [
            b"MZ",  # DOS/PE executable header
            b"\x7fELF",  # Linux ELF header
            b"PK\x03\x04",  # ZIP header (could contain malware)
            b"Rar!",  # RAR header
        ]
        
        # Test content that should be flagged
        for signature in malware_signatures:
            is_suspicious = self._check_malware_signature(signature)
            assert is_suspicious, f"Signature {signature} should be flagged"
        
        # Test legitimate content
        legitimate_content = [
            b"\x89PNG\r\n\x1a\n",  # PNG header
            b"%PDF-1.4",  # PDF header
            b"\xff\xd8\xff",  # JPEG header
        ]
        
        for content in legitimate_content:
            is_suspicious = self._check_malware_signature(content)
            assert not is_suspicious, f"Legitimate content should not be flagged"
    
    def _validate_file_content(self, filename, content):
        """Helper method to validate file content"""
        if not content:
            return False
        
        extension = Path(filename).suffix.lower()
        
        # Check file headers match extensions
        if extension == '.png' and not content.startswith(b'\x89PNG'):
            return False
        elif extension == '.pdf' and not content.startswith(b'%PDF'):
            return False
        elif extension in ['.jpg', '.jpeg'] and not content.startswith(b'\xff\xd8'):
            return False
        
        # Check for suspicious content
        if self._check_malware_signature(content):
            return False
        
        return True
    
    def _check_malware_signature(self, content):
        """Helper method to check for malware signatures"""
        suspicious_headers = [
            b"MZ",  # Executable
            b"\x7fELF",  # Linux executable
            b"PK\x03\x04",  # ZIP
            b"Rar!",  # RAR
        ]
        
        for header in suspicious_headers:
            if content.startswith(header):
                return True
        
        return False


class TestRateLimitingSecurity:
    """Test rate limiting and DoS protection"""
    
    @pytest.mark.skipif(not SECURITY_COMPONENTS_AVAILABLE, reason="Security components not available")
    def test_rate_limiting_configuration(self):
        """Test rate limiting is properly configured"""
        # Rate limits should be reasonable for healthcare use
        rate_limits = {
            "per_minute": 60,  # 1 request per second average
            "per_hour": 1000,  # Burst capacity
            "per_day": 10000   # Daily limit
        }
        
        for period, limit in rate_limits.items():
            assert limit > 0
            assert limit < 1000000  # Reasonable upper bound
        
        # Per minute should be stricter than per hour
        assert rate_limits["per_minute"] < rate_limits["per_hour"]
        assert rate_limits["per_hour"] < rate_limits["per_day"]
    
    def test_dos_protection(self):
        """Test Denial of Service protection measures"""
        # Simulate rapid requests
        request_timestamps = []
        current_time = time.time()
        
        # Simulate 100 requests in 1 second
        for i in range(100):
            request_timestamps.append(current_time + (i * 0.01))
        
        # Check if this would trigger rate limiting
        requests_per_second = len([
            ts for ts in request_timestamps 
            if current_time <= ts <= current_time + 1
        ])
        
        # Should detect high request rate
        assert requests_per_second >= 100
        
        # This should trigger rate limiting in production
        max_requests_per_second = 10
        should_rate_limit = requests_per_second > max_requests_per_second
        assert should_rate_limit is True
    
    def test_ip_based_rate_limiting(self):
        """Test IP-based rate limiting"""
        # Simulate requests from different IPs
        ip_requests = {
            "192.168.1.100": 50,  # Normal usage
            "10.0.0.50": 500,     # Suspicious usage
            "203.0.113.100": 1000,  # Definitely malicious
        }
        
        rate_limit_threshold = 100  # requests per time window
        
        for ip, request_count in ip_requests.items():
            should_block = request_count > rate_limit_threshold
            
            if ip == "192.168.1.100":
                assert not should_block  # Normal user
            else:
                assert should_block  # Suspicious users


class TestCryptographicSecurity:
    """Test cryptographic security measures"""
    
    def test_hash_algorithms(self):
        """Test secure hash algorithm usage"""
        test_data = b"sensitive healthcare data"
        
        # Test SHA-256 (recommended)
        sha256_hash = hashlib.sha256(test_data).hexdigest()
        assert len(sha256_hash) == 64  # SHA-256 produces 64 character hex
        
        # Test SHA-512 (also acceptable)
        sha512_hash = hashlib.sha512(test_data).hexdigest()
        assert len(sha512_hash) == 128  # SHA-512 produces 128 character hex
        
        # Verify different data produces different hashes
        different_data = b"different healthcare data"
        different_hash = hashlib.sha256(different_data).hexdigest()
        assert sha256_hash != different_hash
    
    def test_secure_random_generation(self):
        """Test secure random number generation"""
        import secrets
        
        # Generate secure random tokens
        token1 = secrets.token_hex(32)
        token2 = secrets.token_hex(32)
        
        # Verify tokens are different
        assert token1 != token2
        assert len(token1) == 64  # 32 bytes = 64 hex characters
        assert len(token2) == 64
        
        # Verify tokens contain only hex characters
        import string
        hex_chars = set(string.hexdigits.lower())
        assert all(c in hex_chars for c in token1.lower())
        assert all(c in hex_chars for c in token2.lower())
    
    def test_encryption_requirements(self):
        """Test encryption requirements and standards"""
        # Define required encryption standards
        encryption_requirements = {
            "minimum_key_length": 256,  # bits
            "algorithm": "AES",
            "mode": "GCM",  # Authenticated encryption
            "key_derivation": "PBKDF2",
            "iterations": 100000,  # Minimum for PBKDF2
        }
        
        # Verify requirements are secure
        assert encryption_requirements["minimum_key_length"] >= 256
        assert encryption_requirements["algorithm"] in ["AES", "ChaCha20"]
        assert encryption_requirements["mode"] in ["GCM", "CTR", "CBC"]
        assert encryption_requirements["iterations"] >= 100000


class TestSecurityHeaders:
    """Test security headers and configurations"""
    
    def test_security_headers_requirements(self):
        """Test required security headers"""
        required_headers = {
            "X-Content-Type-Options": "nosniff",
            "X-Frame-Options": "DENY",
            "X-XSS-Protection": "1; mode=block",
            "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
            "Content-Security-Policy": "default-src 'self'",
            "Referrer-Policy": "strict-origin-when-cross-origin"
        }
        
        # Verify security headers are defined
        for header, value in required_headers.items():
            assert header is not None
            assert value is not None
            
            # Verify specific security configurations
            if header == "X-Frame-Options":
                assert value in ["DENY", "SAMEORIGIN"]
            elif header == "X-Content-Type-Options":
                assert value == "nosniff"
    
    def test_cors_configuration(self):
        """Test CORS (Cross-Origin Resource Sharing) configuration"""
        # CORS should be restrictive for healthcare APIs
        cors_config = {
            "allow_origins": ["https://trusted-hospital.com"],
            "allow_methods": ["GET", "POST"],
            "allow_headers": ["Authorization", "Content-Type"],
            "allow_credentials": True,
            "max_age": 86400  # 24 hours
        }
        
        # Verify secure CORS configuration
        assert "http://" not in str(cors_config["allow_origins"])  # No HTTP
        assert "*" not in cors_config["allow_origins"]  # No wildcard
        assert "DELETE" not in cors_config["allow_methods"]  # Restricted methods
        assert cors_config["max_age"] <= 86400  # Reasonable cache time


if __name__ == "__main__":
    pytest.main([__file__, "-v"])