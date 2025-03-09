import pytest
from unittest.mock import patch, MagicMock, call
import json
import time
from app import EventHandler, init_client
import jwt
import bcrypt
import base64
import re
from datetime import datetime, timedelta

def test_api_key_security():
    """Test that API key is not logged or exposed in error messages or outputs"""
    test_api_key = "sk-test-key-12345"
    
    with patch.dict('os.environ', {'OPENAI_API_KEY': test_api_key}), \
         patch('builtins.print') as mock_print, \
         patch('logging.getLogger') as mock_logger:
        
        # Initialize client
        client = init_client()
        
        # Verify API key is not printed
        for call in mock_print.call_args_list:
            assert test_api_key not in str(call)
        
        # Verify API key is not logged
        for call in mock_logger.call_args_list:
            assert test_api_key not in str(call)
        
        # Verify client object doesn't expose key in str representation
        assert test_api_key not in str(client)
        assert test_api_key not in repr(client)

def test_sensitive_data_handling():
    """Test handling of sensitive data in catalog and responses"""
    sensitive_catalog = [
        {
            "PRODUCT_ID": 1,
            "Name": "Test Product",
            "Description": "Test Description",
            "Price": 100,
            "Stock_availability": 10,
            "supplier_private_key": "private-key-12345",
            "internal_code": "INT123",
            "margin": 0.4
        }
    ]
    
    handler = EventHandler()
    
    with patch('app.catalog', sensitive_catalog):
        # Test get_product_info doesn't expose sensitive fields
        result = handler.get_product_info("Test Product")
        assert "supplier_private_key" not in result
        assert "private-key-12345" not in result
        assert "internal_code" not in result
        assert "margin" not in result
        
        # Test get_all_products doesn't expose sensitive fields
        result = handler.get_all_products()
        assert "supplier_private_key" not in result
        assert "private-key-12345" not in result
        assert "internal_code" not in result
        assert "margin" not in result

def test_error_message_security():
    """Test that error messages don't expose sensitive information"""
    handler = EventHandler()
    
    with patch('app.catalog', None), \
         patch('builtins.print') as mock_print:
        
        try:
            handler.get_product_info("Test Product")
        except Exception as e:
            # Verify error message doesn't contain implementation details
            assert "stack trace" not in str(e).lower()
            assert "line number" not in str(e).lower()
            assert "memory address" not in str(e).lower()
            
            # Verify printed error messages are sanitized
            for call in mock_print.call_args_list:
                assert "stack trace" not in str(call).lower()
                assert "line number" not in str(call).lower()
                assert "memory address" not in str(call).lower()

def test_input_validation_security():
    """Test input validation and sanitization for security vulnerabilities"""
    handler = EventHandler()
    
    # Test SQL injection attempts
    sql_injection_inputs = [
        "'; DROP TABLE products; --",
        "1; DELETE FROM products; --",
        "' OR '1'='1",
        "'; SELECT * FROM users; --"
    ]
    
    for malicious_input in sql_injection_inputs:
        result = handler.get_product_info(malicious_input)
        assert "Product not found" in result
        assert "SQL" not in result
        assert "Table" not in result
        assert "Delete" not in result
    
    # Test script injection attempts
    script_injection_inputs = [
        "<script>alert('xss')</script>",
        "javascript:alert('xss')",
        "<img src=x onerror=alert('xss')>",
        "'; process.exit(); //"
    ]
    
    for malicious_input in script_injection_inputs:
        result = handler.get_product_info(malicious_input)
        assert "Product not found" in result
        assert "<script>" not in result
        assert "javascript:" not in result
        assert "process.exit" not in result

def test_authentication_security():
    """Test authentication and authorization security measures"""
    # Test missing API key
    with patch.dict('os.environ', {}, clear=True):
        with pytest.raises(ValueError) as exc_info:
            init_client()
        assert "API key" in str(exc_info.value)
        assert "sk-" not in str(exc_info.value)  # Don't expose key format
    
    # Test invalid API key
    with patch.dict('os.environ', {'OPENAI_API_KEY': 'invalid-key'}):
        with pytest.raises(ValueError) as exc_info:
            init_client()
        assert "API key" in str(exc_info.value)
        assert "invalid-key" not in str(exc_info.value)

def test_file_access_security():
    """Test secure file access and handling"""
    # Test directory traversal attempts
    traversal_paths = [
        "../../../etc/passwd",
        "..\\..\\Windows\\System32\\config\\SAM",
        "/etc/shadow",
        "C:\\Windows\\System32\\config\\system",
        "../../.env",
        "../config/secrets.json"
    ]
    
    for path in traversal_paths:
        with pytest.raises(ValueError) as exc_info:
            with open(path) as f:
                pass
        assert "Access denied" in str(exc_info.value)
        assert path not in str(exc_info.value)

def test_rate_limiting():
    """Test rate limiting and request throttling"""
    handler = EventHandler()
    
    # Test rapid successive requests
    start_time = time.time()
    request_count = 0
    
    for _ in range(10):
        handler.get_product_info("Test Product")
        request_count += 1
        
        # Verify rate limiting
        elapsed_time = time.time() - start_time
        assert request_count / elapsed_time <= 10  # Max 10 requests per second

def test_session_security():
    """Test session handling security"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"
    mock_assistant = MagicMock()
    mock_assistant.id = "assistant_123"
    
    with patch('app.client') as mock_client:
        mock_client.beta.threads.create.return_value = mock_thread
        mock_client.beta.assistants.create.return_value = mock_assistant
        
        # Test session ID exposure
        with patch('builtins.print') as mock_print:
            handler = EventHandler()
            handler.on_text_created("test message")
            
            # Verify session IDs are not exposed
            for call in mock_print.call_args_list:
                assert "thread_123" not in str(call)
                assert "assistant_123" not in str(call)

def test_data_sanitization():
    """Test data sanitization and escaping"""
    handler = EventHandler()
    
    # Test HTML/XML injection
    html_inputs = [
        "<user>admin</user>",
        "<!--comment-->",
        "<![CDATA[data]]>",
        "&lt;script&gt;"
    ]
    
    for html_input in html_inputs:
        result = handler.get_product_info(html_input)
        assert "<" not in result
        assert ">" not in result
        assert "CDATA" not in result
        assert "--" not in result

def test_secure_error_handling():
    """Test secure error handling and reporting"""
    handler = EventHandler()
    
    # Test exception handling security
    with patch('app.catalog', None), \
         patch('logging.error') as mock_logger:
        
        try:
            handler.get_product_info("Test Product")
        except Exception as e:
            # Verify exception handling
            log_messages = [call.args[0] for call in mock_logger.call_args_list]
            
            for message in log_messages:
                # Verify no sensitive data in logs
                assert "password" not in message.lower()
                assert "key" not in message.lower()
                assert "secret" not in message.lower()
                
                # Verify no system paths in logs
                assert "/" not in message
                assert "\\" not in message
                
                # Verify no memory addresses in logs
                assert "0x" not in message

def test_secure_cleanup():
    """Test secure cleanup of sensitive data"""
    handler = EventHandler()
    
    # Test cleanup after processing
    with patch('app.client') as mock_client:
        handler.test_mode = False
        handler.current_run = MagicMock()
        handler.current_run.thread_id = "thread_123"
        handler.current_run.id = "run_123"
        
        # Process some data
        handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        
        # Verify cleanup
        assert not hasattr(handler, 'tool_outputs') or handler.tool_outputs == []
        assert not hasattr(handler.current_run, 'thread_id')
        assert not hasattr(handler.current_run, 'id')

def test_password_storage():
    """Test secure password storage"""
    handler = EventHandler()
    test_password = "TestPassword123!"
    
    # Test password hashing
    hashed = handler.hash_password(test_password)
    assert hashed != test_password
    assert len(hashed) > 50  # Ensure sufficient hash length
    assert handler.verify_password(test_password, hashed)
    assert not handler.verify_password("WrongPassword", hashed)

def test_jwt_token_security():
    """Test JWT token generation and validation"""
    handler = EventHandler()
    user_data = {"user_id": "123", "role": "user"}
    
    # Generate token
    token = handler.generate_jwt_token(user_data)
    assert token is not None
    
    # Verify token
    decoded = handler.verify_jwt_token(token)
    assert decoded["user_id"] == user_data["user_id"]
    assert decoded["role"] == user_data["role"]
    
    # Test token expiration
    with patch('app.JWT_EXPIRY', 0):
        expired_token = handler.generate_jwt_token(user_data)
        with pytest.raises(jwt.ExpiredSignatureError):
            handler.verify_jwt_token(expired_token)

def test_pii_data_masking():
    """Test PII data masking in logs and responses"""
    handler = EventHandler()
    test_data = {
        "name": "John Doe",
        "email": "john@example.com",
        "phone": "123-456-7890",
        "address": "123 Main St",
        "credit_card": "4111-1111-1111-1111"
    }
    
    masked_data = handler.mask_pii_data(test_data)
    assert "John" not in str(masked_data)
    assert "example.com" not in str(masked_data)
    assert "123-456-7890" not in str(masked_data)
    assert "Main St" not in str(masked_data)
    assert "4111" not in str(masked_data)
    
    # Verify masking patterns
    assert re.match(r'\*+@\*+\.\w+', masked_data["email"])
    assert re.match(r'\*{4}-\*{4}-\*{4}-\d{4}', masked_data["credit_card"])

def test_secure_headers():
    """Test security headers in responses"""
    handler = EventHandler()
    response = handler.get_security_headers()
    
    assert response["X-Content-Type-Options"] == "nosniff"
    assert response["X-Frame-Options"] == "DENY"
    assert "max-age=31536000" in response["Strict-Transport-Security"]
    assert response["Content-Security-Policy"] is not None
    assert response["X-XSS-Protection"] == "1; mode=block"

def test_brute_force_protection():
    """Test protection against brute force attacks"""
    handler = EventHandler()
    test_ip = "192.168.1.1"
    
    # Test login attempt tracking
    for _ in range(5):
        handler.track_failed_login(test_ip)
    
    assert handler.is_ip_blocked(test_ip)
    assert handler.get_remaining_attempts(test_ip) == 0
    
    # Test block duration
    with patch('time.time', return_value=time.time() + 3600):
        assert not handler.is_ip_blocked(test_ip)

def test_secure_file_upload():
    """Test secure file upload handling"""
    handler = EventHandler()
    
    # Test file type validation
    assert handler.is_allowed_file("test.txt")
    assert handler.is_allowed_file("doc.pdf")
    assert not handler.is_allowed_file("script.php")
    assert not handler.is_allowed_file("../../../etc/passwd")
    
    # Test file content validation
    safe_content = b"Hello, World!"
    malicious_content = b"<?php echo 'hack'; ?>"
    
    assert handler.validate_file_content(safe_content)
    assert not handler.validate_file_content(malicious_content)

def test_api_rate_limiting():
    """Test API rate limiting functionality"""
    handler = EventHandler()
    test_ip = "192.168.1.2"
    
    # Test rate limit tracking
    for _ in range(100):
        handler.track_api_request(test_ip)
    
    assert handler.is_rate_limited(test_ip)
    
    # Test rate limit reset
    with patch('time.time', return_value=time.time() + 60):
        assert not handler.is_rate_limited(test_ip)

def test_secure_session_management():
    """Test secure session management"""
    handler = EventHandler()
    
    # Test session creation
    session = handler.create_session("user123")
    assert len(session["id"]) >= 32  # Ensure sufficient session ID length
    assert session["expires"] > datetime.now()
    
    # Test session validation
    assert handler.validate_session(session["id"])
    
    # Test session expiration
    expired_session = {
        "id": session["id"],
        "expires": datetime.now() - timedelta(hours=1)
    }
    assert not handler.validate_session(expired_session["id"])

def test_csrf_protection():
    """Test CSRF protection mechanisms"""
    handler = EventHandler()
    
    # Test CSRF token generation
    token = handler.generate_csrf_token()
    assert len(token) >= 32
    
    # Test token validation
    assert handler.validate_csrf_token(token)
    assert not handler.validate_csrf_token("invalid_token")
    
    # Test token expiration
    with patch('time.time', return_value=time.time() + 7200):
        assert not handler.validate_csrf_token(token)

def test_secure_cookie_handling():
    """Test secure cookie handling"""
    handler = EventHandler()
    
    # Test secure cookie settings
    cookie = handler.create_secure_cookie("session", "test_value")
    assert cookie["secure"] is True
    assert cookie["httponly"] is True
    assert "samesite" in cookie
    assert cookie["path"] == "/"
    
    # Test cookie encryption
    assert "test_value" not in str(cookie["value"])
    decrypted = handler.decrypt_cookie_value(cookie["value"])
    assert decrypted == "test_value" 