import pytest
import os
import sys
import json
import platform
import tempfile
from unittest.mock import patch, MagicMock
from pathlib import Path
import openai
from app import init_client, load_catalog, EventHandler

def test_required_environment_variables():
    """Test that all required environment variables are present"""
    with patch.dict('os.environ', {}, clear=True):
        # Test missing API key
        with pytest.raises(ValueError) as exc_info:
            init_client()
        assert "OPENAI_API_KEY environment variable is not set" in str(exc_info.value)
    
    # Test with API key set
    with patch.dict('os.environ', {'OPENAI_API_KEY': 'test-key'}):
        client = init_client()
        assert client is not None

def test_python_version_compatibility():
    """Test Python version compatibility"""
    version = sys.version_info
    
    # Verify Python version is 3.8 or higher (required for OpenAI client)
    assert version.major == 3 and version.minor >= 8, \
        f"Python version 3.8+ required, but got {sys.version}"

def test_openai_package_version():
    """Test OpenAI package version compatibility"""
    openai_version = openai.__version__
    version_parts = [int(x) for x in openai_version.split('.')]
    
    # Verify OpenAI package version is 1.0.0 or higher
    assert version_parts[0] >= 1, \
        f"OpenAI package version 1.0.0+ required, but got {openai_version}"

def test_catalog_file_permissions():
    """Test catalog file permissions and accessibility"""
    # Create a temporary catalog file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as temp_file:
        json.dump([{"Name": "Test"}], temp_file)
        temp_path = temp_file.name
    
    try:
        # Test read permissions
        assert os.access(temp_path, os.R_OK), "Catalog file should be readable"
        
        # Test write permissions
        assert os.access(temp_path, os.W_OK), "Catalog file should be writable"
        
        # Test with restricted permissions
        os.chmod(temp_path, 0o000)
        with pytest.raises(PermissionError):
            with open(temp_path, 'r') as f:
                pass
    finally:
        # Cleanup
        os.chmod(temp_path, 0o666)
        os.remove(temp_path)

def test_working_directory_structure():
    """Test working directory structure and permissions"""
    required_dirs = ['tests']
    
    for dir_name in required_dirs:
        dir_path = Path(dir_name)
        assert dir_path.exists(), f"Required directory {dir_name} not found"
        assert dir_path.is_dir(), f"{dir_name} is not a directory"
        assert os.access(dir_path, os.R_OK | os.X_OK), f"{dir_name} should be readable and executable"

def test_temp_directory_access():
    """Test access to temporary directory"""
    temp_dir = tempfile.gettempdir()
    assert os.access(temp_dir, os.R_OK | os.W_OK | os.X_OK), \
        "Temporary directory should be readable, writable, and executable"

def test_catalog_json_structure():
    """Test catalog.json structure and format"""
    try:
        catalog = load_catalog()
        
        assert isinstance(catalog, list), "Catalog should be a list"
        if catalog:  # If catalog is not empty
            first_item = catalog[0]
            required_fields = ["PRODUCT_ID", "Name", "Description", "Price", "Stock_availability"]
            for field in required_fields:
                assert field in first_item, f"Required field {field} missing from catalog items"
            
            # Verify field types
            assert isinstance(first_item["PRODUCT_ID"], (int, str)), "PRODUCT_ID should be int or str"
            assert isinstance(first_item["Name"], str), "Name should be string"
            assert isinstance(first_item["Description"], str), "Description should be string"
            assert isinstance(first_item["Price"], (int, float)), "Price should be numeric"
            assert isinstance(first_item["Stock_availability"], (int, float)), "Stock should be numeric"
    except FileNotFoundError:
        pytest.skip("catalog.json not found, skipping structure test")

def test_system_resources():
    """Test system resource availability"""
    import psutil
    
    # Check available memory
    memory = psutil.virtual_memory()
    assert memory.available > 500 * 1024 * 1024, "System should have at least 500MB available memory"
    
    # Check available disk space
    disk = psutil.disk_usage('.')
    assert disk.free > 1024 * 1024 * 1024, "System should have at least 1GB free disk space"
    
    # Check CPU count
    cpu_count = psutil.cpu_count()
    assert cpu_count >= 2, "System should have at least 2 CPU cores"

def test_network_connectivity():
    """Test network connectivity to required services"""
    import socket
    import ssl
    
    def test_connection(host, port):
        try:
            socket.create_connection((host, port), timeout=5)
            return True
        except (socket.timeout, socket.error):
            return False
    
    # Test OpenAI API connectivity
    assert test_connection('api.openai.com', 443), "Cannot connect to OpenAI API"

def test_file_encoding_handling():
    """Test handling of different file encodings"""
    test_strings = [
        "Hello, World!",  # ASCII
        "Hello, 世界!",   # Unicode
        "Hello, 🌍!",     # Emoji
        "Hello, Мир!",    # Cyrillic
    ]
    
    # Test writing and reading with different encodings
    encodings = ['utf-8', 'utf-16', 'ascii']
    
    for encoding in encodings:
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding=encoding, delete=False) as f:
                for string in test_strings:
                    try:
                        f.write(string + '\n')
                    except UnicodeEncodeError:
                        # Skip strings that can't be encoded in ASCII
                        if encoding != 'ascii':
                            raise
                f.flush()
                
                # Test reading
                with open(f.name, 'r', encoding=encoding) as fr:
                    content = fr.read()
                    for string in test_strings:
                        if encoding != 'ascii' or all(ord(c) < 128 for c in string):
                            assert string in content
        finally:
            os.remove(f.name)

def test_environment_isolation():
    """Test environment isolation and variable handling"""
    original_env = dict(os.environ)
    test_vars = {
        'TEST_VAR_1': 'value1',
        'TEST_VAR_2': 'value2',
        'OPENAI_API_KEY': 'test-key'
    }
    
    try:
        # Test setting environment variables
        for var, value in test_vars.items():
            os.environ[var] = value
            assert os.getenv(var) == value
        
        # Test environment isolation in subprocess
        import subprocess
        result = subprocess.run([sys.executable, '-c', 
                               'import os; print(os.getenv("TEST_VAR_1"))'],
                              capture_output=True, text=True)
        assert 'value1' in result.stdout
        
    finally:
        # Restore original environment
        os.environ.clear()
        os.environ.update(original_env)

def test_error_logging_configuration():
    """Test error logging configuration and functionality"""
    import logging
    
    # Test log file creation and writing
    with tempfile.NamedTemporaryFile(suffix='.log', delete=False) as temp_log:
        log_path = temp_log.name
    
    try:
        # Configure logging
        logging.basicConfig(
            filename=log_path,
            level=logging.ERROR,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        
        # Test logging
        test_message = "Test error message"
        logging.error(test_message)
        
        # Verify log content
        with open(log_path, 'r') as log_file:
            log_content = log_file.read()
            assert test_message in log_content
            
        # Test log file permissions
        assert os.access(log_path, os.R_OK), "Log file should be readable"
        assert os.access(log_path, os.W_OK), "Log file should be writable"
        
    finally:
        # Cleanup
        os.remove(log_path)

def test_dependency_versions():
    """Test versions of critical dependencies"""
    import pkg_resources
    
    required_packages = {
        'openai': '1.0.0',
        'pytest': '6.0.0',
        'psutil': '5.0.0'
    }
    
    for package, min_version in required_packages.items():
        installed_version = pkg_resources.get_distribution(package).version
        assert pkg_resources.parse_version(installed_version) >= \
               pkg_resources.parse_version(min_version), \
               f"{package} version should be at least {min_version}, but got {installed_version}"

def test_ssl_configuration():
    """Test SSL/TLS configuration"""
    import ssl
    import socket
    
    context = ssl.create_default_context()
    assert context.minimum_version >= ssl.TLSVersion.TLSv1_2
    assert context.verify_mode == ssl.CERT_REQUIRED
    
    # Test SSL connection
    with socket.create_connection(('api.openai.com', 443)) as sock:
        with context.wrap_socket(sock, server_hostname='api.openai.com') as ssock:
            assert ssock.version() >= 'TLSv1.2'
            assert ssock.cipher()[0] in context.get_ciphers()

def test_proxy_configuration():
    """Test proxy configuration"""
    handler = EventHandler()
    
    # Test proxy settings
    proxy_settings = handler.get_proxy_settings()
    if proxy_settings:
        assert 'http' in proxy_settings
        assert 'https' in proxy_settings
        assert all(url.startswith(('http://', 'https://')) for url in proxy_settings.values())

def test_temp_directory_permissions():
    """Test temporary directory permissions and cleanup"""
    import tempfile
    import stat
    
    temp_dir = tempfile.mkdtemp()
    try:
        # Check directory permissions
        st = os.stat(temp_dir)
        assert st.st_mode & stat.S_IRWXU  # User has full permissions
        assert not st.st_mode & stat.S_IRWXG  # Group has no permissions
        assert not st.st_mode & stat.S_IRWXO  # Others have no permissions
        
        # Test file creation and cleanup
        test_file = os.path.join(temp_dir, 'test.txt')
        with open(test_file, 'w') as f:
            f.write('test')
        assert os.path.exists(test_file)
        os.remove(test_file)
        assert not os.path.exists(test_file)
    finally:
        os.rmdir(temp_dir)

def test_environment_isolation():
    """Test environment isolation and variable leakage"""
    import subprocess
    
    # Test subprocess environment isolation
    env = os.environ.copy()
    env['TEST_VAR'] = 'test_value'
    
    # Run subprocess with isolated environment
    result = subprocess.run(['python', '-c', 'import os; print(os.environ.get("TEST_VAR"))'],
                          env=env, capture_output=True, text=True)
    assert 'test_value' in result.stdout
    
    # Verify original environment is unchanged
    assert 'TEST_VAR' not in os.environ

def test_file_encoding_handling():
    """Test file encoding handling"""
    test_strings = {
        'ascii': 'Hello World',
        'unicode': '你好世界',
        'emoji': '👋🌍',
        'special': '∑∏∆∇'
    }
    
    for encoding in ['utf-8', 'utf-16', 'ascii']:
        for name, text in test_strings.items():
            try:
                # Skip non-ASCII characters for ASCII encoding
                if encoding == 'ascii' and name != 'ascii':
                    continue
                    
                # Test encoding
                encoded = text.encode(encoding)
                decoded = encoded.decode(encoding)
                assert decoded == text
            except UnicodeError:
                if encoding == 'ascii' and name != 'ascii':
                    # Expected error for non-ASCII in ASCII encoding
                    continue
                raise

def test_dependency_conflicts():
    """Test for dependency conflicts"""
    import pkg_resources
    
    # Get all installed packages
    installed_packages = {pkg.key: pkg for pkg in pkg_resources.working_set}
    
    # Check for conflicts
    for package in installed_packages.values():
        for requirement in package.requires():
            if requirement.key in installed_packages:
                installed_version = installed_packages[requirement.key].version
                assert pkg_resources.parse_version(installed_version) in requirement.specifier

def test_log_directory_configuration():
    """Test log directory configuration and rotation"""
    import logging
    from logging.handlers import RotatingFileHandler
    
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # Test log file creation and rotation
    log_file = os.path.join(log_dir, "test.log")
    handler = RotatingFileHandler(log_file, maxBytes=1024, backupCount=5)
    logger = logging.getLogger("test")
    logger.addHandler(handler)
    
    # Generate enough logs to trigger rotation
    for i in range(1000):
        logger.info("Test log message" * 10)
    
    # Check that rotation occurred
    assert os.path.exists(log_file)
    assert os.path.exists(log_file + ".1")
    
    # Clean up
    handler.close()
    for f in os.listdir(log_dir):
        os.remove(os.path.join(log_dir, f))
    os.rmdir(log_dir)

def test_cache_directory_configuration():
    """Test cache directory configuration"""
    cache_dir = ".cache"
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    
    try:
        # Test cache directory permissions
        st = os.stat(cache_dir)
        assert st.st_mode & os.W_OK  # Writable
        assert st.st_mode & os.R_OK  # Readable
        
        # Test cache file operations
        cache_file = os.path.join(cache_dir, "test.cache")
        with open(cache_file, 'w') as f:
            f.write('test data')
        
        assert os.path.exists(cache_file)
        with open(cache_file, 'r') as f:
            assert f.read() == 'test data'
            
        # Test cache cleanup
        os.remove(cache_file)
        assert not os.path.exists(cache_file)
    finally:
        if os.path.exists(cache_dir):
            os.rmdir(cache_dir) 