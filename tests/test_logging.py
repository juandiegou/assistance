import pytest
import logging
import json
import os
import tempfile
from unittest.mock import patch, MagicMock, call
from datetime import datetime
import threading
import queue
from logging.handlers import RotatingFileHandler, TimedRotatingFileHandler
from app import EventHandler
import re
import time

class TestLogHandler(logging.Handler):
    """Custom log handler for testing"""
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append({
            'level': record.levelname,
            'message': record.getMessage(),
            'timestamp': datetime.fromtimestamp(record.created),
            'logger': record.name,
            'path': record.pathname,
            'line': record.lineno
        })

def test_basic_logging_configuration():
    """Test basic logging configuration and levels"""
    # Setup test handler
    test_handler = TestLogHandler()
    logger = logging.getLogger('test_logger')
    logger.addHandler(test_handler)
    logger.setLevel(logging.DEBUG)
    
    # Test different log levels
    test_messages = {
        'debug': 'Debug message',
        'info': 'Info message',
        'warning': 'Warning message',
        'error': 'Error message',
        'critical': 'Critical message'
    }
    
    logger.debug(test_messages['debug'])
    logger.info(test_messages['info'])
    logger.warning(test_messages['warning'])
    logger.error(test_messages['error'])
    logger.critical(test_messages['critical'])
    
    # Verify all messages were logged
    assert len(test_handler.messages) == 5
    for message in test_handler.messages:
        assert message['message'] in test_messages.values()
        assert message['logger'] == 'test_logger'

def test_log_file_rotation():
    """Test log file rotation functionality"""
    # Create temporary directory for logs
    with tempfile.TemporaryDirectory() as temp_dir:
        log_file = os.path.join(temp_dir, 'app.log')
        
        # Setup rotating file handler
        handler = RotatingFileHandler(
            log_file,
            maxBytes=1024,  # 1KB
            backupCount=3
        )
        logger = logging.getLogger('rotation_test')
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        
        # Generate enough logs to trigger rotation
        large_message = 'x' * 200  # 200 bytes
        for i in range(10):
            logger.info(f"{large_message} - {i}")
        
        # Verify log files were created
        assert os.path.exists(log_file)
        assert os.path.exists(f"{log_file}.1")
        assert os.path.exists(f"{log_file}.2")
        
        # Verify file sizes
        assert os.path.getsize(log_file) <= 1024

def test_timed_log_rotation():
    """Test time-based log rotation"""
    with tempfile.TemporaryDirectory() as temp_dir:
        log_file = os.path.join(temp_dir, 'timed_app.log')
        
        # Setup timed rotating handler (rotate every minute for testing)
        handler = TimedRotatingFileHandler(
            log_file,
            when='M',
            interval=1,
            backupCount=3
        )
        logger = logging.getLogger('timed_rotation_test')
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        
        # Log some messages
        logger.info("Test message 1")
        
        # Force rotation
        handler.doRollover()
        logger.info("Test message 2")
        
        # Verify files exist
        assert os.path.exists(log_file)
        assert len([f for f in os.listdir(temp_dir) if f.startswith('timed_app.log')]) > 1

def test_error_logging():
    """Test error logging and exception tracking"""
    test_handler = TestLogHandler()
    logger = logging.getLogger('error_test')
    logger.addHandler(test_handler)
    logger.setLevel(logging.ERROR)
    
    try:
        raise ValueError("Test error")
    except ValueError as e:
        logger.exception("An error occurred")
    
    # Verify error was logged with stack trace
    assert len(test_handler.messages) == 1
    error_log = test_handler.messages[0]
    assert error_log['level'] == 'ERROR'
    assert "An error occurred" in error_log['message']
    assert "ValueError" in error_log['message']

def test_concurrent_logging():
    """Test logging from multiple threads"""
    test_handler = TestLogHandler()
    logger = logging.getLogger('concurrent_test')
    logger.addHandler(test_handler)
    logger.setLevel(logging.DEBUG)
    
    message_queue = queue.Queue()
    
    def worker(thread_id):
        for i in range(10):
            msg = f"Thread {thread_id} - Message {i}"
            logger.info(msg)
            message_queue.put(msg)
    
    # Create and start threads
    threads = []
    for i in range(5):
        thread = threading.Thread(target=worker, args=(i,))
        threads.append(thread)
        thread.start()
    
    # Wait for all threads to complete
    for thread in threads:
        thread.join()
    
    # Verify all messages were logged
    assert len(test_handler.messages) == 50  # 5 threads * 10 messages
    logged_messages = set(msg['message'] for msg in test_handler.messages)
    queued_messages = set()
    while not message_queue.empty():
        queued_messages.add(message_queue.get())
    assert logged_messages == queued_messages

def test_structured_logging():
    """Test structured logging with JSON format"""
    with tempfile.NamedTemporaryFile(mode='w', delete=False) as temp_file:
        # Setup JSON formatter
        class JsonFormatter(logging.Formatter):
            def format(self, record):
                log_data = {
                    'timestamp': datetime.fromtimestamp(record.created).isoformat(),
                    'level': record.levelname,
                    'message': record.getMessage(),
                    'logger': record.name,
                    'path': record.pathname,
                    'line': record.lineno
                }
                if hasattr(record, 'extra_data'):
                    log_data.update(record.extra_data)
                return json.dumps(log_data)
        
        handler = logging.FileHandler(temp_file.name)
        handler.setFormatter(JsonFormatter())
        logger = logging.getLogger('json_test')
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        
        # Log with extra data
        extra = {'user_id': '123', 'action': 'test'}
        logger.info('Test message', extra={'extra_data': extra})
        
        # Verify JSON format
        with open(temp_file.name, 'r') as f:
            log_entry = json.loads(f.read())
            assert log_entry['message'] == 'Test message'
            assert log_entry['user_id'] == '123'
            assert log_entry['action'] == 'test'

def test_log_filtering():
    """Test log filtering and custom filters"""
    class TestFilter(logging.Filter):
        def filter(self, record):
            return 'ERROR' not in record.getMessage()
    
    test_handler = TestLogHandler()
    logger = logging.getLogger('filter_test')
    logger.addHandler(test_handler)
    logger.setLevel(logging.DEBUG)
    
    # Add filter
    test_filter = TestFilter()
    logger.addFilter(test_filter)
    
    # Test logging
    logger.info('Normal message')
    logger.info('Message with ERROR')
    logger.debug('Debug message')
    
    # Verify filtering
    assert len(test_handler.messages) == 2
    assert all('ERROR' not in msg['message'] for msg in test_handler.messages)

def test_contextual_logging():
    """Test logging with context managers"""
    test_handler = TestLogHandler()
    logger = logging.getLogger('context_test')
    logger.addHandler(test_handler)
    logger.setLevel(logging.DEBUG)
    
    class LogContext:
        def __init__(self, logger, **kwargs):
            self.logger = logger
            self.kwargs = kwargs
            self.original = {}
        
        def __enter__(self):
            # Save original attributes and set new ones
            for key, value in self.kwargs.items():
                if hasattr(self.logger, key):
                    self.original[key] = getattr(self.logger, key)
                setattr(self.logger, key, value)
            return self.logger
        
        def __exit__(self, exc_type, exc_val, exc_tb):
            # Restore original attributes
            for key, value in self.original.items():
                setattr(self.logger, key, value)
    
    # Test logging with context
    with LogContext(logger, context='test_context'):
        logger.info('Message within context')
    logger.info('Message outside context')
    
    # Verify context was applied
    assert len(test_handler.messages) == 2
    assert hasattr(logger, 'context')
    assert logger.context == 'test_context'

def test_monitoring_metrics():
    """Test logging of monitoring metrics"""
    test_handler = TestLogHandler()
    logger = logging.getLogger('metrics_test')
    logger.addHandler(test_handler)
    logger.setLevel(logging.DEBUG)
    
    class MetricsLogger:
        def __init__(self, logger):
            self.logger = logger
            self.start_time = None
        
        def start_operation(self):
            self.start_time = datetime.now()
        
        def end_operation(self, operation_name):
            if self.start_time:
                duration = (datetime.now() - self.start_time).total_seconds()
                self.logger.info(f"Operation '{operation_name}' took {duration:.3f} seconds")
    
    # Test metric logging
    metrics = MetricsLogger(logger)
    metrics.start_operation()
    # Simulate some work
    time.sleep(0.1)
    metrics.end_operation('test_operation')
    
    # Verify metrics were logged
    assert len(test_handler.messages) == 1
    assert 'test_operation' in test_handler.messages[0]['message']
    assert 'seconds' in test_handler.messages[0]['message']

def test_log_aggregation():
    """Test log aggregation and summary"""
    test_handler = TestLogHandler()
    logger = logging.getLogger('aggregation_test')
    logger.addHandler(test_handler)
    logger.setLevel(logging.DEBUG)
    
    class LogAggregator:
        def __init__(self):
            self.logs = []
        
        def handle(self, log_entry):
            self.logs.append(log_entry)
        
        def get_summary(self):
            return {
                'total_logs': len(self.logs),
                'error_count': sum(1 for log in self.logs if log['level'] == 'ERROR'),
                'warning_count': sum(1 for log in self.logs if log['level'] == 'WARNING')
            }
    
    aggregator = LogAggregator()
    
    # Generate test logs
    logger.error('Error message')
    logger.warning('Warning message')
    logger.info('Info message')
    
    # Aggregate logs
    for message in test_handler.messages:
        aggregator.handle(message)
    
    # Verify aggregation
    summary = aggregator.get_summary()
    assert summary['total_logs'] == 3
    assert summary['error_count'] == 1
    assert summary['warning_count'] == 1

def test_log_format_consistency():
    """Test consistency of log formats"""
    handler = EventHandler()
    log_entries = []
    
    # Generate different types of logs
    handler.log_info("Test info message")
    handler.log_warning("Test warning message")
    handler.log_error("Test error message")
    
    # Get log entries
    log_entries = handler.get_recent_logs()
    
    # Verify format consistency
    for entry in log_entries:
        assert 'timestamp' in entry
        assert 'level' in entry
        assert 'message' in entry
        assert 'context' in entry
        
        # Verify timestamp format
        assert re.match(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}', entry['timestamp'])

def test_log_level_filtering():
    """Test log level filtering"""
    handler = EventHandler()
    
    # Generate logs of different levels
    handler.log_debug("Debug message")
    handler.log_info("Info message")
    handler.log_warning("Warning message")
    handler.log_error("Error message")
    
    # Test filtering by level
    debug_logs = handler.get_logs_by_level("DEBUG")
    info_logs = handler.get_logs_by_level("INFO")
    warning_logs = handler.get_logs_by_level("WARNING")
    error_logs = handler.get_logs_by_level("ERROR")
    
    assert len(debug_logs) == 1
    assert len(info_logs) == 1
    assert len(warning_logs) == 1
    assert len(error_logs) == 1

def test_log_persistence():
    """Test log persistence across restarts"""
    handler = EventHandler()
    test_message = f"Test message {time.time()}"
    
    # Write log
    handler.log_info(test_message)
    handler.flush_logs()
    
    # Simulate restart
    new_handler = EventHandler()
    logs = new_handler.get_recent_logs()
    
    # Verify log persistence
    assert any(test_message in log['message'] for log in logs)

def test_structured_logging():
    """Test structured logging capabilities"""
    handler = EventHandler()
    
    # Log structured data
    structured_data = {
        "user_id": "123",
        "action": "purchase",
        "items": ["item1", "item2"],
        "total": 99.99
    }
    
    handler.log_structured("purchase_event", structured_data)
    
    # Retrieve and verify
    logs = handler.get_recent_logs()
    last_log = logs[-1]
    
    assert last_log['event_type'] == "purchase_event"
    assert last_log['data']['user_id'] == "123"
    assert last_log['data']['total'] == 99.99
    assert len(last_log['data']['items']) == 2

def test_log_rotation_policy():
    """Test log rotation policy"""
    handler = EventHandler()
    
    # Generate enough logs to trigger rotation
    for i in range(1000):
        handler.log_info(f"Test message {i}" * 100)  # Large messages
    
    # Verify rotation
    log_files = handler.get_log_files()
    assert len(log_files) > 1
    
    # Verify size limits
    for log_file in log_files:
        size = os.path.getsize(log_file)
        assert size <= handler.MAX_LOG_SIZE

def test_error_correlation():
    """Test error correlation and tracking"""
    handler = EventHandler()
    
    # Generate correlated errors
    correlation_id = "test-correlation-123"
    
    handler.log_error("First error", correlation_id=correlation_id)
    handler.log_warning("Related warning", correlation_id=correlation_id)
    handler.log_error("Second error", correlation_id=correlation_id)
    
    # Retrieve correlated logs
    correlated_logs = handler.get_logs_by_correlation_id(correlation_id)
    
    assert len(correlated_logs) == 3
    assert all(log['correlation_id'] == correlation_id for log in correlated_logs)

def test_metric_collection():
    """Test metric collection and aggregation"""
    handler = EventHandler()
    
    # Record various metrics
    handler.record_metric("response_time", 100)
    handler.record_metric("response_time", 150)
    handler.record_metric("response_time", 200)
    
    handler.record_metric("error_count", 1)
    handler.record_metric("error_count", 1)
    
    # Get aggregated metrics
    metrics = handler.get_metrics()
    
    assert metrics["response_time"]["avg"] == 150
    assert metrics["response_time"]["max"] == 200
    assert metrics["response_time"]["min"] == 100
    assert metrics["error_count"]["sum"] == 2

def test_log_search():
    """Test log search capabilities"""
    handler = EventHandler()
    
    # Generate test logs
    handler.log_info("Test message with keyword1")
    handler.log_error("Error message with keyword2")
    handler.log_warning("Warning with both keyword1 and keyword2")
    
    # Search logs
    keyword1_logs = handler.search_logs("keyword1")
    keyword2_logs = handler.search_logs("keyword2")
    combined_logs = handler.search_logs("keyword1 AND keyword2")
    
    assert len(keyword1_logs) == 2
    assert len(keyword2_logs) == 2
    assert len(combined_logs) == 1

def test_alert_triggers():
    """Test alert triggering based on log patterns"""
    handler = EventHandler()
    alerts = []
    
    def alert_callback(alert_type, message):
        alerts.append((alert_type, message))
    
    handler.set_alert_callback(alert_callback)
    
    # Generate logs that should trigger alerts
    for _ in range(5):
        handler.log_error("Connection failed")
    
    handler.log_warning("High CPU usage: 95%")
    
    # Verify alerts
    assert len(alerts) >= 2
    assert any(alert[0] == "error_threshold" for alert in alerts)
    assert any(alert[0] == "resource_warning" for alert in alerts) 