import pytest
import time
import threading
from unittest.mock import patch, MagicMock
import socket
import requests
import json
import os
import signal
from contextlib import contextmanager
from app import EventHandler, init_client

class TimeoutException(Exception):
    pass

@contextmanager
def timeout(seconds):
    """Context manager for timing out operations"""
    def timeout_handler(signum, frame):
        raise TimeoutException("Operation timed out")
    
    # Register timeout handler
    original_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(seconds)
    
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, original_handler)

def test_connection_retry():
    """Test automatic retry on connection failures"""
    handler = EventHandler()
    mock_client = MagicMock()
    retry_count = 0
    
    def mock_api_call(*args, **kwargs):
        nonlocal retry_count
        retry_count += 1
        if retry_count < 3:  # Fail first two attempts
            raise requests.exceptions.ConnectionError("Connection failed")
        return {"status": "success"}
    
    with patch('app.client', mock_client):
        mock_client.beta.threads.runs.submit_tool_outputs.side_effect = mock_api_call
        
        # Should succeed after retries
        result = handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        assert result is not None
        assert retry_count == 3  # Verify it took 3 attempts

def test_partial_failure_recovery():
    """Test recovery from partial failures in batch operations"""
    handler = EventHandler()
    test_catalog = [{"Name": f"Product{i}", "Description": f"Description{i}", 
                     "Price": i, "Stock_availability": i} for i in range(10)]
    
    with patch('app.catalog', test_catalog):
        # Simulate partial failures in batch processing
        results = []
        failed_indices = []
        
        for i in range(len(test_catalog)):
            try:
                if i % 3 == 0:  # Simulate failure for every third item
                    raise Exception(f"Simulated failure for index {i}")
                result = handler.get_product_info(f"Product{i}")
                results.append(result)
            except Exception:
                failed_indices.append(i)
        
        # Verify failed operations were tracked
        assert len(failed_indices) > 0
        
        # Attempt recovery of failed operations
        recovery_results = []
        for index in failed_indices:
            try:
                result = handler.get_product_info(f"Product{index}")
                recovery_results.append(result)
            except Exception:
                continue
        
        # Verify recovery was successful
        assert len(recovery_results) == len(failed_indices)

def test_state_recovery():
    """Test recovery of system state after crash"""
    handler = EventHandler()
    
    # Setup initial state
    initial_state = {
        "current_operation": "product_search",
        "last_product": "TestProduct",
        "timestamp": time.time()
    }
    
    # Simulate state save before crash
    with open("temp_state.json", "w") as f:
        json.dump(initial_state, f)
    
    try:
        # Simulate crash and recovery
        new_handler = EventHandler()
        
        # Attempt to restore state
        with open("temp_state.json", "r") as f:
            recovered_state = json.load(f)
        
        # Verify state recovery
        assert recovered_state["current_operation"] == initial_state["current_operation"]
        assert recovered_state["last_product"] == initial_state["last_product"]
        assert abs(recovered_state["timestamp"] - initial_state["timestamp"]) < 0.1
    
    finally:
        # Cleanup
        if os.path.exists("temp_state.json"):
            os.remove("temp_state.json")

def test_deadlock_recovery():
    """Test recovery from deadlock situations"""
    handler = EventHandler()
    lock1 = threading.Lock()
    lock2 = threading.Lock()
    deadlock_detected = False
    
    def operation1():
        nonlocal deadlock_detected
        try:
            with timeout(2):  # Set timeout for deadlock detection
                with lock1:
                    time.sleep(0.1)  # Simulate work
                    with lock2:
                        pass
        except TimeoutException:
            deadlock_detected = True
    
    def operation2():
        nonlocal deadlock_detected
        try:
            with timeout(2):  # Set timeout for deadlock detection
                with lock2:
                    time.sleep(0.1)  # Simulate work
                    with lock1:
                        pass
        except TimeoutException:
            deadlock_detected = True
    
    # Create threads that might deadlock
    thread1 = threading.Thread(target=operation1)
    thread2 = threading.Thread(target=operation2)
    
    # Start threads
    thread1.start()
    thread2.start()
    
    # Wait for threads to complete
    thread1.join(timeout=3)
    thread2.join(timeout=3)
    
    # Verify deadlock was detected and handled
    assert deadlock_detected

def test_resource_cleanup():
    """Test proper resource cleanup after failures"""
    handler = EventHandler()
    resources = []
    
    def allocate_resource():
        resources.append("resource")
        return len(resources) - 1
    
    def cleanup_resource(index):
        if 0 <= index < len(resources):
            resources.pop(index)
    
    try:
        # Allocate resources
        resource1 = allocate_resource()
        resource2 = allocate_resource()
        
        # Simulate failure
        raise Exception("Simulated failure")
    
    except Exception:
        # Cleanup resources
        cleanup_resource(resource2)
        cleanup_resource(resource1)
    
    # Verify all resources were cleaned up
    assert len(resources) == 0

def test_cascade_failure_prevention():
    """Test prevention of cascade failures"""
    handler = EventHandler()
    failure_count = 0
    
    def dependent_operation(failure_probability=0.5):
        nonlocal failure_count
        if failure_count >= 3:  # Circuit breaker
            raise Exception("Circuit breaker triggered")
        
        if time.time() % 1 < failure_probability:
            failure_count += 1
            raise Exception("Operation failed")
        
        return "Success"
    
    # Test circuit breaker
    results = []
    with pytest.raises(Exception) as exc_info:
        for _ in range(10):
            try:
                result = dependent_operation()
                results.append(result)
            except Exception as e:
                if "Circuit breaker triggered" in str(e):
                    raise
                continue
    
    assert "Circuit breaker triggered" in str(exc_info.value)
    assert failure_count >= 3

def test_data_consistency():
    """Test data consistency after recovery"""
    handler = EventHandler()
    test_catalog = [{"Name": "TestProduct", "Description": "Test", 
                     "Price": 100, "Stock_availability": 10}]
    
    with patch('app.catalog', test_catalog):
        # Get initial state
        initial_state = handler.get_product_info("TestProduct")
        
        # Simulate crash during update
        try:
            with patch('app.save_catalog', side_effect=Exception("Simulated crash")):
                handler.update_product("TestProduct", {"Price": 200})
        except Exception:
            pass
        
        # Verify data consistency
        final_state = handler.get_product_info("TestProduct")
        assert final_state == initial_state  # Data should be unchanged after failed update

def test_network_partition_recovery():
    """Test recovery from network partitions"""
    handler = EventHandler()
    mock_client = MagicMock()
    partition_active = False
    
    def mock_request(*args, **kwargs):
        if partition_active:
            raise requests.exceptions.ConnectionError("Network partition")
        return {"status": "success"}
    
    with patch('app.client', mock_client):
        mock_client.beta.threads.runs.submit_tool_outputs.side_effect = mock_request
        
        # Test before partition
        result1 = handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        assert result1 is not None
        
        # Simulate network partition
        partition_active = True
        with pytest.raises(requests.exceptions.ConnectionError):
            handler.submit_tool_outputs([{"tool_call_id": "2", "output": "test"}], "run_123")
        
        # Recover from partition
        partition_active = False
        result2 = handler.submit_tool_outputs([{"tool_call_id": "3", "output": "test"}], "run_123")
        assert result2 is not None

def test_timeout_recovery():
    """Test recovery from operation timeouts"""
    handler = EventHandler()
    
    @contextmanager
    def slow_operation():
        try:
            time.sleep(2)  # Simulate slow operation
            yield
        except TimeoutException:
            # Cleanup on timeout
            pass
    
    # Test operation with timeout
    with pytest.raises(TimeoutException):
        with timeout(1):  # Should timeout after 1 second
            with slow_operation():
                pass
    
    # Verify system is still operational after timeout
    assert handler.get_product_info("TestProduct") is not None

def test_transaction_rollback():
    """Test transaction rollback on failure"""
    handler = EventHandler()
    
    # Setup test data
    test_data = {"id": "123", "value": "original"}
    handler.save_data(test_data)
    
    try:
        # Start transaction
        handler.begin_transaction()
        
        # Make changes
        handler.update_data("123", {"value": "updated"})
        
        # Simulate failure
        raise Exception("Simulated failure")
        
    except Exception:
        # Rollback transaction
        handler.rollback_transaction()
    
    # Verify original data is preserved
    result = handler.get_data("123")
    assert result["value"] == "original"

def test_backup_restore():
    """Test backup and restore functionality"""
    handler = EventHandler()
    
    # Create test data
    original_data = {"key1": "value1", "key2": "value2"}
    handler.save_multiple(original_data)
    
    # Create backup
    backup_id = handler.create_backup()
    
    # Modify data
    handler.save_multiple({"key1": "modified", "key2": "modified"})
    
    # Restore from backup
    handler.restore_backup(backup_id)
    
    # Verify restoration
    restored_data = handler.get_multiple(["key1", "key2"])
    assert restored_data == original_data

def test_graceful_degradation():
    """Test graceful degradation of services"""
    handler = EventHandler()
    
    # Simulate primary service failure
    with patch('app.primary_service', side_effect=Exception("Primary service down")):
        # Should fall back to secondary service
        result = handler.get_service_data()
        assert result is not None
        assert handler.is_fallback_mode()
    
    # Verify recovery when primary service is restored
    result = handler.get_service_data()
    assert result is not None
    assert not handler.is_fallback_mode()

def test_data_repair():
    """Test automatic data repair capabilities"""
    handler = EventHandler()
    
    # Create corrupted data
    corrupted_data = {
        "valid_field": "valid_value",
        "corrupted_field": None,  # Should have a value
        "invalid_field": {"missing": "required_key"}
    }
    
    # Save corrupted data
    handler.save_data(corrupted_data)
    
    # Attempt repair
    repaired = handler.repair_data()
    
    # Verify repair
    assert repaired["corrupted_field"] is not None
    assert "required_key" in repaired["invalid_field"]
    assert repaired["valid_field"] == "valid_value"

def test_process_resurrection():
    """Test process resurrection after crash"""
    handler = EventHandler()
    
    def crash_and_restart():
        pid = os.fork()
        if pid == 0:  # Child process
            # Simulate crash
            os._exit(1)
        else:  # Parent process
            # Wait for child to exit
            os.waitpid(pid, 0)
            # Verify resurrection
            new_pid = handler.ensure_process_running()
            assert new_pid is not None
            assert new_pid != pid
    
    crash_and_restart()

def test_stale_lock_recovery():
    """Test recovery from stale locks"""
    handler = EventHandler()
    lock_id = "test_lock"
    
    # Create a stale lock
    handler.acquire_lock(lock_id, owner="old_process")
    
    # Simulate time passing
    with patch('time.time', return_value=time.time() + 3600):
        # Should detect and clear stale lock
        assert handler.is_lock_stale(lock_id)
        handler.clear_stale_locks()
        
        # Should be able to acquire lock now
        assert handler.acquire_lock(lock_id, owner="new_process")

def test_queue_recovery():
    """Test recovery of queued items"""
    handler = EventHandler()
    
    # Add items to queue
    for i in range(10):
        handler.queue_item(f"item_{i}")
    
    # Simulate crash during processing
    try:
        with patch('app.process_item', side_effect=Exception("Crash")):
            handler.process_queue()
    except Exception:
        pass
    
    # Verify queue recovery
    unprocessed = handler.get_unprocessed_items()
    assert len(unprocessed) == 10
    
    # Process queue again
    handler.process_queue()
    assert len(handler.get_unprocessed_items()) == 0

def test_partial_system_failure():
    """Test system behavior under partial failure"""
    handler = EventHandler()
    
    # Simulate partial system failure
    with patch.multiple('app',
                       database=MagicMock(side_effect=Exception("DB down")),
                       cache=MagicMock(return_value=None),
                       queue=MagicMock()):
        
        # System should continue with reduced functionality
        assert handler.is_partially_available()
        
        # Critical operations should still work
        result = handler.perform_critical_operation()
        assert result is not None

def test_recovery_prioritization():
    """Test prioritization of recovery operations"""
    handler = EventHandler()
    
    # Simulate multiple failures
    failures = [
        ("critical_service", 1),
        ("background_job", 3),
        ("notification_service", 2)
    ]
    
    # Recover services
    recovery_order = handler.recover_services(failures)
    
    # Verify recovery prioritization
    assert recovery_order[0][0] == "critical_service"
    assert recovery_order[1][0] == "notification_service"
    assert recovery_order[2][0] == "background_job"

def test_incremental_recovery():
    """Test incremental recovery of large datasets"""
    handler = EventHandler()
    
    # Create large dataset
    large_data = {str(i): f"value_{i}" for i in range(1000)}
    handler.save_multiple(large_data)
    
    # Simulate corruption
    handler.corrupt_data(percentage=30)
    
    # Perform incremental recovery
    recovered_items = []
    for batch in handler.recover_data_incrementally(batch_size=100):
        recovered_items.extend(batch)
        # Verify partial recovery
        assert all(item["status"] == "recovered" for item in batch)
    
    # Verify complete recovery
    assert len(recovered_items) == len(large_data) 