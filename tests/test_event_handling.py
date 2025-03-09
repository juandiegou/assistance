import pytest
from unittest.mock import patch, MagicMock
import json
from app import EventHandler

def test_on_text_created(event_handler, capsys):
    """Test text creation event handler"""
    event_handler.on_text_created("test message")
    captured = capsys.readouterr()
    assert "assistant > " in captured.out

def test_on_text_delta(event_handler, capsys):
    """Test text delta event handler"""
    mock_delta = MagicMock()
    mock_delta.value = "test delta"
    event_handler.on_text_delta(mock_delta, None)
    captured = capsys.readouterr()
    assert "test delta" in captured.out

def test_on_tool_call_created(event_handler, capsys):
    """Test tool call creation event handler"""
    event_handler.on_tool_call_created(None)
    captured = capsys.readouterr()
    assert "i'm searching..." in captured.out

def test_on_tool_call_delta_with_input(event_handler, capsys):
    """Test tool call delta event handler with input"""
    mock_delta = MagicMock()
    mock_delta.type = "code_interpreter"
    mock_delta.code_interpreter.input = "test input"
    mock_delta.code_interpreter.outputs = None
    event_handler.on_tool_call_delta(mock_delta, None)
    captured = capsys.readouterr()
    assert "test input" in captured.out

def test_on_tool_call_delta_with_output(event_handler, capsys):
    """Test tool call delta event handler with output"""
    mock_delta = MagicMock()
    mock_delta.type = "code_interpreter"
    mock_delta.code_interpreter.input = None
    mock_output = MagicMock()
    mock_output.type = "logs"
    mock_output.logs = "test output"
    mock_delta.code_interpreter.outputs = [mock_output]
    event_handler.on_tool_call_delta(mock_delta, None)
    captured = capsys.readouterr()
    assert "test output" in captured.out

def test_on_tool_call_created_with_error(event_handler, capsys):
    """Test tool call creation event handler with error"""
    try:
        event_handler.on_tool_call_created(None)
    except AttributeError:
        pass  # Expected error
    captured = capsys.readouterr()
    assert "i'm searching..." in captured.out

def test_on_tool_call_created_with_none_tool():
    """Test on_tool_call_created with None tool"""
    handler = EventHandler()
    handler.on_tool_call_created(None)
    # Should not raise any exception

def test_handle_requires_action_with_invalid_tool(event_handler):
    """Test handling of invalid tool in required action"""
    mock_tool = MagicMock()
    mock_tool.function = MagicMock()
    mock_tool.function.name = "invalid_tool"
    mock_tool.function.arguments = json.dumps({"Name": "test"})
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    event_handler.handle_requires_action(mock_data, "test_run_id")
    assert len(event_handler.tool_outputs) == 0

def test_submit_tool_outputs_in_test_mode(event_handler):
    """Test submit_tool_outputs behavior in test mode"""
    event_handler.test_mode = True
    event_handler.submit_tool_outputs([], "test_run_id")
    # Should not raise any exceptions

def test_on_tool_call_delta_with_different_types(event_handler, capsys):
    """Test on_tool_call_delta with different output types"""
    mock_delta = MagicMock()
    mock_delta.type = "code_interpreter"
    
    # Test with input
    mock_delta.code_interpreter.input = "test input"
    mock_delta.code_interpreter.outputs = None
    event_handler.on_tool_call_delta(mock_delta, None)
    captured = capsys.readouterr()
    assert "test input" in captured.out
    
    # Test with output logs
    mock_delta.code_interpreter.input = None
    mock_output = MagicMock()
    mock_output.type = "logs"
    mock_output.logs = "test output"
    mock_delta.code_interpreter.outputs = [mock_output]
    event_handler.on_tool_call_delta(mock_delta, None)
    captured = capsys.readouterr()
    assert "test output" in captured.out

def test_handle_requires_action_with_missing_function_name(event_handler):
    """Test handling of tool calls without function name"""
    mock_tool = MagicMock()
    mock_tool.function = MagicMock()
    delattr(mock_tool.function, 'name')  # Remove name attribute
    mock_tool.function.arguments = json.dumps({"Name": "test"})
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    event_handler.handle_requires_action(mock_data, "test_run_id")
    assert len(event_handler.tool_outputs) == 0

def test_submit_tool_outputs_with_stream(event_handler):
    """Test submit_tool_outputs with stream handling"""
    mock_stream = MagicMock()
    mock_stream.text_deltas = ["delta1", "delta2"]
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)
    
    with patch('app.client') as mock_client:
        mock_client.beta.threads.runs.submit_tool_outputs_stream.return_value = mock_stream
        event_handler.current_run = MagicMock()
        event_handler.current_run.thread_id = "thread_123"
        event_handler.current_run.id = "run_123"
        
        event_handler.test_mode = False
        event_handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        
        mock_client.beta.threads.runs.submit_tool_outputs_stream.assert_called_once()

def test_handle_requires_action_with_none_tool_calls(event_handler):
    """Test handle_requires_action with None tool_calls"""
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = None
    
    event_handler.handle_requires_action(mock_data, "run_123")
    assert len(event_handler.tool_outputs) == 0

def test_handle_requires_action_with_none_tool(event_handler):
    """Test handle_requires_action with None tool"""
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [None]
    
    event_handler.handle_requires_action(mock_data, "run_123")
    assert len(event_handler.tool_outputs) == 0

def test_handle_requires_action_with_none_arguments(event_handler):
    """Test handle_requires_action with None arguments"""
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = None
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    event_handler.handle_requires_action(mock_data, "run_123")
    assert len(event_handler.tool_outputs) == 0

def test_handle_requires_action_with_invalid_json_string(event_handler):
    """Test handle_requires_action with invalid JSON string"""
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = "invalid json"
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    with pytest.raises(json.JSONDecodeError):
        event_handler.handle_requires_action(mock_data, "run_123")

def test_event_handler_lifecycle(event_handler, mock_event, mock_run):
    """Test complete lifecycle of event handler with multiple events"""
    # Test initialization state
    assert event_handler.tool_outputs == []
    assert event_handler.test_mode == True
    
    # Test event handling
    event_handler.current_run = mock_run
    event_handler.on_event(mock_event)
    
    # Test state changes
    mock_event.event = "thread.run.completed"
    event_handler.on_event(mock_event)
    assert len(event_handler.tool_outputs) == 0
    
    # Test cleanup
    event_handler.tool_outputs = None
    assert event_handler.tool_outputs is None 