import pytest
import os
import json
from unittest.mock import patch, MagicMock
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import EventHandler

@pytest.fixture(autouse=True)
def setup_environment():
    """Setup environment variables and other configurations needed for tests"""
    os.environ["OPENAI_API_KEY"] = "test-key"
    yield
    # Cleanup after tests if needed
    if "OPENAI_API_KEY" in os.environ:
        del os.environ["OPENAI_API_KEY"]

@pytest.fixture
def mock_openai():
    """Mock OpenAI client for testing"""
    with patch('openai.Client') as mock_client:
        yield mock_client

@pytest.fixture
def sample_catalog():
    return [
        {
            "PRODUCT_ID": 1,
            "Name": "Apple MacBook Pro",
            "Description": "16-inch, 16GB RAM, 1TB SSD",
            "Price": 2399,
            "Stock_availability": 15
        },
        {
            "PRODUCT_ID": 2,
            "Name": "Samsung Galaxy S21",
            "Description": "6.2-inch, 8GB RAM, 128GB Storage",
            "Price": 799,
            "Stock_availability": 30
        }
    ]

@pytest.fixture
def event_handler():
    handler = EventHandler()
    handler.test_mode = True
    return handler

@pytest.fixture
def mock_openai_client():
    """Fixture for mocked OpenAI client with common configurations"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"
    mock_assistant = MagicMock()
    mock_assistant.id = "assistant_123"
    mock_run = MagicMock()
    mock_run.id = "run_123"
    mock_stream = MagicMock()
    mock_stream.until_done = MagicMock()
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)

    mock_client = MagicMock()
    mock_client.beta.threads.create.return_value = mock_thread
    mock_client.beta.assistants.create.return_value = mock_assistant
    mock_client.beta.threads.runs.create.return_value = mock_run
    mock_client.beta.threads.runs.stream.return_value = mock_stream
    mock_client.beta.threads.messages.create.return_value = MagicMock()

    return mock_client

@pytest.fixture
def mock_stream():
    """Fixture for mocked stream with common configurations"""
    mock_stream = MagicMock()
    mock_stream.text_deltas = ["delta1", "delta2"]
    mock_stream.until_done = MagicMock()
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)
    return mock_stream

@pytest.fixture
def mock_tool_call():
    """Fixture for mocked tool call with common configurations"""
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = json.dumps({"Name": "test"})
    return mock_tool

@pytest.fixture
def mock_data(mock_tool_call):
    """Fixture for mocked data with common configurations"""
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool_call]
    return mock_data

@pytest.fixture
def mock_event():
    """Fixture for mocked event with common configurations"""
    mock_event = MagicMock()
    mock_event.event = "thread.run.requires_action"
    mock_event.data = MagicMock()
    mock_event.data.id = "run_123"
    mock_event.data.required_action = MagicMock()
    return mock_event

@pytest.fixture
def mock_run():
    """Fixture for mocked run with common configurations"""
    mock_run = MagicMock()
    mock_run.id = "run_123"
    mock_run.thread_id = "thread_123"
    return mock_run
