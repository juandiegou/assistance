import pytest
from unittest.mock import patch, MagicMock
import os
import json
from app import init_client, load_catalog, EventHandler

def test_init_client_missing_key():
    """Test initialization of OpenAI client with missing API key"""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError) as exc_info:
            init_client()
        assert "OPENAI_API_KEY environment variable is not set" in str(exc_info.value)

def test_init_client_with_invalid_key():
    """Test initialization with invalid API key"""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "invalid_key"}):
        # OpenAI client doesn't raise an exception on initialization
        # It only raises when making API calls
        client = init_client()
        assert client is not None

def test_load_catalog_missing_file():
    """Test loading catalog with missing file"""
    with patch('builtins.open', side_effect=FileNotFoundError):
        with pytest.raises(FileNotFoundError) as exc_info:
            load_catalog()
        assert "catalog.json file not found" in str(exc_info.value)

def test_load_catalog_invalid_json():
    """Test loading catalog with invalid JSON"""
    mock_open = MagicMock()
    mock_open.return_value.__enter__.return_value.read.return_value = "invalid json"
    with patch('builtins.open', mock_open):
        with pytest.raises(ValueError) as exc_info:
            load_catalog()
        assert "Invalid JSON format in catalog.json" in str(exc_info.value)

def test_event_handler_initialization():
    """Test EventHandler initialization"""
    handler = EventHandler()
    assert handler.tool_outputs == []
    assert handler.test_mode == False

def test_event_handler_test_mode():
    """Test EventHandler test mode property"""
    handler = EventHandler()
    handler.test_mode = True
    assert handler.test_mode == True
    handler.test_mode = False
    assert handler.test_mode == False

def test_catalog_loading():
    """Test that the catalog.json file loads correctly and has the expected structure"""
    with open("catalog.json") as file:
        catalog = json.load(file)
    
    assert isinstance(catalog, list), "Catalog should be a list"
    assert len(catalog) > 0, "Catalog should not be empty"
    
    # Check structure of first item
    first_item = catalog[0]
    required_fields = ["PRODUCT_ID", "Name", "Description", "Price", "Stock_availability"]
    for field in required_fields:
        assert field in first_item, f"Field {field} missing from catalog item"

def test_main_block_with_initialization_error():
    """Test main block with initialization error"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"
    mock_assistant = MagicMock()
    mock_assistant.id = "assistant_123"

    mock_client = MagicMock()
    mock_client.beta.threads.create.return_value = mock_thread
    mock_client.beta.assistants.create.return_value = mock_assistant

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', side_effect=Exception("Initialization error")), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('builtins.print') as mock_print:

        import importlib
        import app
        importlib.reload(app)

        try:
            app.run_main_block()
        except SystemExit:
            pass

        mock_print.assert_any_call("Error during initialization: Initialization error") 