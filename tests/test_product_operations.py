import pytest
from unittest.mock import patch, MagicMock
import json
from app import EventHandler

def test_get_product_info_existing_product(event_handler, sample_catalog):
    """Test getting information for an existing product"""
    with patch('app.catalog', sample_catalog):
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function.name = "get_product_info"
        tool_call.function.arguments = json.dumps({"Name": "Apple MacBook Pro"})
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        event_handler.handle_requires_action(data, "run_id")
        
        expected_output = "The product is Apple MacBook Pro with description: 16-inch, 16GB RAM, 1TB SSD and price: 2399."
        assert any(output["tool_call_id"] == "test_id" and expected_output in output["output"] 
                  for output in event_handler.tool_outputs)

def test_get_product_info_nonexistent_product(event_handler, sample_catalog):
    """Test getting information for a non-existent product"""
    with patch('app.catalog', sample_catalog):
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function.name = "get_product_info"
        tool_call.function.arguments = json.dumps({"Name": "NonExistentProduct"})
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        event_handler.handle_requires_action(data, "run_id")
        
        assert any(output["tool_call_id"] == "test_id" and "Product not found." in output["output"] 
                  for output in event_handler.tool_outputs)

def test_get_product_info_with_none_name():
    """Test get_product_info with None name"""
    handler = EventHandler()
    with pytest.raises(AttributeError) as exc_info:
        handler.get_product_info(None)
    assert "Product name cannot be None" in str(exc_info.value)

def test_get_product_stock_existing_product(event_handler, sample_catalog):
    """Test getting stock for an existing product"""
    with patch('app.catalog', sample_catalog):
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function.name = "get_product_stock"
        tool_call.function.arguments = json.dumps({"Name": "Samsung Galaxy S21"})
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        event_handler.handle_requires_action(data, "run_id")
        
        expected_output = "The product Samsung Galaxy S21 is in stock with availability: 30."
        assert any(output["tool_call_id"] == "test_id" and expected_output in output["output"] 
                  for output in event_handler.tool_outputs)

def test_get_product_stock_nonexistent_product(event_handler, sample_catalog):
    """Test getting stock for a non-existent product"""
    with patch('app.catalog', sample_catalog):
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function.name = "get_product_stock"
        tool_call.function.arguments = json.dumps({"Name": "NonExistentProduct"})
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        event_handler.handle_requires_action(data, "run_id")
        
        assert any(output["tool_call_id"] == "test_id" and "Product not found." in output["output"] 
                  for output in event_handler.tool_outputs)

def test_get_product_stock_with_none_name():
    """Test get_product_stock with None name"""
    handler = EventHandler()
    with pytest.raises(AttributeError) as exc_info:
        handler.get_product_stock(None)
    assert "Product name cannot be None" in str(exc_info.value)

def test_get_all_products(event_handler, sample_catalog):
    """Test listing all available products"""
    with patch('app.catalog', sample_catalog):
        tool_call = MagicMock()
        tool_call.id = "test_id"
        tool_call.function.name = "get_all_products"
        tool_call.function.arguments = json.dumps({"Name": ""})
        
        data = MagicMock()
        data.required_action.submit_tool_outputs.tool_calls = [tool_call]
        
        event_handler.handle_requires_action(data, "run_id")
        
        expected_products = ["Apple MacBook Pro", "Samsung Galaxy S21"]
        output = next(output["output"] for output in event_handler.tool_outputs 
                     if output["tool_call_id"] == "test_id")
        for product in expected_products:
            assert product in output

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

def test_product_search_comprehensive(event_handler, sample_catalog):
    """Test product search with comprehensive scenarios"""
    with patch('app.catalog', sample_catalog):
        # Test exact match with assertions for all fields
        result = event_handler.get_product_info("Apple MacBook Pro")
        assert all(text in result for text in [
            "The product is Apple MacBook Pro",
            "16-inch, 16GB RAM, 1TB SSD",
            "2399"
        ])
        
        # Test case variations
        variations = ["APPLE MACBOOK PRO", "apple macbook pro", "Apple MacBook Pro"]
        for variant in variations:
            result = event_handler.get_product_info(variant)
            assert "The product is Apple MacBook Pro" in result
        
        # Test whitespace handling
        whitespace_variants = [" Apple MacBook Pro ", "\tApple MacBook Pro\n"]
        for variant in whitespace_variants:
            result = event_handler.get_product_info(variant)
            assert "The product is Apple MacBook Pro" in result
        
        # Test invalid inputs
        invalid_inputs = [
            "",  # Empty string
            " ",  # Whitespace only
            "\n",  # Newline only
            "   \t   ",  # Mixed whitespace
            None,  # None value
            123,  # Number
            True,  # Boolean
            [],  # Empty list
            {},  # Empty dict
        ]
        for invalid_input in invalid_inputs:
            if invalid_input is None:
                with pytest.raises(AttributeError):
                    event_handler.get_product_info(invalid_input)
            elif isinstance(invalid_input, (int, bool, list, dict)):
                result = event_handler.get_product_info(invalid_input)
                assert "Product not found." in result
            else:
                result = event_handler.get_product_info(invalid_input)
                assert "Product not found." in result

def test_catalog_operations_comprehensive(event_handler):
    """Test catalog operations with comprehensive scenarios"""
    # Test with various catalog structures
    catalog_variations = [
        # Normal catalog
        [{"PRODUCT_ID": 1, "Name": "Test", "Description": "Test", "Price": 100, "Stock_availability": 10}],
        # Empty catalog
        [],
        # Catalog with missing fields
        [{"Name": "Test"}],
        # Catalog with extra fields
        [{"PRODUCT_ID": 1, "Name": "Test", "Extra": "Field", "Description": "Test", "Price": 100, "Stock_availability": 10}],
        # Catalog with invalid types
        [{"PRODUCT_ID": "1", "Name": 123, "Description": True, "Price": "100", "Stock_availability": "10"}],
        # Catalog with None values
        [{"PRODUCT_ID": None, "Name": None, "Description": None, "Price": None, "Stock_availability": None}],
    ]
    
    for catalog in catalog_variations:
        with patch('app.catalog', catalog):
            # Test get_all_products
            result = event_handler.get_all_products()
            if catalog:
                for product in catalog:
                    if isinstance(product.get("Name"), str):
                        assert product["Name"] in result
            else:
                assert result == "The available products are: ."
            
            # Test get_product_info
            if catalog and isinstance(catalog[0].get("Name"), str):
                result = event_handler.get_product_info(catalog[0]["Name"])
                assert catalog[0]["Name"] in result
            
            # Test get_product_stock
            if catalog and isinstance(catalog[0].get("Name"), str):
                result = event_handler.get_product_stock(catalog[0]["Name"])
                assert catalog[0]["Name"] in result 