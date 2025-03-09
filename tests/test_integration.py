import pytest
from unittest.mock import patch, MagicMock
import os
import json
from app import EventHandler, init_client, load_catalog

def test_main_block_with_complete_flow(mock_openai_client):
    """Test main block with complete flow and better assertions"""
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

def test_main_block_with_error_handling(mock_openai_client):
    """Test main block with error handling"""
    mock_openai_client.beta.threads.messages.create.side_effect = Exception("API Error")

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_openai_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_openai_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["query1"]), \
         patch('app.client', new=mock_openai_client), \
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

        mock_print.assert_any_call("Error during initialization: API Error")

def test_end_to_end_product_flow(event_handler, sample_catalog):
    """Test end-to-end product information flow"""
    with patch('app.catalog', sample_catalog):
        # Test get product info
        info_result = event_handler.get_product_info("Apple MacBook Pro")
        assert "The product is Apple MacBook Pro" in info_result
        assert "16-inch, 16GB RAM, 1TB SSD" in info_result
        assert "2399" in info_result

        # Test get product stock
        stock_result = event_handler.get_product_stock("Apple MacBook Pro")
        assert "The product Apple MacBook Pro is in stock" in stock_result
        assert "15" in stock_result

        # Test get all products
        all_products = event_handler.get_all_products()
        assert "Apple MacBook Pro" in all_products
        assert "Samsung Galaxy S21" in all_products

def test_integration_with_openai_client(mock_openai_client):
    """Test integration with OpenAI client"""
    handler = EventHandler()
    handler.test_mode = False
    handler.current_run = MagicMock(thread_id="thread_123", id="run_123")

    with patch('app.client', mock_openai_client):
        # Test message creation
        handler.on_text_created("test message")
        mock_openai_client.beta.threads.messages.create.assert_called_once()

        # Test run creation
        mock_run = MagicMock(id="run_123")
        mock_openai_client.beta.threads.runs.create.return_value = mock_run
        handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        mock_openai_client.beta.threads.runs.submit_tool_outputs_stream.assert_called_once()

def test_full_conversation_flow(mock_openai_client, sample_catalog):
    """Test full conversation flow with multiple interactions"""
    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_openai_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_openai_client), \
         patch('app.load_catalog', return_value=sample_catalog), \
         patch('builtins.input', side_effect=[
             "Tell me about the MacBook Pro",
             "What's the stock level?",
             "Show me all products",
             "END"
         ]), \
         patch('app.client', new=mock_openai_client), \
         patch('app.catalog', new=sample_catalog), \
         patch('os.getenv', return_value="test-key"):

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify all interactions
        assert mock_openai_client.beta.threads.messages.create.call_count == 3
        assert mock_openai_client.beta.threads.runs.create.call_count == 3
        assert mock_openai_client.beta.threads.runs.stream.call_count == 3

def test_error_recovery_flow(mock_openai_client, sample_catalog):
    """Test error recovery in conversation flow"""
    call_count = 0
    def side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise Exception("Temporary error")
        return MagicMock()

    mock_openai_client.beta.threads.messages.create.side_effect = side_effect

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_openai_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_openai_client), \
         patch('app.load_catalog', return_value=sample_catalog), \
         patch('builtins.input', side_effect=["query1", "query2", "END"]), \
         patch('app.client', new=mock_openai_client), \
         patch('app.catalog', new=sample_catalog), \
         patch('os.getenv', return_value="test-key"), \
         patch('builtins.print') as mock_print:

        import importlib
        import app
        importlib.reload(app)

        try:
            app.run_main_block()
        except SystemExit:
            pass

        # Verify error handling and recovery
        mock_print.assert_any_call("Error during initialization: Temporary error")

def test_catalog_integration(mock_openai_client):
    """Test integration with catalog operations"""
    test_catalog = [
        {
            "PRODUCT_ID": 1,
            "Name": "Test Product",
            "Description": "Test Description",
            "Price": 100,
            "Stock_availability": 10
        }
    ]

    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_openai_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_openai_client), \
         patch('app.load_catalog', return_value=test_catalog), \
         patch('builtins.input', side_effect=["Show me Test Product", "END"]), \
         patch('app.client', new=mock_openai_client), \
         patch('app.catalog', new=test_catalog), \
         patch('os.getenv', return_value="test-key"):

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify catalog integration
        mock_openai_client.beta.threads.messages.create.assert_called_once()
        mock_openai_client.beta.threads.runs.create.assert_called_once()

def test_stream_integration(mock_openai_client, mock_stream):
    """Test integration with streaming responses"""
    handler = EventHandler()
    handler.test_mode = False
    handler.current_run = MagicMock(thread_id="thread_123", id="run_123")

    mock_openai_client.beta.threads.runs.submit_tool_outputs_stream.return_value = mock_stream

    with patch('app.client', mock_openai_client):
        handler.submit_tool_outputs([{"tool_call_id": "1", "output": "test"}], "run_123")
        
        # Verify stream handling
        mock_stream.__enter__.assert_called_once()
        mock_stream.__exit__.assert_called_once()
        mock_openai_client.beta.threads.runs.submit_tool_outputs_stream.assert_called_once()

def test_cleanup_integration(mock_openai_client):
    """Test cleanup integration"""
    def mock_init(self, api_key=None, **kwargs):
        self.api_key = api_key or "test-key"
        self.beta = mock_openai_client.beta

    with patch('openai.OpenAI.__init__', mock_init), \
         patch('app.init_client', return_value=mock_openai_client), \
         patch('app.load_catalog', return_value=[{"Name": "Test Product"}]), \
         patch('builtins.input', side_effect=["END"]), \
         patch('app.client', new=mock_openai_client), \
         patch('app.catalog', new=[{"Name": "Test Product"}]), \
         patch('os.getenv', return_value="test-key"), \
         patch('sys.exit') as mock_exit:

        import importlib
        import app
        importlib.reload(app)

        app.run_main_block()

        # Verify cleanup
        mock_exit.assert_called_once_with(0) 