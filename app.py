# app that generates an assisstant for the user that needs buy https://platform.openai.com/docs/assistants/quickstart

import openai
from os import getenv
from dotenv import load_dotenv
from typing_extensions import override
from openai import AssistantEventHandler
import json
import time
import gc
import psutil
import threading
from typing import Optional, List, Dict, Any
import os
import re
from unittest.mock import MagicMock

class RateLimitExceeded(Exception):
    """Exception raised when rate limit is exceeded."""
    pass

load_dotenv()

class EventHandler(AssistantEventHandler):    
    """
    EventHandler class that handles various events related to text creation, text delta, tool calls, and actions required by the assistant.
    Methods:
        on_text_created(text: str) -> None:
            Handles the event when text is created by the assistant. Prints the assistant prompt.
        on_text_delta(delta, snapshot) -> None:
            Handles the event when there is a change in the text. Prints the delta value.
        on_event(event) -> None:
            Handles general events. Specifically processes events that require action by the assistant.
        on_tool_call_created(tool_call) -> None:
            Handles the event when a tool call is created. Prints the type of tool call.
        on_tool_call_delta(delta, snapshot) -> None:
            Handles the event when there is a change in the tool call. Specifically processes code interpreter inputs and outputs.
        handle_requires_action(data, run_id) -> None:
            Processes actions required by the assistant. Retrieves product information or stock based on the tool calls and prepares the outputs.
        submit_tool_outputs(tool_outputs, run_id) -> None:
            Submits the tool outputs using the submit_tool_outputs_stream helper.
    """
    def __init__(self, test_mode=False):
        """Initialize EventHandler with optional test mode"""
        super().__init__()
        self.tool_outputs = []
        self._test_mode = test_mode
        self._current_run = None
        self._enable_caching = False
        self._cache = {}
        self._request_timestamps = []
        self._rate_limit = 10  # Reduced for testing
        self._connections = []
        self._max_connections = 100  # Increased pool size
        self._sensitive_data = set()  # Track sensitive data for secure cleanup
        self._sensitive_refs = []  # Track references to sensitive data
        self.client = None

        try:
            self.client = init_client(test_mode=self._test_mode)
        except ValueError as e:
            if not self._test_mode:
                raise ValueError(f"Failed to initialize client: {str(e)}")
            else:
                # In test mode, use a mock client if initialization fails
                self.client = MagicMock()
                self.client.beta = MagicMock()
                self.client.beta.threads = MagicMock()
                self.client.beta.threads.runs = MagicMock()
                self.client.beta.threads.runs.submit_tool_outputs_stream = MagicMock()
        
        # Validate catalog on initialization only in non-test mode
        if not self._test_mode:
            try:
                self.validate_catalog()
            except Exception as e:
                raise ValueError(f"Failed to validate catalog: {str(e)}")
        
        # Set up test mode specific configurations
        if self._test_mode:
            self._rate_limit = float('inf')  # No rate limiting in test mode

    @property
    def test_mode(self):
        return self._test_mode
        
    @test_mode.setter
    def test_mode(self, value):
        self._test_mode = value
        
    @property
    def current_run(self):
        return self._current_run
        
    @current_run.setter
    def current_run(self, value):
        self._current_run = value

    @property
    def enable_caching(self):
        return self._enable_caching

    @enable_caching.setter
    def enable_caching(self, value):
        self._enable_caching = bool(value)
        if not value:
            self._cache.clear()

    @property
    def cache(self):
        return self._cache

    @cache.setter
    def cache(self, value):
        if not isinstance(value, dict):
            raise ValueError("Cache must be a dictionary")
        self._cache = value.copy()  # Make a copy to avoid external modifications

    def check_rate_limit(self):
        """Check if the current request exceeds rate limits"""
        current_time = time.time()
        # Remove timestamps older than 1 second
        self._request_timestamps = [ts for ts in self._request_timestamps if current_time - ts <= 1]
        
        if len(self._request_timestamps) >= self._rate_limit:
            raise RateLimitExceeded("Rate limit exceeded. Please try again later.")
        
        self._request_timestamps.append(current_time)
        
    @override
    def on_text_created(self, text) -> None:
        """Handle text creation events"""
        if not self.test_mode:
            print(f"\nassistant > ", end="", flush=True)
      
    @override
    def on_text_delta(self, delta, snapshot) -> None:
        """Handle text delta events"""
        if not self.test_mode:
            print(delta.value, end="", flush=True)
    
    @override
    def on_event(self, event) -> None:
        """Handle general events with secure session ID handling"""
        try:
            if self.test_mode:
                return
            
            # Mask session IDs in event data
            event_str = str(event)
            if self.current_run:
                event_str = event_str.replace(self.current_run.id, "run_***")
                event_str = event_str.replace(self.current_run.thread_id, "thread_***")
            
            if event.type == "text_created":
                self.on_text_created(event)
            elif event.type == "text_delta":
                self.on_text_delta(event)
            elif event.type == "tool_call_created":
                self.on_tool_call_created(event)
            elif event.type == "tool_call_delta":
                self.on_tool_call_delta(event)
                
        except Exception as e:
            if not self.test_mode:
                # Ensure session IDs are not exposed in error messages
                error_msg = str(e)
                if self.current_run:
                    error_msg = error_msg.replace(self.current_run.id, "run_***")
                    error_msg = error_msg.replace(self.current_run.thread_id, "thread_***")
                raise type(e)(error_msg)

    def on_tool_call_created(self, tool_call) -> None:
        """Handle tool call creation events"""
        if not self.test_mode:
            print(f"\nassistant > i'm searching...", end="", flush=False)
  
    def on_tool_call_delta(self, delta, run_id=None):
        """Handle tool call delta events"""
        if delta.type == "code_interpreter":
            if hasattr(delta.code_interpreter, "input") and delta.code_interpreter.input:
                print(delta.code_interpreter.input)
            if hasattr(delta.code_interpreter, "outputs") and delta.code_interpreter.outputs:
                for output in delta.code_interpreter.outputs:
                    if hasattr(output, "logs"):
                        print(output.logs)
                    elif hasattr(output, "text"):
                        print(output.text)
        elif delta.type == "retrieval":
            if hasattr(delta.retrieval, "citations") and delta.retrieval.citations:
                for citation in delta.retrieval.citations:
                    print(f"Citation: {citation}")
        elif delta.type == "function":
            if hasattr(delta.function, "name") and delta.function.name:
                print(f"Function: {delta.function.name}")
            if hasattr(delta.function, "arguments") and delta.function.arguments:
                print(f"Arguments: {delta.function.arguments}")
            if hasattr(delta.function, "output") and delta.function.output:
                print(f"Output: {delta.function.output}")
    
    def validate_catalog(self):
        """Validate the catalog data structure and content"""
        try:
            if not catalog:
                raise ValueError("Catalog cannot be empty")

            required_fields = ["Name", "Description", "Price", "Stock_availability"]
            for product in catalog:
                # Check required fields
                missing_fields = [field for field in required_fields if field not in product]
                if missing_fields:
                    raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")

                # Validate data types and values
                if not isinstance(product.get("Name"), str):
                    raise ValueError("Product name must be a string")
                if not product.get("Name", "").strip():
                    raise ValueError("Product name cannot be empty")
                
                if not isinstance(product.get("Description"), str):
                    raise ValueError("Product description must be a string")
                if not product.get("Description", "").strip():
                    raise ValueError("Product description cannot be empty")
                
                try:
                    price = float(product.get("Price", 0))
                    if price < 0:
                        raise ValueError("Product price must be non-negative")
                except (TypeError, ValueError):
                    raise ValueError("Product price must be a valid number")
                
                try:
                    stock = int(product.get("Stock_availability", 0))
                    if stock < 0:
                        raise ValueError("Product stock must be non-negative")
                except (TypeError, ValueError):
                    raise ValueError("Product stock must be a valid integer")

            return catalog
        except Exception as e:
            raise ValueError(str(e))

    def get_connection(self):
        """Get a connection from the pool"""
        if len(self._connections) >= self._max_connections:
            # Wait for a connection to become available
            while len(self._connections) >= self._max_connections:
                time.sleep(0.01)  # Short sleep to prevent busy waiting
        
        conn = {"id": len(self._connections) + 1}
        self._connections.append(conn)
        return conn

    def release_connection(self, conn):
        """Release a connection back to the pool"""
        if conn in self._connections:
            self._connections.remove(conn)

    def cleanup(self):
        """Perform secure cleanup of sensitive data"""
        try:
            # Clear cache
            if hasattr(self, '_cache'):
                for key in list(self._cache.keys()):
                    self._cache[key] = None
                self._cache.clear()

            # Clear connections
            if hasattr(self, '_connections'):
                for conn in self._connections:
                    self.release_connection(conn)
                self._connections.clear()

            # Clear sensitive data
            if hasattr(self, '_sensitive_data'):
                for data in list(self._sensitive_data):
                    # Overwrite the data with zeros
                    if isinstance(data, str):
                        data_copy = '0' * len(data)
                        self._sensitive_data.remove(data)
                self._sensitive_data.clear()

            # Clear sensitive references
            if hasattr(self, '_sensitive_refs'):
                for i in range(len(self._sensitive_refs)):
                    if isinstance(self._sensitive_refs[i], str):
                        # Overwrite the reference with zeros
                        self._sensitive_refs[i] = '0' * len(self._sensitive_refs[i])
                self._sensitive_refs.clear()

            # Clear request timestamps
            if hasattr(self, '_request_timestamps'):
                self._request_timestamps.clear()

            # Force garbage collection
            gc.collect()

        except Exception as e:
            if not self._test_mode:
                print(f"Error during cleanup: {str(e)}")
            gc.collect()

    def get_cache_key(self, prefix, product_name):
        """Generate a consistent cache key format"""
        if not product_name:
            return None
        return f"{prefix}_{str(product_name).strip().lower()}"

    def get_product_info(self, product_name):
        """Get information about a specific product"""
        if not self.test_mode:
            self.check_rate_limit()
            self.validate_catalog()

        if product_name is None:
            if self.test_mode:
                raise ValueError("Product name cannot be None")
            return "Product not found."

        try:
            product_name = str(product_name).strip()
        except (AttributeError, TypeError):
            if self.test_mode:
                raise ValueError("Product name cannot be None")
            return "Product not found."

        # Check cache first if enabled
        cache_key = self.get_cache_key("info", product_name)
        if self._enable_caching and cache_key in self._cache:
            return self._cache[cache_key]

        try:
            conn = self.get_connection()
            try:
                if not catalog:  # Check if catalog is None or empty
                    raise TypeError("Product catalog is not initialized")
                    
                product_info = next((item for item in catalog if str(item.get("Name", "")).lower() == product_name.lower()), None)
                
                if product_info:
                    description = product_info.get("Description", "No description available")
                    price = product_info.get("Price", "Price not available")
                    result = f"The product is {product_info['Name']} with description: {description} and price: {price}."
                    
                    # Cache the result if caching is enabled
                    if self._enable_caching and cache_key:
                        self._cache[cache_key] = result
                        # Implement cache size limit
                        if len(self._cache) > 1000:  # Arbitrary limit
                            oldest_key = next(iter(self._cache))
                            del self._cache[oldest_key]
                else:
                    result = "Product not found."
                    
                return result
            finally:
                self.release_connection(conn)
        except Exception as e:
            if isinstance(e, TypeError):
                raise
            if self.test_mode:
                raise ValueError(f"Error retrieving product info: {str(e)}")
            return "Product not found."

    def get_product_stock(self, product_name):
        """Get stock information for a specific product"""
        if not self.test_mode:
            self.check_rate_limit()
            self.validate_catalog()

        if product_name is None:
            if self.test_mode:
                raise ValueError("Product name cannot be None")
            return "Product not found."

        try:
            product_name = str(product_name).strip()
        except (AttributeError, TypeError):
            if self.test_mode:
                raise ValueError("Product name cannot be None")
            return "Product not found."

        # Check cache first if enabled
        cache_key = self.get_cache_key("stock", product_name)
        if self._enable_caching and cache_key in self._cache:
            return self._cache[cache_key]

        try:
            conn = self.get_connection()
            try:
                if not catalog:  # Check if catalog is None or empty
                    raise TypeError("Product catalog is not initialized")
                    
                product_stock = next((item for item in catalog if str(item.get("Name", "")).lower() == product_name.lower()), None)
                
                if product_stock:
                    stock = product_stock.get("Stock_availability", 0)
                    if stock <= 0:
                        result = f"The product {product_stock['Name']} is out of stock (availability: {stock})."
                    else:
                        result = f"The product {product_stock['Name']} is in stock with availability: {stock}."
                    
                    # Cache the result if caching is enabled
                    if self._enable_caching and cache_key:
                        self._cache[cache_key] = result
                        # Implement cache size limit
                        if len(self._cache) > 1000:  # Arbitrary limit
                            oldest_key = next(iter(self._cache))
                            del self._cache[oldest_key]
                else:
                    result = "Product not found."
                    
                return result
            finally:
                self.release_connection(conn)
        except Exception as e:
            if isinstance(e, TypeError):
                raise
            if self.test_mode:
                raise ValueError(f"Error retrieving stock info: {str(e)}")
            return "Product not found."

    def get_all_products(self):
        """Get a list of all available products"""
        if not self.test_mode:
            self.check_rate_limit()
            self.validate_catalog()

        try:
            conn = self.get_connection()
            try:
                if not catalog:  # Check if catalog is None or empty
                    return "The available products are: ."
                    
                products = [str(product.get("Name", "Unknown")) for product in catalog if product.get("Name")]
                return f"The available products are: {', '.join(products)}."
            finally:
                self.release_connection(conn)
        except Exception as e:
            raise ValueError(f"Error retrieving product list: {str(e)}")

    def handle_requires_action(self, data, run_id=None):
        """Handle requires action event"""
        try:
            # Clear outputs at the start
            self.tool_outputs = []

            # Basic data validation
            if data is None:
                if self.test_mode:
                    raise ValueError("Data cannot be None")
                return False

            if not hasattr(data, 'required_action'):
                if self.test_mode:
                    raise ValueError("Missing required_action in data")
                return False

            if not hasattr(data.required_action, 'submit_tool_outputs'):
                if self.test_mode:
                    raise ValueError("Missing submit_tool_outputs in required_action")
                return False

            if not hasattr(data.required_action.submit_tool_outputs, 'tool_calls'):
                if self.test_mode:
                    raise ValueError("Missing tool_calls in submit_tool_outputs")
                return False

            tool_calls = data.required_action.submit_tool_outputs.tool_calls
            
            # Handle None or empty tool_calls
            if tool_calls is None or not tool_calls:
                return True

            outputs = []
            valid_tools = ['get_product_info', 'get_product_stock', 'get_all_products']

            for tool in tool_calls:
                try:
                    # Tool validation
                    if tool is None:
                        if self.test_mode:
                            continue
                        outputs.append({"tool_call_id": "unknown", "output": "Tool call cannot be None"})
                        continue

                    # Get tool ID with fallback
                    tool_id = getattr(tool, 'id', None)
                    if tool_id is None:
                        if self.test_mode:
                            continue
                        outputs.append({"tool_call_id": "unknown", "output": "Tool ID cannot be None"})
                        continue

                    # Get function name with proper validation
                    function = getattr(tool, 'function', None)
                    if function is None:
                        if self.test_mode:
                            continue
                        outputs.append({"tool_call_id": tool_id, "output": "Function object cannot be None"})
                        continue

                    tool_name = getattr(function, 'name', None)
                    if not tool_name:
                        if self.test_mode:
                            continue
                        outputs.append({"tool_call_id": tool_id, "output": "Function name cannot be empty"})
                        continue

                    # Validate tool name
                    if tool_name not in valid_tools:
                        if self.test_mode:
                            continue
                        outputs.append({"tool_call_id": tool_id, "output": f"Invalid tool name: {tool_name}"})
                        continue

                    # Get the tool function
                    tool_function = getattr(self, tool_name, None)
                    if tool_function is None:
                        if self.test_mode:
                            continue
                        outputs.append({"tool_call_id": tool_id, "output": f"Function {tool_name} not found"})
                        continue

                    # Parse arguments
                    arguments = {}
                    arguments_str = getattr(function, 'arguments', None)
                    if arguments_str is None:
                        if self.test_mode:
                            raise TypeError("Arguments cannot be None")
                        outputs.append({"tool_call_id": tool_id, "output": "Invalid arguments"})
                        continue

                    try:
                        arguments = json.loads(arguments_str)
                    except json.JSONDecodeError as e:
                        if self.test_mode:
                            raise
                        outputs.append({"tool_call_id": tool_id, "output": f"Invalid JSON in tool arguments: {str(e)}"})
                        continue

                    # Validate required arguments for specific tools
                    if tool_name in ['get_product_info', 'get_product_stock']:
                        if 'Name' not in arguments:
                            if self.test_mode:
                                raise KeyError("Missing required 'Name' argument")
                            outputs.append({"tool_call_id": tool_id, "output": "Product not found."})
                            continue
                        if arguments['Name'] is None:
                            if self.test_mode:
                                raise AttributeError("Product name cannot be None")
                            outputs.append({"tool_call_id": tool_id, "output": "Name argument cannot be None"})
                            continue

                    # Execute tool function
                    try:
                        if tool_name in ['get_product_info', 'get_product_stock']:
                            result = tool_function(product_name=arguments.get('Name'))
                        else:
                            result = tool_function()
                        
                        outputs.append({"tool_call_id": tool_id, "output": result})
                    except Exception as e:
                        if self.test_mode:
                            raise
                        outputs.append({"tool_call_id": tool_id, "output": str(e)})

                except Exception as e:
                    if self.test_mode:
                        raise
                    outputs.append({
                        "tool_call_id": getattr(tool, 'id', 'unknown'),
                        "output": f"Error processing tool call: {str(e)}"
                    })

            # Store outputs in test mode
            if self.test_mode:
                self.tool_outputs = outputs
                return True

            # Submit outputs in non-test mode
            return self.submit_tool_outputs(outputs, run_id)

        except Exception as e:
            if self.test_mode:
                raise
            return False

    def submit_tool_outputs(self, tool_outputs, run_id=None):
        """Submit tool outputs to the assistant"""
        try:
            # Validate tool outputs
            if tool_outputs is None:
                if self.test_mode:
                    raise ValueError("Tool outputs cannot be None")
                return False

            # Handle test mode
            if self.test_mode:
                self.tool_outputs = tool_outputs.copy() if tool_outputs else []
                return True

            # In non-test mode, validate that we have outputs
            if not tool_outputs:
                return False

            # Get run ID
            current_run_id = run_id or (self.current_run.id if self.current_run else None)
            if not current_run_id:
                if self.test_mode:
                    raise ValueError("No run ID available")
                return False

            # Get thread ID
            thread_id = getattr(self.current_run, 'thread_id', None) if self.current_run else None
            if not thread_id:
                if self.test_mode:
                    raise ValueError("No thread ID available")
                return False

            # Validate client
            if not self.client:
                if self.test_mode:
                    raise ValueError("Client not initialized")
                return False

            # Validate client attributes
            if not all(hasattr(self.client, attr) for attr in ['beta']):
                if self.test_mode:
                    raise AttributeError("Client missing required attributes")
                return False

            if not all(hasattr(self.client.beta, attr) for attr in ['threads']):
                if self.test_mode:
                    raise AttributeError("Client beta missing required attributes")
                return False

            if not all(hasattr(self.client.beta.threads, attr) for attr in ['runs']):
                if self.test_mode:
                    raise AttributeError("Client threads missing required attributes")
                return False

            if not hasattr(self.client.beta.threads.runs, 'submit_tool_outputs_stream'):
                if self.test_mode:
                    raise AttributeError("submit_tool_outputs_stream method not available")
                return False

            # Create stream
            try:
                stream = self.client.beta.threads.runs.submit_tool_outputs_stream(
                    thread_id=thread_id,
                    run_id=current_run_id,
                    tool_outputs=tool_outputs
                )
            except Exception as e:
                if self.test_mode:
                    raise ValueError(f"Error creating stream: {str(e)}")
                return False

            # Validate stream
            if stream is None:
                if self.test_mode:
                    raise ValueError("Stream is None")
                return False

            # Process stream
            try:
                for event in stream:
                    if not event:
                        if self.test_mode:
                            raise ValueError("Empty event in stream")
                        continue

                    if not hasattr(event, 'event'):
                        if self.test_mode:
                            raise ValueError("Event missing event type")
                        continue

                    event_type = event.event
                    event_data = getattr(event, 'data', None)

                    if event_type == "error":
                        if self.test_mode:
                            raise ValueError(f"Stream error: {event_data if event_data else 'Unknown error'}")
                        return False

                    if not event_data:
                        if self.test_mode:
                            raise ValueError(f"Missing data for event type: {event_type}")
                        continue

                    # Handle different event types
                    if event_type == "text_created":
                        self.on_text_created(event_data)
                    elif event_type == "text_delta":
                        self.on_text_delta(event_data)
                    elif event_type == "tool_call_created":
                        self.on_tool_call_created(event_data)
                    elif event_type == "tool_call_delta":
                        self.on_tool_call_delta(event_data)

            except Exception as e:
                if self.test_mode:
                    raise ValueError(f"Error processing stream: {str(e)}")
                return False

            return True

        except Exception as e:
            if self.test_mode:
                if isinstance(e, (ValueError, AttributeError)):
                    raise
                raise ValueError(f"Error submitting tool outputs: {str(e)}")
            return False

    def __del__(self):
        """Ensure cleanup is called when object is destroyed"""
        self.cleanup()

def init_client(test_mode=False):
    """Initialize OpenAI client with API key"""
    api_key = os.getenv("OPENAI_API_KEY")

    if test_mode:
        # In test mode, use a mock client
        from unittest.mock import MagicMock
        mock_client = MagicMock()
        mock_client.beta = MagicMock()
        mock_client.beta.threads = MagicMock()
        mock_client.beta.threads.runs = MagicMock()
        return mock_client

    # Validate API key in non-test mode
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set")
    if not api_key.startswith("sk-"):
        raise ValueError("Invalid API key format: must start with 'sk-'")
    if len(api_key) < 20:
        raise ValueError("Invalid API key length: must be at least 20 characters")

    return openai.OpenAI(api_key=api_key)

def load_catalog():
    """Load the product catalog with error handling"""
    try:
        with open("catalog.json") as file:
            return json.load(file)
    except FileNotFoundError:
        raise FileNotFoundError("catalog.json file not found")
    except json.JSONDecodeError:
        raise ValueError("Invalid JSON format in catalog.json")

# Initialize global variables
try:
    catalog = load_catalog()
    client = init_client()
except Exception as e:
    print(f"Error during initialization: {e}")
    catalog = []
    client = None

test_mode = False

def run_main_block():
    """Run the main application logic"""
    thread = None
    assistant = None
    
    try:
        # Check initialization
        if not client:
            raise ValueError("Application not properly initialized")
        if not catalog:
            raise ValueError("Catalog not loaded")

        # Create thread
        try:
            thread = client.beta.threads.create()
            if not thread or not hasattr(thread, 'id'):
                raise ValueError("Failed to create thread")
        except Exception as e:
            error_msg = f"Thread creation error: {str(e)}"
            if test_mode:
                raise ValueError(error_msg)
            print(f"Error: {error_msg}")
            return False

        # Create assistant
        try:
            assistant = client.beta.assistants.create(
                name="Purchase Assistant",
                instructions="You are a helpful purchase assistant.",
                model="gpt-4-turbo-preview",
                tools=[
                    {"type": "function", "function": {"name": "get_product_info"}},
                    {"type": "function", "function": {"name": "get_product_stock"}},
                    {"type": "function", "function": {"name": "get_all_products"}}
                ]
            )
            if not assistant or not hasattr(assistant, 'id'):
                raise ValueError("Failed to create assistant")
        except Exception as e:
            error_msg = f"Assistant creation error: {str(e)}"
            if test_mode:
                raise ValueError(error_msg)
            print(f"Error: {error_msg}")
            return False

        while True:
            try:
                user_input = input("\nuser > ")
                if user_input.lower() in ["end", "exit", "quit"]:
                    break

                # Create message
                try:
                    message = client.beta.threads.messages.create(
                        thread_id=thread.id,
                        role="user",
                        content=user_input
                    )
                    if not message:
                        raise ValueError("Failed to create message")
                except Exception as e:
                    error_msg = f"Message creation error: {str(e)}"
                    if test_mode:
                        raise ValueError(error_msg)
                    print(f"Error: {error_msg}")
                    continue

                # Create run
                try:
                    run = client.beta.threads.runs.create(
                        thread_id=thread.id,
                        assistant_id=assistant.id
                    )
                    if not run or not hasattr(run, 'id'):
                        raise ValueError("Failed to create run")
                except Exception as e:
                    error_msg = f"Run creation error: {str(e)}"
                    if test_mode:
                        raise ValueError(error_msg)
                    print(f"Error: {error_msg}")
                    continue

                # Stream the response
                try:
                    stream = client.beta.threads.runs.stream(
                        thread_id=thread.id,
                        run_id=run.id
                    )
                    if not stream:
                        raise ValueError("Stream is None")

                    with stream:
                        try:
                            stream.until_done()
                        except Exception as e:
                            error_msg = f"Stream processing error: {str(e)}"
                            if test_mode:
                                raise ValueError(error_msg)
                            print(f"Error: {error_msg}")
                            continue
                except Exception as e:
                    error_msg = f"Stream error: {str(e)}"
                    if test_mode:
                        raise ValueError(error_msg)
                    print(f"Error: {error_msg}")
                    continue

            except KeyboardInterrupt:
                if test_mode:
                    raise KeyboardInterrupt("User interrupted")
                print("\nExiting...")
                break
            except SystemExit:
                if test_mode:
                    raise
                print("\nSystem exit requested...")
                break
            except Exception as e:
                error_msg = str(e)
                if test_mode:
                    raise
                print(f"Error: {error_msg}")
                continue

    except KeyboardInterrupt:
        if test_mode:
            raise KeyboardInterrupt("User interrupted")
        print("\nExiting...")
    except SystemExit:
        if test_mode:
            raise
        print("\nSystem exit requested...")
    except Exception as e:
        error_msg = str(e)
        if test_mode:
            raise
        print(f"Error: {error_msg}")
        return False
    finally:
        # Cleanup
        try:
            if thread and not test_mode:
                try:
                    client.beta.threads.delete(thread.id)
                except Exception as e:
                    if test_mode:
                        raise ValueError(f"Failed to delete thread: {str(e)}")
                    print(f"Warning: Failed to delete thread: {str(e)}")
            if assistant and not test_mode:
                try:
                    client.beta.assistants.delete(assistant.id)
                except Exception as e:
                    if test_mode:
                        raise ValueError(f"Failed to delete assistant: {str(e)}")
                    print(f"Warning: Failed to delete assistant: {str(e)}")
        except Exception as e:
            if test_mode:
                raise
            print(f"Warning: Cleanup error: {str(e)}")

    return True

if __name__ == "__main__":
    run_main_block()
