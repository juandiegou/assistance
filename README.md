# Purchase Assistant

A smart purchase assistant that uses OpenAI API to interact with users and handle product-related queries.

## Features

- Product information retrieval
- Stock availability checking
- Complete product catalog listing
- Smart interaction using OpenAI's API
- Robust error handling
- Rate limiting and caching
- Secure data handling

## Prerequisites

- Python 3.8 or higher
- Virtual environment (recommended)
- OpenAI API key

## Dependencies

Main dependencies:
```bash
openai>=1.65.4
python-dotenv>=1.0.1
typing_extensions>=4.12.2
pytest>=8.3.5
pytest-cov>=4.1.0
psutil>=7.0.0
```

For complete list of dependencies, see `requirements.txt`.

## Installation

1. Clone the repository:
```bash
git clone https://github.com/juandiegou/assistance.git
cd assistance
```

2. Create and activate a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Unix/macOS
venv\Scripts\activate     # On Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
Create a `.env` file in the project root with:
```
OPENAI_API_KEY=your_api_key_here
```

5. Set up the catalog:
Create a `catalog.json` file with your product data:
```json
[
    {
        "PRODUCT_ID": 1,
        "Name": "Product Name",
        "Description": "Product Description",
        "Price": 100,
        "Stock_availability": 10
    }
]
```

## Usage

1. Start the assistant:
```bash
python app.py
```

2. Interact with the assistant:
- Query product information: "Tell me about Product Name"
- Check stock: "Is Product Name in stock?"
- List products: "What products are available?"
- Exit: Type "END"

Example interaction:
```
> Tell me about MacBook Pro
assistant > The product is Apple MacBook Pro with description: 16-inch, 16GB RAM, 1TB SSD and price: 2399.

> Is MacBook Pro in stock?
assistant > The product Apple MacBook Pro is in stock with availability: 15.

> What products are available?
assistant > The available products are: Apple MacBook Pro, Samsung Galaxy S21.
```

## Testing

The project includes comprehensive test coverage for all functionalities in a single test file `tests/test_purchase_assistant.py`.

### Running Tests

1. Run all tests:
```bash
pytest tests/test_purchase_assistant.py -v
```

2. Run test categories:
```bash
# Security tests
pytest tests/test_purchase_assistant.py -v -k "security"

# Product operations tests
pytest tests/test_purchase_assistant.py -v -k "product"

# Integration tests
pytest tests/test_purchase_assistant.py -v -k "integration"

# Performance tests
pytest tests/test_purchase_assistant.py -v -k "performance"
```

3. Run with coverage:
```bash
pytest tests/test_purchase_assistant.py --cov=app --cov-report=term-missing
```

4. Run specific tests:
```bash
# Core functionality
pytest tests/test_purchase_assistant.py::test_catalog_loading -v
pytest tests/test_purchase_assistant.py::test_get_product_info_existing_product -v

# Error handling
pytest tests/test_purchase_assistant.py::test_error_handling_improved -v

# Security
pytest tests/test_purchase_assistant.py::test_sensitive_data_handling -v

# Performance
pytest tests/test_purchase_assistant.py::test_performance_under_load -v
pytest tests/test_purchase_assistant.py::test_concurrent_requests -v

# Integration
pytest tests/test_purchase_assistant.py::test_openai_api_integration -v
```

5. Run with timing details:
```bash
pytest tests/test_purchase_assistant.py -v --durations=0
```

### Test Categories

1. **Core Functionality Tests**
   - Catalog loading and validation
   - Product information retrieval
   - Stock availability checking
   - Product listing
   - Data type validation
   - Required fields validation

2. **Error Handling Tests**
   - Invalid inputs
   - Empty inputs
   - Special characters
   - Non-existent products
   - Case sensitivity
   - Whitespace handling
   - Malformed JSON
   - Missing fields

3. **Security Tests**
   - API key protection
   - Sensitive data handling
   - Input sanitization
   - Error message security
   - Rate limiting
   - Session security
   - File access security
   - Data sanitization

4. **Performance Tests**
   - Response times (target: <100ms)
   - Concurrent requests (50 users, 20 requests each)
   - Memory usage (<100MB growth)
   - Connection pool (max 100 connections)
   - Cache performance (>40% hit rate)
   - Rate limiting (1000 req/s)

5. **Integration Tests**
   - OpenAI API integration
   - Event handling
   - Thread management
   - Assistant configuration
   - Stream processing
   - Error recovery

6. **Resource Management Tests**
   - Memory leak prevention
   - Connection pool management
   - Cache invalidation
   - Resource cleanup
   - Graceful shutdown

## Project Structure

```
assistance/
├── app.py                      # Main application file
├── tests/
│   ├── test_purchase_assistant.py  # Main test suite
│   └── README.md                   # Testing documentation
├── catalog.json                # Product catalog
├── requirements.txt            # Project dependencies
├── .env                       # Environment variables
└── README.md                  # Project documentation
```

## Contributing

Please follow these guidelines when contributing:

1. Follow conventional commits format:
   - feat: New feature
   - fix: Bug fix
   - docs: Documentation changes
   - test: Adding or modifying tests
   - refactor: Code refactoring
   - chore: Maintenance tasks

2. Ensure all tests pass before submitting PR:
   ```bash
   # Run all tests with coverage
   pytest tests/ --cov=app --cov-report=term-missing
   
   # Ensure no security vulnerabilities
   pytest tests/test_purchase_assistant.py::test_api_security -v
   
   # Check performance
   pytest tests/test_purchase_assistant.py::test_performance_under_load -v
   ```

3. Add tests for new features
4. Update documentation as needed

## Security

- Never commit API keys or sensitive data
- Use environment variables for secrets
- Follow secure coding practices
- Validate all inputs
- Handle errors securely
- Regular security testing with:
  ```bash
  # Run all security tests
  pytest tests/test_purchase_assistant.py::test_api_security -v
  pytest tests/test_purchase_assistant.py::test_sensitive_data_handling -v
  pytest tests/test_purchase_assistant.py::test_error_message_security -v
  ```

## Performance Considerations

- Rate limiting: 1000 requests/second
- Caching: Available for frequent queries with >40% target hit rate
- Connection pooling: Max 100 connections
- Memory usage: <100MB growth under load
- Response time: <100ms target
- Performance testing:
  ```bash
  # Run all performance tests
  pytest tests/test_purchase_assistant.py::test_performance_under_load -v
  pytest tests/test_purchase_assistant.py::test_concurrent_requests -v
  pytest tests/test_purchase_assistant.py::test_memory_usage_under_load -v
  ```

## Troubleshooting

1. API Key Issues:
   - Verify .env file exists
   - Check API key format (should start with 'sk-')
   - Ensure environment variable is loaded
   - Run API key tests:
     ```bash
     pytest tests/test_purchase_assistant.py::test_api_key_security -v
     pytest tests/test_purchase_assistant.py::test_init_client_with_invalid_key -v
     ```

2. Catalog Issues:
   - Verify catalog.json exists and is valid JSON
   - Check required fields: "Name", "Description", "Price", "Stock_availability"
   - Run catalog tests:
     ```bash
     pytest tests/test_purchase_assistant.py::test_catalog_validation -v
     pytest tests/test_purchase_assistant.py::test_catalog_loading -v
     ```

3. Test Failures:
   - Check Python version (>= 3.8)
   - Verify all dependencies installed
   - Ensure catalog.json is properly formatted
   - Check for rate limiting issues
   - Run specific failing test with -v flag for verbose output
   - Check test logs in pytest output

4. Performance Issues:
   - Monitor rate limiting
   - Check cache hit rates
   - Verify connection pool size
   - Run performance diagnostics:
     ```bash
     pytest tests/test_purchase_assistant.py::test_performance_under_load -v --durations=0
     ```

## License

MIT License

Copyright (c) 2024

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Contact

For questions and support:
1. Open an issue on the GitHub repository
2. Include relevant test output and logs
3. Provide system information (Python version, OS)
