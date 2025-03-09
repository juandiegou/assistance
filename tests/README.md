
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