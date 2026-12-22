# Automated API Testing Report

## Overview

The FastAPI application was tested using Python unittest and FastAPI TestClient.
The tests cover the health endpoint, refund-risk prediction, ticket triage,
agent response, invalid order handling, and empty-ticket validation.

## Test Results

- Total tests executed: 6
- Tests passed: 6
- Tests failed: 0
- Execution time: 0.560 seconds
- Overall result: PASS

## Individual Test Cases

1. test_health_endpoint — verifies API health response.
2. test_refund_risk_endpoint — verifies refund-risk endpoint.
3. test_ticket_triage_endpoint — verifies ticket classification endpoint.
4. test_agent_endpoint — verifies customer-care agent endpoint.
5. test_invalid_order_returns_404 — verifies invalid order handling.
6. test_empty_ticket_is_rejected — verifies empty-ticket validation.

## How to Run

Run the following command from the project root:

```bash
python -m unittest discover -s tests -v
```

## Limitations

- These tests verify selected API behaviours and validation cases.
- They do not represent exhaustive security, load, or production integration testing.
- Model performance should be evaluated separately using the modelling reports.

## Conclusion

All six automated API tests passed in the recorded execution.
This provides basic regression-testing evidence for the FastAPI application.
