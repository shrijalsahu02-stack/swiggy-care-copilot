# API Testing and Performance Report

## 1. Overview

The Swiggy Care Copilot exposes four REST API endpoints using FastAPI.

- GET /health
- POST /predict-risk
- POST /triage
- POST /ask

Testing was performed locally using FastAPI TestClient.

## 2. Successful API Tests

| Endpoint | HTTP Status | Result |
|---|---:|---|
| /health | 200 | Service healthy |
| /predict-risk | 200 | Refund risk prediction returned |
| /triage | 200 | Ticket classified as late_delivery |
| /ask | 200 | Agent returned order details and execution trace |

## 3. Actual Model Outputs

### Refund Risk

- Test order: ORD001627
- Refund probability: 0.194
- Decision threshold: 0.15
- Prediction: 1
- Risk level: High
- Recommendation: Human review

### Ticket Classification

- Test complaint: My delivery is delayed by 50 minutes.
- Predicted category: late_delivery
- Confidence: 0.9999

### Customer Support Agent

- Test order: ORD003027
- Order value: INR 377
- Delivery delay: 34 minutes
- Selected tool: get_order_details
- Execution stages: Perceive, Reason, Act, Observe

## 4. Error Handling Tests

| Test | Actual HTTP Status | Expected HTTP Status | Result |
|---|---:|---:|---|
| Invalid order ID | 404 | 404 | PASS |
| Empty ticket text | 422 | 422 | PASS |
| Missing message | 422 | 422 | PASS |
| Missing order ID | 422 | 422 | PASS |

All four error-handling tests passed.

## 5. API Performance Logs

The following measurements were collected during the successful endpoint test run.

| Endpoint | Latency (ms) |
|---|---:|
| /health | 0.004 |
| /predict-risk | 487.369 |
| /triage | 54.081 |
| /ask | 214.887 |

These are single-run local TestClient measurements, not production latency benchmarks.

## 6. API Log File

Actual API request and response summaries are recorded in:

`data/processed/api_requests.jsonl`

Number of log entries currently recorded: 5

The log includes timestamps, endpoint names, request summaries, response summaries, HTTP status codes and latency.

FastAPI request validation errors occurring before endpoint execution are not currently included in this application-level JSONL log.

## 7. Batch vs Real-Time Inference

### Real-Time Inference

The REST API accepts one request at a time.

Examples:
- Predicting refund risk for one order.
- Classifying one support ticket.
- Answering one customer question.

### Batch Inference

Batch inference processes multiple records together.

It can be implemented using the existing trained models and dataset-processing pipeline. A dedicated batch API endpoint has not been implemented in this version.

## 8. Monitoring

Potential monitoring indicators include:

- API request volume.
- HTTP error rates.
- Endpoint response latency.
- Refund-risk prediction distribution.
- Ticket category distribution.
- Prediction confidence.
- Model performance against subsequently verified outcomes.

## 9. Model Versioning

The project uses versioned model artifacts and records model information in `models/model_registry.md`.

Model predictions should be monitored for data drift and performance degradation before replacing deployed model versions.

## 10. Limitations and Responsible AI

- The project uses synthetic order and ticket data.
- Refund-risk predictions are decision-support outputs, not automatic refund decisions.
- High-risk cases require human review.
- The refund-risk model uses post-delivery information and should not be interpreted as a pre-delivery prediction model.
- API measurements are from a local development environment.
- Agent memory is in-process and is not persistent across application restarts.
- Production deployment would require authentication, access controls, secure logging, monitoring and persistent memory.
- Customer information should not be placed in the demonstration API logs.

## 11. Conclusion

All four API endpoints returned successful responses in the recorded functional tests. All four invalid-input tests returned the expected HTTP status codes.

The API connects the project's refund-risk model, ticket classifier and customer-support agent into one locally testable application.

Report generation date: 2026-12-22
