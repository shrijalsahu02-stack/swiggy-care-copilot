
# Swiggy Care Copilot - Agent Implementation Report

## 1. Introduction

The agent component integrates customer message understanding, tool selection,
tool execution, response generation and conversation memory.

The agent follows a deterministic workflow:

Perceive -> Reason -> Act -> Observe

## 2. Agent Architecture

### 2.1 Perceive

Identifies customer intent and extracts order IDs using rule-based
text matching.

Supported intents:
- Order details
- Delay compensation
- Refund-risk prediction
- Policy search

### 2.2 Reason

Selects the appropriate tool based on the identified customer intent.

### 2.3 Act

Executes the selected tool:

- get_order_details()
- calculate_delay_compensation()
- predict_refund_risk()
- search_policy()

### 2.4 Observe

Converts tool outputs into customer-readable responses.

## 3. Structured Execution Logging

Each execution generates:
- Unique execution ID
- Execution stage
- UTC timestamp
- Execution duration in milliseconds
- Execution status
- Tool output or response

The four stages were verified successfully in the compensation test.

Observed stage durations:
- Perceive: 0.082 ms
- Reason: 0.015 ms
- Act: 38.914 ms
- Observe: 0.014 ms

These values represent one execution, not benchmark averages.

## 4. Agent Memory

The AgentMemory class implements three memory components.

### 4.1 Conversation Buffer

Stores recent customer and assistant messages with a maximum
150-token window.

### 4.2 Key-Fact Memory

Stores structured information such as:
- Order ID
- Last detected intent
- Other useful customer-support facts

### 4.3 Vector Memory

Uses the all-MiniLM-L6-v2 sentence-transformer model to generate
384-dimensional embeddings.

Cosine similarity is used to retrieve relevant previous interactions.

## 5. Memory Integration Evaluation

A 12-turn customer session was executed.

Actual results:

| Evaluation | Result |
|---|---:|
| Customer turns | 12 |
| Successful execution traces | 12 |
| Vector memories stored | 12 |
| Conversation messages retained | 6 |
| Conversation token count | 150 |
| Maximum token window | 150 |

The agent successfully reused remembered order IDs in follow-up requests.

It also switched to a newly supplied order ID during the conversation.

## 6. Agent Scenario Testing

Eight customer-support scenarios were tested.

| Test | Scenario | Result |
|---|---|---|
| 1 | Valid order details | PASS |
| 2 | Invalid order ID | PASS |
| 3 | Delay compensation | PASS |
| 4 | Missing order ID | PASS |
| 5 | Refund-risk prediction | PASS |
| 6 | UPI refund policy | PASS |
| 7 | Wrong food item policy | PASS |
| 8 | Memory-based follow-up | PASS |

Total scenarios: 8

Passed: 8

Failed: 0

Pass percentage: 100%

This result applies to the eight predefined test scenarios only.

## 7. Error Handling and Validation

The agent handles:
- Empty or invalid customer messages
- Missing order IDs
- Unknown order IDs
- Tool execution failures
- Policy-related customer questions

The agent requests an order ID when an order-specific operation
cannot proceed without one.

## 8. Responsible AI Considerations

Refund-risk predictions are treated as decision-support signals.

The prediction is not an automatic refund approval or rejection.

Human review is recommended where appropriate.

The agent uses synthetic project data and predefined support policies.
It should not be represented as an officially deployed Swiggy system.

## 9. Limitations

1. Intent detection uses rule-based keyword matching.
2. The agent is deterministic rather than a fully autonomous LLM agent.
3. Memory persists within the active Python session and is not
   automatically saved across application restarts.
4. Vector similarity can retrieve partially relevant memories.
5. The conversation buffer removes older messages when its token
   limit is reached.
6. Eight scenario tests do not establish general real-world accuracy.
7. Policy responses depend on the supplied synthetic policy document.

## 10. Future Improvements

- Add more robust intent classification.
- Introduce persistent database-backed conversation memory.
- Improve entity extraction and conversational context resolution.
- Add more diverse and adversarial test scenarios.
- Introduce authentication and access controls.
- Monitor tool failures, latency and prediction quality.

## 11. Conclusion

The agent successfully integrates four customer-support tools
with a structured Perceive-Reason-Act-Observe workflow.

Structured execution logging, conversation memory, key-fact storage,
semantic memory retrieval and follow-up order-ID reuse were implemented.

The 12-turn integration test achieved 12 successful execution traces,
and the eight predefined scenario tests achieved an observed
pass rate of 100%.

The component demonstrates a practical deterministic AI customer-care
agent architecture using Python, machine learning and semantic retrieval.
