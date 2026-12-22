
"""
Swiggy Care Copilot - Customer Care Agent

Implements a deterministic agent workflow:
Perceive -> Reason -> Act -> Observe
"""

import re
import uuid
import time
from datetime import datetime, timezone

from src.tools import (
    get_order_details,
    calculate_delay_compensation,
    predict_refund_risk,
    search_policy
)


# --------------------------------------------------
# 1. PERCEIVE: Understand the customer message
# --------------------------------------------------

def perceive(message):
    """Identify customer intent and extract order ID."""

    if not isinstance(message, str) or not message.strip():
        return {
            "intent": "invalid",
            "order_id": None,
            "message": "Please enter a valid customer query."
        }

    text = message.lower().strip()

    order_match = re.search(
        r"\bORD\d{6}\b",
        message,
        re.IGNORECASE
    )

    order_id = order_match.group(0).upper() if order_match else None

    if any(word in text for word in [
        "compensation", "compensate", "late delivery",
        "delivery delay", "delayed delivery", "delay credit"
    ]):
        intent = "delay_compensation"

    elif any(word in text for word in [
        "refund risk", "refund probability",
        "risk of refund", "refund prediction"
    ]):
        intent = "refund_risk"

    elif any(word in text for word in [
        "order details", "order status", "show my order",
        "order information", "details of my order"
    ]):
        intent = "order_details"

    else:
        intent = "policy_search"

    return {
        "intent": intent,
        "order_id": order_id,
        "original_message": message
    }


# --------------------------------------------------
# 2. REASON: Select the appropriate tool
# --------------------------------------------------

def reason(perception):
    """Decide which customer-care tool should be used."""

    intent = perception["intent"]

    if intent == "invalid":
        return "no_tool"

    if intent in [
        "delay_compensation",
        "refund_risk",
        "order_details"
    ]:
        if not perception.get("order_id"):
            return "request_order_id"

    tool_mapping = {
        "delay_compensation": "calculate_delay_compensation",
        "refund_risk": "predict_refund_risk",
        "order_details": "get_order_details",
        "policy_search": "search_policy"
    }

    return tool_mapping.get(intent, "search_policy")


# --------------------------------------------------
# 3. ACT: Execute the selected tool
# --------------------------------------------------

def act(tool_name, perception):

    """Execute the selected tool."""

    message = perception.get("original_message", "")
    order_id = perception.get("order_id")

    if tool_name == "no_tool":
        return {
            "success": False,
            "message": perception["message"]
        }

    if tool_name == "request_order_id":
        return {
            "success": False,
            "message": "Please provide your order ID so I can check this."
        }

    if tool_name == "get_order_details":
        return get_order_details(order_id)

    if tool_name == "calculate_delay_compensation":
        return calculate_delay_compensation(order_id)

    if tool_name == "predict_refund_risk":
        return predict_refund_risk(order_id)

    if tool_name == "search_policy":
        return search_policy(message, top_k=3)

    return {
        "success": False,
        "message": "Unable to identify the required tool."
    }


# --------------------------------------------------
# 4. OBSERVE: Interpret tool output
# --------------------------------------------------

def observe(tool_name, tool_result):

    """Convert tool results into a customer-friendly response."""

    if not isinstance(tool_result, dict):
        return "I could not process your request."

    if tool_result.get("success") is False:
        return tool_result.get(
            "message",
            "I could not complete your request."
        )

    if tool_name == "get_order_details":

        if not tool_result.get("found"):
            return tool_result.get("message", "Order not found.")

        details = tool_result.get("details", {})

        return (
            f"Your order {details.get('order_id')} was found. "
            f"Order value: Rs. {details.get('order_value_inr')}. "
            f"Delivery delay: {details.get('delay_min')} minutes."
        )

    if tool_name == "calculate_delay_compensation":

        if tool_result.get("found") is False:
            return tool_result.get("message", "Order not found.")

        amount = tool_result.get(
            "compensation_inr",
            tool_result.get("compensation", 0)
        )

        return (
            f"Your calculated delay compensation is Rs. {amount}. "
            "This is based on the configured delivery-delay policy."
        )

    if tool_name == "predict_refund_risk":

        probability = tool_result.get("refund_probability")

        if probability is None:
            probability = tool_result.get("risk_probability")

        if probability is None:
            return str(tool_result)

        return (
            f"The predicted refund risk is "
            f"{float(probability) * 100:.2f}%. "
            "This prediction is a decision-support signal, "
            "not a refund eligibility decision. "
            "Human review is recommended where appropriate."
        )

    if tool_name == "search_policy":

        results = tool_result.get("results", [])

        if not results:
            return "I could not find a relevant support policy."

        best = results[0]

        return (
            f"Relevant policy: {best['policy_id']} - {best['title']}. "
            f"Policy information: {best['chunk_text']}"
        )

    return "Your request was processed."


# --------------------------------------------------

# --------------------------------------------------
# STRUCTURED AGENT EXECUTION LOGGING
# --------------------------------------------------

def run_agent(message):
    """
    Run the agent using:
    Perceive -> Reason -> Act -> Observe.

    Records execution ID, timestamps, durations and statuses.
    """

    execution_id = str(uuid.uuid4())
    trace = []

    def add_trace(stage, started, **details):
        trace.append({
            "execution_id": execution_id,
            "stage": stage,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "duration_ms": round(
                (time.perf_counter() - started) * 1000, 3
            ),
            **details
        })

    # Stage 1: Perceive
    started = time.perf_counter()

    try:
        perception = perceive(message)

        add_trace(
            "Perceive",
            started,
            status="success",
            output=perception
        )

    except Exception as error:
        add_trace(
            "Perceive",
            started,
            status="error",
            error=str(error)
        )

        return {
            "execution_id": execution_id,
            "customer_message": message,
            "intent": "error",
            "selected_tool": None,
            "tool_result": None,
            "response": "Unable to understand the request.",
            "trace": trace
        }

    # Stage 2: Reason
    started = time.perf_counter()

    try:
        selected_tool = reason(perception)

        add_trace(
            "Reason",
            started,
            status="success",
            selected_tool=selected_tool
        )

    except Exception as error:
        add_trace(
            "Reason",
            started,
            status="error",
            error=str(error)
        )

        return {
            "execution_id": execution_id,
            "customer_message": message,
            "intent": perception.get("intent"),
            "selected_tool": None,
            "tool_result": None,
            "response": "Unable to select the required support tool.",
            "trace": trace
        }

    # Stage 3: Act
    started = time.perf_counter()

    try:
        tool_result = act(selected_tool, perception)

        tool_status = (
            "success"
            if isinstance(tool_result, dict)
            and tool_result.get("success") is not False
            and tool_result.get("found") is not False
            else "error"
        )

        add_trace(
            "Act",
            started,
            status=tool_status,
            tool=selected_tool,
            output=tool_result
        )

    except Exception as error:
        tool_result = {
            "success": False,
            "message": "The selected tool could not complete the request.",
            "error": str(error)
        }

        add_trace(
            "Act",
            started,
            status="error",
            tool=selected_tool,
            error=str(error)
        )

    # Stage 4: Observe
    started = time.perf_counter()

    try:
        response = observe(selected_tool, tool_result)

        add_trace(
            "Observe",
            started,
            status="success",
            response=response
        )

    except Exception as error:
        response = "Sorry, I could not prepare a response."

        add_trace(
            "Observe",
            started,
            status="error",
            error=str(error)
        )

    return {
        "execution_id": execution_id,
        "customer_message": message,
        "intent": perception["intent"],
        "selected_tool": selected_tool,
        "tool_result": tool_result,
        "response": response,
        "trace": trace
    }
