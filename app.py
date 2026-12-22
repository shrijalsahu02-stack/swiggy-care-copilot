
import os
import json
import time
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.tools import predict_refund_risk
from src.agent import run_agent
from src.classify_ticket import TicketClassifier


# --------------------------------------------------
# 1. INITIALIZE FASTAPI
# --------------------------------------------------

app = FastAPI(
    title="Swiggy Care Copilot API",
    description=(
        "AI-powered customer support API for refund risk, "
        "ticket classification and policy-based assistance."
    ),
    version="1.0.0"
)


# --------------------------------------------------
# 2. LOAD TICKET CLASSIFIER ONCE
# --------------------------------------------------

ticket_classifier = TicketClassifier()


# --------------------------------------------------
# 3. API LOGGING
# --------------------------------------------------

LOG_DIR = "data/processed"
LOG_FILE = os.path.join(LOG_DIR, "api_requests.jsonl")

os.makedirs(LOG_DIR, exist_ok=True)


def record_api_call(
    endpoint,
    request_summary,
    response_summary,
    status_code,
    latency_ms
):

    log_entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoint": endpoint,
        "request": request_summary,
        "response": response_summary,
        "status_code": status_code,
        "latency_ms": round(latency_ms, 3)
    }

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(log_entry) + "\n")


# --------------------------------------------------
# 4. REQUEST SCHEMAS
# --------------------------------------------------

class RefundRiskRequest(BaseModel):
    order_id: str = Field(
        ...,
        min_length=1,
        description="Customer order ID"
    )


class TriageRequest(BaseModel):
    ticket_text: str = Field(
        ...,
        min_length=1,
        description="Customer support complaint"
    )


class AskRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        description="Customer question or request"
    )


# --------------------------------------------------
# 5. HEALTH ENDPOINT
# --------------------------------------------------

@app.get("/health")
def health_check():

    start = time.perf_counter()

    response = {
        "status": "healthy",
        "service": "Swiggy Care Copilot",
        "version": "1.0.0",
        "components": {
            "refund_risk_model": "available",
            "ticket_classifier": "available",
            "agent": "available"
        }
    }

    latency = (time.perf_counter() - start) * 1000

    record_api_call(
        "/health",
        {},
        response,
        200,
        latency
    )

    return response


# --------------------------------------------------
# 6. REFUND RISK ENDPOINT
# --------------------------------------------------

@app.post("/predict-risk")
def predict_risk(request: RefundRiskRequest):

    start = time.perf_counter()

    result = predict_refund_risk(request.order_id)

    latency = (time.perf_counter() - start) * 1000

    if not result.get("success", False):

        record_api_call(
            "/predict-risk",
            {"order_id": request.order_id},
            result,
            404,
            latency
        )

        raise HTTPException(
            status_code=404,
            detail=result.get("message", "Order not found.")
        )

    record_api_call(
        "/predict-risk",
        {"order_id": request.order_id},
        result,
        200,
        latency
    )

    return result


# --------------------------------------------------
# 7. TICKET TRIAGE ENDPOINT
# --------------------------------------------------

@app.post("/triage")
def triage_ticket(request: TriageRequest):

    start = time.perf_counter()

    try:

        result = ticket_classifier.classify_ticket(
            request.ticket_text
        )

        latency = (time.perf_counter() - start) * 1000

        record_api_call(
            "/triage",
            {"ticket_text": request.ticket_text},
            result,
            200,
            latency
        )

        return result

    except ValueError as error:

        latency = (time.perf_counter() - start) * 1000

        record_api_call(
            "/triage",
            {"ticket_text": request.ticket_text},
            {"error": str(error)},
            422,
            latency
        )

        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


# --------------------------------------------------
# 8. CUSTOMER SUPPORT AGENT ENDPOINT
# --------------------------------------------------

@app.post("/ask")
def ask_agent(request: AskRequest):

    start = time.perf_counter()

    try:

        result = run_agent(request.message)

        latency = (time.perf_counter() - start) * 1000

        record_api_call(
            "/ask",
            {"message": request.message},
            result,
            200,
            latency
        )

        return result

    except Exception as error:

        latency = (time.perf_counter() - start) * 1000

        record_api_call(
            "/ask",
            {"message": request.message},
            {"error": str(error)},
            500,
            latency
        )

        raise HTTPException(
            status_code=500,
            detail="Agent execution failed."
        )
