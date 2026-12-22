"""Part F Step 1: local FastAPI service for the Swiggy Care Copilot.

Endpoints:
    GET  /health         -> JSON status and the model version in use.
    POST /predict-risk   -> refund-risk probability, threshold and flag for one
                            cleaned order (Part B champion model v2).
    POST /triage         -> ticket category and confidence (Part C classifier).
    POST /ask            -> agent answer and trace (Part E), with one Memory
                            object kept per session_id.

Start the server from the repository root:
    uvicorn app:app --host 127.0.0.1 --port 8000

Interactive docs: http://127.0.0.1:8000/docs

Invalid input is rejected with a JSON error response (HTTP 422), never a crash.
"""
from __future__ import annotations

import threading
from datetime import datetime
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import MODEL_PATHS, RISK_THRESHOLD, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
TICKET_MODEL_VERSION = "ticket_mlp_v1"

app = FastAPI(
    title="Swiggy Care Copilot API",
    description=(
        "Local, offline API for refund-risk scoring (Part B), ticket triage "
        "(Part C) and the care agent (Part E)."
    ),
    version="1.0.0",
)

# One Memory object per session_id for POST /ask.
_SESSIONS: dict[str, Memory] = {}
_SESSIONS_LOCK = threading.Lock()


# ------------------------------------------------------------------ schemas
class HealthResponse(BaseModel):
    status: str
    model_version: str
    model_file: str
    model_loaded: bool
    ticket_model_version: str
    risk_threshold: float


class OrderInput(BaseModel):
    """The cleaned-order fields that predict_one needs, including customer_id."""

    model_config = ConfigDict(extra="ignore")

    order_id: str = Field(..., pattern=r"^ORD\d{6}$")
    customer_id: str = Field(..., pattern=r"^C\d{4}$")
    order_date: str = Field(..., description="Order date in DD-MM-YYYY form")
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=2)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "North Indian",
        "South Indian",
        "Biryani",
        "Fast Food",
        "Desserts",
        "Chinese",
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1, le=100)
    order_value_inr: float = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0, le=100)
    promised_eta_min: int = Field(..., ge=1, le=600)
    actual_delivery_min: int = Field(..., ge=0, le=1440)
    restaurant_rating: float = Field(..., ge=0, le=5)
    customer_age: float = Field(..., ge=13, le=120)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., ge=0)
    is_high_value_order: bool

    @field_validator("order_date")
    @classmethod
    def check_order_date(cls, value: str) -> str:
        try:
            datetime.strptime(value, "%d-%m-%Y")
        except ValueError as exc:
            raise ValueError("order_date must be a real date in DD-MM-YYYY form") from exc
        return value


class RiskResponse(BaseModel):
    order_id: str
    risk_probability: float
    risk_threshold: float
    risk_flag: bool
    model_version: str


class TriageRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be blank")
        return value


class TriageResponse(BaseModel):
    category: str
    confidence: float
    model_version: str


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str = Field(..., min_length=1, max_length=100)

    @field_validator("session_id")
    @classmethod
    def session_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("session_id must not be blank")
        return value


class AskResponse(BaseModel):
    session_id: str
    answer: str
    trace: list[dict]
    tools_called: list[str]
    plan: dict
    refused: bool


# ---------------------------------------------------------- error handling
def _validation_details(exc: RequestValidationError) -> list[dict]:
    details = []
    for err in exc.errors():
        details.append(
            {
                "loc": list(err.get("loc", [])),
                "msg": err.get("msg", ""),
                "type": err.get("type", ""),
            }
        )
    return details


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a clear JSON error for an invalid request payload (HTTP 422)."""
    return JSONResponse(
        status_code=422,
        content={"error": "Invalid request", "detail": _validation_details(exc)},
    )


# ---------------------------------------------------------------- endpoints
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report service status and the model version in use."""
    model_path = MODEL_PATHS[MODEL_VERSION]
    return HealthResponse(
        status="ok",
        model_version=MODEL_VERSION,
        model_file=str(model_path),
        model_loaded=model_path.exists(),
        ticket_model_version=TICKET_MODEL_VERSION,
        risk_threshold=float(RISK_THRESHOLD),
    )


@app.post("/predict-risk", response_model=RiskResponse)
def predict_risk(order: OrderInput) -> RiskResponse:
    """Score one cleaned order with the Part B champion model v2."""
    order_dict = order.model_dump()
    try:
        probability = predict_one(order_dict)
    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={"error": "Invalid order", "detail": str(exc)},
        )
    return RiskResponse(
        order_id=order.order_id,
        risk_probability=float(probability),
        risk_threshold=float(RISK_THRESHOLD),
        risk_flag=bool(probability >= RISK_THRESHOLD),
        model_version=MODEL_VERSION,
    )


@app.post("/triage", response_model=TriageResponse)
def triage(payload: TriageRequest) -> TriageResponse:
    """Classify one ticket with the Part C embeddings + MLP classifier."""
    try:
        category, confidence = classify_ticket(payload.text)
    except ValueError as exc:
        return JSONResponse(
            status_code=422,
            content={"error": "Invalid ticket text", "detail": str(exc)},
        )
    return TriageResponse(
        category=category,
        confidence=float(confidence),
        model_version=TICKET_MODEL_VERSION,
    )


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Run one care-agent turn and keep one Memory object per session_id."""
    with _SESSIONS_LOCK:
        session = _SESSIONS.setdefault(payload.session_id, Memory())
        result = run_agent(payload.message, session)
    return AskResponse(
        session_id=payload.session_id,
        answer=result["answer"],
        trace=result["trace"],
        tools_called=result["tools_called"],
        plan=result["plan"],
        refused=result["refused"],
    )
