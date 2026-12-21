"""FastAPI local serving application for Swiggy Care Copilot."""
from __future__ import annotations

import math
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from src.agent import run_agent
from src.data import parse_order_dates
from src.features import NOMINAL_CATEGORIES
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one, warm_up as warm_predict
from src.rag import load_section_store
from src.text import classify_ticket, get_encoder
from src.tools import _get_orders_table

_SESSIONS: dict[str, Memory] = {}


def warm_serving_assets() -> None:
    """Preload cached models, segmenter, policy store, order table, and encoder at startup."""
    warm_predict()
    _get_orders_table()
    load_section_store()
    get_encoder()
    classify_ticket("warmup order late")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Warm up serving caches once when FastAPI starts."""
    warm_serving_assets()
    yield


app = FastAPI(title="Swiggy Care Copilot", version="1.0.0", lifespan=lifespan)


def _sanitize_validation_value(value: Any) -> Any:
    """Replace non-finite floats with strings so 422 JSON responses never fail serialization."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {k: _sanitize_validation_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_validation_value(item) for item in value]
    if isinstance(value, tuple):
        return [_sanitize_validation_value(item) for item in value]
    if isinstance(value, BaseException):
        return str(value)
    return value


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    _: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return a JSON-safe 422 even when invalid payloads include NaN, Infinity, or 1e309."""
    safe_errors = _sanitize_validation_value(exc.errors())
    encoded = jsonable_encoder(
        safe_errors,
        custom_encoder={float: lambda v: v if math.isfinite(v) else str(v)},
    )
    return JSONResponse(status_code=422, content={"detail": encoded})


class OrderRiskRequest(BaseModel):
    """Cleaned-order payload for single-order refund-risk scoring."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(..., min_length=1)
    order_id: str | None = None
    order_date: str = Field(..., min_length=8)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: str = Field(..., min_length=1)
    cuisine_category: str = Field(..., min_length=1)
    membership_level: str = Field(..., min_length=1)
    payment_mode: str = Field(..., min_length=1)
    weather: str = Field(..., min_length=1)
    items_count: int = Field(..., ge=1)
    order_value_inr: float = Field(..., gt=0, allow_inf_nan=False)
    delivery_distance_km: float = Field(..., ge=0, allow_inf_nan=False)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., ge=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0, allow_inf_nan=False)
    customer_age: float = Field(..., ge=18.0, le=120.0, allow_inf_nan=False)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., gt=0, allow_inf_nan=False)
    is_high_value_order: StrictBool | int | str | None = None

    @field_validator("customer_id", "city", "city_tier", "cuisine_category", "membership_level", "payment_mode", "weather")
    @classmethod
    def _non_blank_str(cls, val: str) -> str:
        cleaned = val.strip()
        if not cleaned:
            raise ValueError("Field must be a non-blank string")
        return cleaned

    @field_validator("order_date")
    @classmethod
    def _valid_date_format(cls, val: str) -> str:
        import pandas as pd

        cleaned = val.strip()
        parse_order_dates(pd.Series([cleaned]))
        return cleaned

    @field_validator("city_tier")
    @classmethod
    def _valid_city_tier(cls, val: str) -> str:
        if val not in NOMINAL_CATEGORIES["city_tier"]:
            raise ValueError(f"Unsupported city_tier: {val!r}")
        return val

    @field_validator("cuisine_category")
    @classmethod
    def _valid_cuisine(cls, val: str) -> str:
        if val not in NOMINAL_CATEGORIES["cuisine_category"]:
            raise ValueError(f"Unsupported cuisine_category: {val!r}")
        return val

    @field_validator("payment_mode")
    @classmethod
    def _valid_payment(cls, val: str) -> str:
        if val not in NOMINAL_CATEGORIES["payment_mode"]:
            raise ValueError(f"Unsupported payment_mode: {val!r}")
        return val

    @field_validator("weather")
    @classmethod
    def _valid_weather(cls, val: str) -> str:
        if val not in NOMINAL_CATEGORIES["weather"]:
            raise ValueError(f"Unsupported weather: {val!r}")
        return val


class OrderRiskResponse(BaseModel):
    """Predicted refund-risk probability, threshold, and flag."""

    risk_probability: float
    threshold: float
    is_high_risk: bool


class TriageRequest(BaseModel):
    """Ticket routing request payload."""

    model_config = ConfigDict(extra="forbid")
    ticket_text: str = Field(..., min_length=1)

    @field_validator("ticket_text")
    @classmethod
    def _non_blank_ticket(cls, val: str) -> str:
        if not val.strip():
            raise ValueError("ticket_text must not be blank")
        return val


class TriageResponse(BaseModel):
    """Ticket routing classification result."""

    category: str
    confidence: float


class AskRequest(BaseModel):
    """Care agent chat request payload."""

    model_config = ConfigDict(extra="forbid")
    message: str
    session_id: str = Field(..., min_length=1)

    @field_validator("session_id")
    @classmethod
    def _non_blank_session(cls, val: str) -> str:
        cleaned = val.strip()
        if not cleaned:
            raise ValueError("session_id must not be blank")
        return cleaned


class AskResponse(BaseModel):
    """Care agent answer and tool-call trace."""

    session_id: str
    answer: str
    trace: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status and the active refund-risk model version."""
    return {"status": "ok", "model_version": "v2"}


@app.post("/predict-risk", response_model=OrderRiskResponse)
def predict_risk(payload: OrderRiskRequest) -> OrderRiskResponse:
    """Score refund risk for one cleaned order using champion model_v2."""
    order_dict = payload.model_dump()
    if order_dict.get("order_id") is None:
        order_dict.pop("order_id", None)
    try:
        prob = predict_one(order_dict)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return OrderRiskResponse(
        risk_probability=prob,
        threshold=RISK_THRESHOLD,
        is_high_risk=bool(prob >= RISK_THRESHOLD),
    )


@app.post("/triage", response_model=TriageResponse)
def triage(payload: TriageRequest) -> TriageResponse:
    """Classify incoming ticket text into one of the six care categories."""
    category, confidence = classify_ticket(payload.ticket_text)
    return TriageResponse(category=category, confidence=confidence)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Run the stateful care agent for the given session_id."""
    session = _SESSIONS.setdefault(payload.session_id, Memory())
    out = run_agent(payload.message, session)
    return AskResponse(
        session_id=payload.session_id,
        answer=out["answer"],
        trace=out["trace"],
    )
