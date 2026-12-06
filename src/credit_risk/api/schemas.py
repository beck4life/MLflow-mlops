"""Pydantic request/response schemas for the Credit Risk API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LoanApplication(BaseModel):
    """Input payload representing a retail banking loan application."""

    age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    annual_income: float = Field(..., gt=0, description="Gross annual income in USD")
    credit_score: int = Field(..., ge=300, le=850, description="Credit bureau score (300-850)")
    employment_years: int = Field(..., ge=0, le=60, description="Years in current employment")
    existing_debt: float = Field(..., ge=0, description="Current total debt in USD")
    loan_amount: float = Field(..., gt=0, description="Requested loan amount in USD")
    loan_term_months: int = Field(..., ge=6, le=120, description="Loan term in months")
    interest_rate: float = Field(..., gt=0, le=50, description="Annual interest rate (%)")
    num_previous_defaults: int = Field(..., ge=0, le=20, description="Count of past defaults")
    loan_purpose: Literal[
        "debt_consolidation",
        "home_improvement",
        "auto",
        "business",
        "personal",
    ]
    home_ownership: Literal["RENT", "MORTGAGE", "OWN"]

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 35,
                "annual_income": 65000.0,
                "credit_score": 710,
                "employment_years": 6,
                "existing_debt": 12000.0,
                "loan_amount": 18000.0,
                "loan_term_months": 36,
                "interest_rate": 10.5,
                "num_previous_defaults": 0,
                "loan_purpose": "debt_consolidation",
                "home_ownership": "MORTGAGE",
            }
        }
    }


class PredictionResponse(BaseModel):
    """Structured credit risk decision returned by /predict."""

    default_probability: float = Field(..., ge=0.0, le=1.0)
    risk_band: Literal["LOW", "MEDIUM", "HIGH"]
    recommended_decision: Literal["APPROVE", "MANUAL_REVIEW", "REJECT"]
    model_version: str
    latency_ms: float
