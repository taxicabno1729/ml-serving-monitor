"""Request schema and feature specification for the credit-risk model.

Values are the UCI German Credit category codes (A11, A34, ...). The Pydantic
model enforces the categories, types and bounds at the API boundary, so the
model never sees an unseen category or a negative amount.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

NUMERIC_FEATURES = [
    "duration_months",
    "credit_amount",
    "installment_rate",
    "residence_since",
    "age_years",
    "existing_credits",
    "num_dependents",
]

CATEGORICAL_FEATURES = [
    "checking_status",
    "credit_history",
    "purpose",
    "savings_status",
    "employment_since",
    "personal_status",
    "other_parties",
    "property",
    "other_payment_plans",
    "housing",
    "job",
    "telephone",
    "foreign_worker",
]

FEATURE_ORDER = CATEGORICAL_FEATURES + NUMERIC_FEATURES


class CreditApplication(BaseModel):
    """One credit application (raw UCI German Credit fields)."""

    model_config = ConfigDict(extra="forbid")

    checking_status: Literal["A11", "A12", "A13", "A14"]
    credit_history: Literal["A30", "A31", "A32", "A33", "A34"]
    purpose: Literal["A40", "A41", "A42", "A43", "A44", "A45", "A46", "A48", "A49", "A410"]
    savings_status: Literal["A61", "A62", "A63", "A64", "A65"]
    employment_since: Literal["A71", "A72", "A73", "A74", "A75"]
    personal_status: Literal["A91", "A92", "A93", "A94"]
    other_parties: Literal["A101", "A102", "A103"]
    property: Literal["A121", "A122", "A123", "A124"]
    other_payment_plans: Literal["A141", "A142", "A143"]
    housing: Literal["A151", "A152", "A153"]
    job: Literal["A171", "A172", "A173", "A174"]
    telephone: Literal["A191", "A192"]
    foreign_worker: Literal["A201", "A202"]

    duration_months: int = Field(gt=0, le=120)
    credit_amount: float = Field(gt=0, le=1_000_000)
    installment_rate: int = Field(ge=1, le=4)
    residence_since: int = Field(ge=1, le=4)
    age_years: int = Field(ge=18, le=100)
    existing_credits: int = Field(ge=1, le=4)
    num_dependents: int = Field(ge=1, le=2)
