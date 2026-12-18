import pytest
from fastapi.testclient import TestClient

SAMPLE = {
    "checking_status": "A11",
    "credit_history": "A34",
    "purpose": "A43",
    "savings_status": "A65",
    "employment_since": "A75",
    "personal_status": "A93",
    "other_parties": "A101",
    "property": "A121",
    "other_payment_plans": "A143",
    "housing": "A152",
    "job": "A173",
    "telephone": "A192",
    "foreign_worker": "A201",
    "duration_months": 6,
    "credit_amount": 1169.0,
    "installment_rate": 4,
    "residence_since": 4,
    "age_years": 67,
    "existing_credits": 2,
    "num_dependents": 1,
}


@pytest.fixture()
def client(tmp_path):
    from src import app as service

    service.configure(db_path=str(tmp_path / "monitor.db"))
    return TestClient(service.app)


@pytest.fixture()
def sample():
    return dict(SAMPLE)
