import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from analytics import (
    REQUIRED_COLUMNS,
    validate_and_clean_data,
    compute_aggregates,
    build_ai_payload,
    validate_ai_result,
)


def sample_data():
    return pd.DataFrame({
        "emp_id": [f"E{i}" for i in range(1, 7)],
        "department": ["Sales", "Sales", "IT", "IT", "HR", "HR"],
        "years_at_company": [1, 2, 3, 4, 5, 6],
        "monthly_income": [30000, 32000, 50000, 52000, 40000, 41000],
        "overtime": ["Yes", "Yes", "No", "No", "No", "Yes"],
        "job_satisfaction": [1, 2, 3, 4, 2, 1],
        "attrition": ["Yes", "No", "No", "No", "Yes", "Yes"],
    })


def test_valid_dataset():
    cleaned, errors = validate_and_clean_data(sample_data())
    assert errors == []
    assert cleaned is not None
    assert len(cleaned) == 6


def test_missing_column_is_rejected():
    data = sample_data().drop(columns=["department"])
    cleaned, errors = validate_and_clean_data(data)
    assert cleaned is None
    assert "department" in errors[0]


def test_invalid_satisfaction_is_rejected():
    data = sample_data()
    data.loc[0, "job_satisfaction"] = 5
    cleaned, errors = validate_and_clean_data(data)
    assert cleaned is None
    assert any("job_satisfaction" in error for error in errors)


def test_duplicate_employee_id_is_rejected():
    data = sample_data()
    data.loc[1, "emp_id"] = data.loc[0, "emp_id"]
    cleaned, errors = validate_and_clean_data(data)
    assert cleaned is None
    assert any("unique" in error for error in errors)


def test_aggregate_rate_is_computed():
    cleaned, errors = validate_and_clean_data(sample_data())
    assert not errors
    summary = compute_aggregates(cleaned)
    assert summary["overall"]["employee_count"] == 6
    assert summary["overall"]["attrition_count"] == 3
    assert summary["overall"]["attrition_rate"] == 50.0


def test_ai_payload_contains_aggregates_not_employee_rows():
    cleaned, _ = validate_and_clean_data(sample_data())
    payload = build_ai_payload(compute_aggregates(cleaned))
    serialized = str(payload)
    assert "computed_aggregate_table" in payload
    assert "emp_id" not in serialized
    assert "E1" not in serialized


def test_ai_evidence_must_match_computed_table():
    cleaned, _ = validate_and_clean_data(sample_data())
    summary = compute_aggregates(cleaned)
    row = summary["aggregate_table"].iloc[0]
    result = {
        "briefing": "The aggregate results show patterns HR should review.",
        "risk_factors": [{
            "metric": str(row["metric"]),
            "segment": str(row["segment"]),
            "employee_count": int(row["employee_count"]),
            "attrition_count": int(row["attrition_count"]),
            "attrition_rate": float(row["attrition_rate"]),
            "reason": "This group warrants further review."
        }] * 3,
        "retention_actions": [
            {"action": "Conduct stay interviews.", "target_group": "Relevant groups", "reason": "Gather feedback."}
        ] * 3,
    }
    valid, _ = validate_ai_result(result, summary["aggregate_table"])
    assert valid

    result["risk_factors"][0]["attrition_rate"] = 99.9
    valid, _ = validate_ai_result(result, summary["aggregate_table"])
    assert not valid
