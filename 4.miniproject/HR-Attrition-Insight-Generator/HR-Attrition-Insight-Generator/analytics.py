from __future__ import annotations

from typing import Any
import pandas as pd

REQUIRED_COLUMNS = [
    "emp_id", "department", "years_at_company", "monthly_income",
    "overtime", "job_satisfaction", "attrition",
]
VALID_YES_NO = {"yes", "no"}


def validate_and_clean_data(raw: pd.DataFrame) -> tuple[pd.DataFrame | None, list[str]]:
    """Validate required columns and clean a copy of the uploaded data."""
    errors: list[str] = []
    missing = [col for col in REQUIRED_COLUMNS if col not in raw.columns]
    if missing:
        return None, [f"Missing required column(s): {', '.join(missing)}"]

    data = raw[REQUIRED_COLUMNS].copy()
    if data.empty:
        return None, ["The uploaded CSV contains no employee rows."]

    # Normalize text fields
    for col in ["emp_id", "department", "overtime", "attrition"]:
        data[col] = data[col].astype("string").str.strip()

    if data["emp_id"].isna().any() or (data["emp_id"] == "").any():
        errors.append("emp_id contains blank values.")
    if data["emp_id"].duplicated().any():
        errors.append("emp_id must contain unique values.")
    if data["department"].isna().any() or (data["department"] == "").any():
        errors.append("department contains blank values.")

    for col in ["years_at_company", "monthly_income", "job_satisfaction"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
        if data[col].isna().any():
            errors.append(f"{col} must contain valid numeric values.")

    if not data["overtime"].str.lower().isin(VALID_YES_NO).all():
        errors.append("overtime must contain only Yes or No.")
    if not data["attrition"].str.lower().isin(VALID_YES_NO).all():
        errors.append("attrition must contain only Yes or No.")

    if data["job_satisfaction"].notna().any():
        if not data["job_satisfaction"].dropna().isin([1, 2, 3, 4]).all():
            errors.append("job_satisfaction must use scores 1, 2, 3, or 4.")
    if data["years_at_company"].notna().any() and (data["years_at_company"].dropna() < 0).any():
        errors.append("years_at_company cannot be negative.")
    if data["monthly_income"].notna().any() and (data["monthly_income"].dropna() < 0).any():
        errors.append("monthly_income cannot be negative.")

    if errors:
        return None, errors

    data["overtime"] = data["overtime"].str.title()
    data["attrition"] = data["attrition"].str.title()
    data["job_satisfaction"] = data["job_satisfaction"].astype(int)
    data["years_at_company"] = data["years_at_company"].astype(int)
    data["monthly_income"] = data["monthly_income"].astype(float)
    return data, []


def summarize_group(data: pd.DataFrame, dimension: str) -> pd.DataFrame:
    """Return counts and attrition rate for each group in one dimension."""
    result = (
        data.groupby(dimension, dropna=False)
        .agg(
            employee_count=("emp_id", "count"),
            attrition_count=("attrition", lambda x: (x == "Yes").sum()),
        )
        .reset_index()
    )
    result["attrition_rate"] = (
        result["attrition_count"] / result["employee_count"] * 100
    ).round(1)
    result = result.rename(columns={dimension: "segment"})
    result.insert(0, "metric", dimension)
    return result[["metric", "segment", "employee_count", "attrition_count", "attrition_rate"]]


def compute_aggregates(data: pd.DataFrame) -> dict[str, Any]:
    """Compute every statistic locally with pandas before any AI call."""
    overall_count = int(len(data))
    overall_attrition = int((data["attrition"] == "Yes").sum())
    overall_rate = round(overall_attrition / overall_count * 100, 1) if overall_count else 0.0

    by_department = summarize_group(data, "department").sort_values(
        "attrition_rate", ascending=False
    )
    by_overtime = summarize_group(data, "overtime").sort_values(
        "attrition_rate", ascending=False
    )
    by_satisfaction = summarize_group(data, "job_satisfaction").sort_values(
        "attrition_rate", ascending=False
    )
    by_satisfaction["segment"] = by_satisfaction["segment"].astype(str)

    aggregate_table = pd.concat(
        [by_department, by_overtime, by_satisfaction], ignore_index=True
    )
    return {
        "overall": {
            "employee_count": overall_count,
            "attrition_count": overall_attrition,
            "attrition_rate": overall_rate,
        },
        "by_department": by_department,
        "by_overtime": by_overtime,
        "by_satisfaction": by_satisfaction,
        "aggregate_table": aggregate_table,
    }


def build_ai_payload(summary: dict[str, Any]) -> dict[str, Any]:
    """Build an aggregate-only payload. No employee-level rows or identifiers."""
    return {
        "overall": summary["overall"],
        "computed_aggregate_table": summary["aggregate_table"].to_dict(orient="records"),
    }


def validate_ai_result(result: dict[str, Any], aggregate_table: pd.DataFrame) -> tuple[bool, str]:
    """Ensure every AI risk factor points to a real computed aggregate row."""
    if not isinstance(result, dict):
        return False, "AI response is not a JSON object."
    risks = result.get("risk_factors")
    actions = result.get("retention_actions")
    briefing = result.get("briefing")
    if not isinstance(briefing, str) or not briefing.strip():
        return False, "The AI response did not include a leadership briefing."
    if len(briefing.split()) > 200:
        return False, "The AI briefing exceeded the 200-word limit."
    if not isinstance(risks, list) or len(risks) != 3:
        return False, "The AI response must contain exactly 3 risk factors."
    if not isinstance(actions, list) or len(actions) != 3:
        return False, "The AI response must contain exactly 3 retention actions."

    valid_rows = set()
    for row in aggregate_table.to_dict(orient="records"):
        valid_rows.add((
            str(row["metric"]), str(row["segment"]),
            int(row["employee_count"]), int(row["attrition_count"]),
            float(row["attrition_rate"])
        ))

    for risk in risks:
        if not isinstance(risk, dict):
            return False, "A risk factor has an invalid format."
        required = {"metric", "segment", "employee_count", "attrition_count", "attrition_rate", "reason"}
        if not required.issubset(risk):
            return False, "A risk factor is missing its evidence fields."
        try:
            key = (
                str(risk["metric"]), str(risk["segment"]),
                int(risk["employee_count"]), int(risk["attrition_count"]),
                float(risk["attrition_rate"])
            )
        except (TypeError, ValueError):
            return False, "A risk factor contains invalid evidence values."
        if key not in valid_rows:
            return False, "A risk factor cites a figure that is not in the computed table."
        if not isinstance(risk["reason"], str) or not risk["reason"].strip():
            return False, "A risk factor needs a short explanation."
    for action in actions:
        if not isinstance(action, dict) or not all(
            key in action for key in ("action", "target_group", "reason")
        ):
            return False, "Each retention action must include action, target_group, and reason."
    return True, "AI output passed evidence checks."


