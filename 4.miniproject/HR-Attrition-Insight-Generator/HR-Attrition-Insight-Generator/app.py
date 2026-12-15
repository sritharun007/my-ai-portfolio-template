from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

st.set_page_config(
    page_title="HR Attrition Insight Generator",
    page_icon="📊",
    layout="wide",
)

from analytics import (
    REQUIRED_COLUMNS,
    validate_and_clean_data,
    compute_aggregates,
    build_ai_payload,
    validate_ai_result,
)


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "")
    try:
        api_key = api_key or st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        # Local development may not have a Streamlit secrets file.
        pass
    if not api_key:
        raise RuntimeError(
            "Groq API key not found. Add GROQ_API_KEY to .env or Streamlit app secrets."
        )
    return Groq(api_key=api_key)


def generate_insights(payload: dict[str, Any]) -> dict[str, Any]:
    prompt_path = Path(__file__).parent / "prompts" / "leadership_briefing.txt"
    system_prompt = prompt_path.read_text(encoding="utf-8")
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    client = get_groq_client()
    completion = client.chat.completions.create(
        model=model,
        temperature=0.2,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": json.dumps(payload, ensure_ascii=False),
            },
        ],
    )
    content = completion.choices[0].message.content or ""
    return json.loads(content)


def make_fallback_result(summary: dict[str, Any]) -> dict[str, Any]:
    """Deterministic evidence-based fallback when the API is unavailable/invalid."""
    table = summary["aggregate_table"].sort_values(
        ["attrition_rate", "attrition_count"], ascending=[False, False]
    )
    top = table.head(3)
    risks = []
    for row in top.to_dict(orient="records"):
        metric = row["metric"]
        segment = row["segment"]
        label = {
            "department": "department",
            "overtime": "overtime group",
            "job_satisfaction": "job satisfaction score",
        }.get(metric, metric)
        risks.append({
            "metric": str(metric),
            "segment": str(segment),
            "employee_count": int(row["employee_count"]),
            "attrition_count": int(row["attrition_count"]),
            "attrition_rate": float(row["attrition_rate"]),
            "reason": f"This group has a measured attrition rate of {row['attrition_rate']}% in the uploaded data. This is an association, not proof of cause.",
        })
    overall = summary["overall"]
    briefing = (
        f"The dataset contains {overall['employee_count']} employees, with "
        f"{overall['attrition_count']} departures and an overall attrition rate "
        f"of {overall['attrition_rate']}%. The highest measured group rates in "
        "the computed table should be reviewed first. These patterns are "
        "correlations and do not establish why employees leave. HR should "
        "validate the patterns with confidential employee feedback and monitor "
        "changes after targeted retention actions."
    )
    actions = [
        {
            "action": "Run structured stay interviews and review workload, manager support, and career development.",
            "target_group": "Groups with the highest measured attrition rates",
            "reason": "Collect direct feedback before deciding on interventions."
        },
        {
            "action": "Review overtime distribution and staffing capacity; pilot workload adjustments where needed.",
            "target_group": "Employees in the overtime category with the higher measured attrition rate",
            "reason": "Check whether workload patterns align with employee feedback."
        },
        {
            "action": "Create a short employee listening and career-support plan, then track attrition monthly.",
            "target_group": "Employees in lower job-satisfaction score groups",
            "reason": "Use feedback and follow-up measures to assess whether support is helping."
        },
    ]
    return {"briefing": briefing, "risk_factors": risks, "retention_actions": actions}


def render_download(text: str) -> None:
    st.download_button(
        "⬇️ Download leadership briefing (.txt)",
        data=text,
        file_name="hr_attrition_leadership_briefing.txt",
        mime="text/plain",
        use_container_width=False,
    )


st.title("📊 HR Attrition Insight Generator")
st.caption("Turn employee attrition data into evidence-backed insights for HR leadership.")

with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload employee_attrition.csv", type=["csv"])
    st.caption("Required columns: " + ", ".join(REQUIRED_COLUMNS))
    st.divider()
    st.caption("Privacy rule: only aggregated statistics are sent to Groq. Individual employee rows and IDs are never sent.")

if uploaded is not None:
    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read the CSV file: {exc}")
        st.stop()
else:
    sample_path = Path(__file__).parent / "data" / "employee_attrition.csv"
    raw_df = pd.read_csv(sample_path) if sample_path.exists() else pd.DataFrame()

if raw_df.empty:
    st.info("Upload a CSV file to begin, or add the supplied sample CSV to the data folder.")
    st.stop()

clean_df, validation_errors = validate_and_clean_data(raw_df)
if validation_errors:
    st.error("The dataset could not be processed:")
    for error in validation_errors:
        st.write(f"• {error}")
    st.stop()

if len(clean_df) < 150:
    st.warning(f"The assignment requires at least 150 rows. Your dataset has {len(clean_df)} rows.")
    st.stop()

summary = compute_aggregates(clean_df)
overall = summary["overall"]

st.subheader("Dataset preview")
st.dataframe(clean_df.head(10), use_container_width=True, hide_index=True)

m1, m2, m3 = st.columns(3)
m1.metric("Employees analysed", f"{overall['employee_count']:,}")
m2.metric("Employees left", f"{overall['attrition_count']:,}")
m3.metric("Overall attrition rate", f"{overall['attrition_rate']}%")

st.subheader("Attrition dashboard")
left, right = st.columns(2)
with left:
    st.markdown("**Attrition rate by department**")
    dept_chart = px.bar(
        summary["by_department"], x="segment", y="attrition_rate",
        labels={"segment": "Department", "attrition_rate": "Attrition rate (%)"},
        text="attrition_rate",
    )
    dept_chart.update_layout(yaxis_range=[0, 100], xaxis_title=None)
    st.plotly_chart(dept_chart, use_container_width=True)
with right:
    st.markdown("**Attrition by overtime**")
    overtime_chart = px.bar(
        summary["by_overtime"], x="segment", y="attrition_rate",
        labels={"segment": "Overtime", "attrition_rate": "Attrition rate (%)"},
        text="attrition_rate",
    )
    overtime_chart.update_layout(yaxis_range=[0, 100], xaxis_title=None)
    st.plotly_chart(overtime_chart, use_container_width=True)

st.markdown("**Attrition rate by job satisfaction**")
satisfaction_chart = px.bar(
    summary["by_satisfaction"], x="segment", y="attrition_rate",
    labels={"segment": "Job satisfaction score (1–4)", "attrition_rate": "Attrition rate (%)"},
    text="attrition_rate",
)
satisfaction_chart.update_layout(yaxis_range=[0, 100], xaxis_title=None)
st.plotly_chart(satisfaction_chart, use_container_width=True)

with st.expander("View computed aggregate table"):
    st.dataframe(summary["aggregate_table"], use_container_width=True, hide_index=True)

st.divider()
st.subheader("AI leadership insights")
st.write("The AI receives only the overall totals and aggregated group statistics shown above.")

if st.button("✨ Generate AI insights", type="primary"):
    with st.spinner("Generating evidence-backed insights with Groq..."):
        try:
            payload = build_ai_payload(summary)
            result = generate_insights(payload)
            valid, message = validate_ai_result(result, summary["aggregate_table"])
            if not valid:
                st.warning(f"AI output failed validation: {message} Showing a safe computed-data fallback.")
                result = make_fallback_result(summary)
            st.session_state["insight_result"] = result
            st.session_state["insight_source"] = "Groq AI" if valid else "Fallback"
        except Exception as exc:
            st.warning(f"Could not generate AI insights: {exc}")
            st.info("Showing a deterministic briefing based on the computed aggregate table instead.")
            st.session_state["insight_result"] = make_fallback_result(summary)
            st.session_state["insight_source"] = "Fallback"

if "insight_result" in st.session_state:
    result = st.session_state["insight_result"]
    st.caption(f"Insight source: {st.session_state.get('insight_source', 'Unknown')}")
    st.markdown("### Leadership briefing")
    st.write(result["briefing"])
    st.markdown("### Top 3 risk factors")
    for index, risk in enumerate(result["risk_factors"], start=1):
        st.markdown(
            f"**{index}. {risk['metric'].replace('_', ' ').title()} — {risk['segment']}**"
        )
        st.write(
            f"Evidence: {risk['attrition_count']} of {risk['employee_count']} employees "
            f"left ({risk['attrition_rate']}% attrition rate)."
        )
        st.write(risk["reason"])
    st.markdown("### 3 retention actions")
    for index, action in enumerate(result["retention_actions"], start=1):
        st.markdown(f"**{index}. {action['action']}**")
        st.write(f"Target group: {action['target_group']}")
        st.write(f"Reason: {action['reason']}")

    report_lines = [
        "HR ATTRITION INSIGHT GENERATOR",
        "=" * 34,
        "",
        "LEADERSHIP BRIEFING",
        result["briefing"],
        "",
        "TOP 3 RISK FACTORS",
    ]
    for i, risk in enumerate(result["risk_factors"], start=1):
        report_lines.append(
            f"{i}. {risk['metric']} — {risk['segment']}: "
            f"{risk['attrition_count']}/{risk['employee_count']} employees "
            f"({risk['attrition_rate']}%). {risk['reason']}"
        )
    report_lines += ["", "RETENTION ACTIONS"]
    for i, action in enumerate(result["retention_actions"], start=1):
        report_lines.append(
            f"{i}. {action['action']} | Target: {action['target_group']} | "
            f"Reason: {action['reason']}"
        )
    report_lines += [
        "",
        "Responsible AI note: These are observed associations, not proof of causation. "
        "Do not infer causes from personal attributes. Validate with appropriate employee feedback."
    ]
    render_download("\n".join(report_lines))

st.caption("Responsible AI: correlation does not prove causation. Do not use age, gender, marital status, or other personal attributes to infer attrition causes.")
