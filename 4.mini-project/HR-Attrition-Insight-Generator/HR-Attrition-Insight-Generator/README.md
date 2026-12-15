# HR Attrition Insight Generator

Generative AI Mini-Project 06 (AI-06)

A Streamlit application that analyses employee attrition using pandas and generates an evidence-backed HR leadership briefing through the Groq API.

## Main files

- `app.py` — Streamlit user interface and Groq API integration
- `analytics.py` — pandas validation, aggregate calculations, and AI evidence checks
- `requirements.txt` — Python dependencies

## Features

- CSV upload, schema validation, and preview-ready data cleaning
- Minimum 150-row assignment check
- Department, overtime, and job-satisfaction attrition analysis
- Dashboard charts and a computed aggregate table
- Groq-generated leadership briefing (maximum 200 words)
- Exactly 3 evidence-backed risk factors and 3 retention actions
- Evidence validation: each AI risk factor must match a row in the computed table
- Downloadable text briefing
- Aggregate-only AI payload: individual employee rows and IDs are never sent
- Deterministic fallback if the API is unavailable or returns invalid output

## Dataset

The included `data/employee_attrition.csv` is synthetic and contains 180 rows. It is intended for development and demonstration, not real HR decisions.

Required columns:

| Column | Description |
|---|---|
| `emp_id` | Unique employee identifier |
| `department` | Department name |
| `years_at_company` | Tenure in years |
| `monthly_income` | Monthly income (INR) |
| `overtime` | Yes / No |
| `job_satisfaction` | Score 1–4 |
| `attrition` | Yes / No (whether the employee left) |

You can replace the sample with a synthetic or public dataset that uses the same column names. Do not upload confidential employee data.

## Setup (Windows)

1. Install Python 3.10 or newer.
2. Extract this project ZIP.
3. Open Command Prompt or the VS Code terminal in the project folder.
4. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Copy `.env.example` to `.env` and add your Groq API key:

   ```env
   GROQ_API_KEY=your_actual_key
   GROQ_MODEL=llama-3.3-70b-versatile
   ```

   Get an API key from the Groq Console: https://console.groq.com/keys

7. Start the app:

   ```bash
   streamlit run app.py
   ```

The app opens in your browser. It loads the sample CSV by default. You can upload another CSV from the sidebar.

## Setup (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env and add your Groq API key
streamlit run app.py
```

## Run tests

```bash
pytest -v
```

The tests cover schema validation, invalid values, duplicate IDs, pandas calculations, aggregate-only payload construction, and AI evidence validation.

## How the application works

1. Streamlit loads the supplied sample CSV or a CSV uploaded by the user.
2. Pandas validates the required columns and values.
3. Pandas computes employee counts, attrition counts, and attrition percentages for department, overtime, and job satisfaction groups.
4. The dashboard displays the computed results.
5. When the user clicks **Generate AI insights**, the app sends only the overall totals and aggregated group table to Groq.
6. The AI returns a JSON briefing, risk factors, and retention actions.
7. The app verifies that every risk factor's figures match a row in the computed table. Invalid output is rejected and replaced with a deterministic fallback.
8. The user downloads the briefing as a `.txt` file.

## Responsible AI and privacy

- The Groq prompt receives aggregated statistics only.
- Employee IDs and individual employee rows are not included in the API payload.
- The analysis does not infer causes from age, gender, marital status, or other personal attributes.
- Correlation does not prove causation. HR should validate patterns with appropriate employee feedback.
- The included dataset is synthetic. Do not upload real personal or confidential employee data.

## Streamlit Community Cloud deployment

1. Push the project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and set the main file to `app.py`.
3. Open the app's **Advanced settings / Secrets** section and add:

   ```toml
   GROQ_API_KEY = "your_actual_key"
   GROQ_MODEL = "llama-3.3-70b-versatile"
   ```

4. Deploy the app. Do not commit `.env` or a real API key to GitHub.

## Suggested repository hygiene

A `.gitignore` should exclude `.env`, `.venv/`, `__pycache__/`, `.pytest_cache/`, and other local-only files. Never commit API secrets.
