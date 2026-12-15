# Test Log

Run with: `pytest -v`

| Test input / scenario | Expected result | Status |
|---|---|---|
| Valid CSV with required columns | Dataset accepted and cleaned | Pass |
| Missing required column | Clear validation error | Pass |
| Invalid job satisfaction score (outside 1–4) | Dataset rejected | Pass |
| Duplicate employee ID | Dataset rejected | Pass |
| Six-row controlled test dataset | 3 departures / 6 employees = 50.0% | Pass |
| Aggregate payload inspection | No employee IDs or employee-level rows sent | Pass |
| AI risk factor with a figure from computed table | Evidence accepted | Pass |
| AI risk factor with invented attrition rate | Evidence rejected | Pass |
| Dataset has fewer than 150 rows in app | UI warns and stops analysis | Manual UI check |
| Groq API key missing or API unavailable | Clear message and deterministic fallback | Manual API check |

Note: Run the automated tests locally. The Groq API test requires a valid key and network access. The app has a non-AI fallback so the dashboard and report can still be demonstrated if the API is unavailable.
