# Health Care Premium Prediction (Age-Segmented Regression)

An end-to-end machine learning regression project and Streamlit web application that predicts annual health insurance premiums based on demographic, financial, lifestyle, genetic risk, and medical history inputs.

**Live App:** [ml-project-premium-prediction-pr.streamlit.app](https://ml-project-premium-prediction-pr.streamlit.app/)

---

## Project Overview

A single regression model trained on all age groups (`premiums.xlsx`, 50,000 records) suffered from high percentage errors on younger applicants. Segmenting the dataset by age and training specialized models per segment significantly improved accuracy across both groups:

| Segment | Dataset | Model | Performance (Test Set) | Extreme Error (>10%) |
| --- | --- | --- | --- | --- |
| **Young (`Age <= 25`)** | `premiums_young_with_gr.xlsx` (20,096 rows) | `LinearRegression` | R² = `0.9887`, RMSE = `292.83` | `2.14%` (129 / 6,026) |
| **Adult (`Age > 25`)** | `premiums_adult.xlsx` (29,904 rows) | `XGBRegressor` (`RandomizedSearchCV` tuned) | CV R² = `0.9971` (XGB test R² = `0.9980`, RMSE = `310.51`) | `0.32%` (29 / 8,947) |

---

## Key Features & Engineering

- **Age-Based Model Routing:** Automatically routes predictions to `model_young` + `scaler_young` for `Age <= 25` and `model_adult` + `scaler_adult` for `Age > 25`.
- **Normalized Medical Risk Score:** Parses `Medical History` (including combined conditions like `Diabetes & High blood pressure`) into a normalized risk score scaled to `[0, 1]` using disease weights (`heart disease`: 8, `diabetes`: 6, `high blood pressure`: 6, `thyroid`: 5, `no disease`/`none`: 0).
- **Feature Preprocessing:**
  - Ordinal encoding for `Insurance Plan` (`Bronze`, `Silver`, `Gold`) and `Income Level` (`<10L`, `10L - 25L`, `25L - 40L`, `> 40L`)
  - One-hot encoding for `Gender`, `Region`, `Marital Status`, `BMI Category`, `Smoking Status`, and `Employment Status`
  - Segment-specific `MinMaxScaler` scaling for numerical and encoded ordinal features (`age`, `number_of_dependants`, `income_level`, `income_lakhs`, `insurance_plan`, `genetical_risk`)
- **Interactive Streamlit UI:** Clean multi-column web interface (`app/main.py`) with instant premium estimation.

---

## Project Structure

```text
Health_Care_Premium_Prediction-Using_Regression-/
├── app/
│   ├── artifacts/
│   │   ├── model_adult.joblib
│   │   ├── model_young.joblib
│   │   ├── scaler_adult.joblib
│   │   └── scaler_young.joblib
│   ├── main.py                  # Streamlit UI
│   └── prediction_helper.py     # Preprocessing, scaling & model routing
├── artifacts/                   # Exported model and scaler artifacts
├── ml_premium_prediction.ipynb                # Initial combined-data modeling
├── ml_premium_prediction-adults.ipynb         # Adult segment (Age > 25) training & tuning
├── ml_premium_prediction-young.ipynb          # Young segment exploration
├── ml_premium_prediction_young_with_gr.ipynb  # Young segment (Age <= 25) with genetical risk
├── premiums.xlsx
├── premiums_adult.xlsx
├── premiums_young.xlsx
├── premiums_young_with_gr.xlsx
└── requirements.txt
```

---

## Tech Stack

- **Language:** Python
- **Web App:** Streamlit
- **Data & ML:** pandas, NumPy, scikit-learn, XGBoost, joblib

---

## Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/RadeeshaPR/Health_Care_Premium_Prediction-Using_Regression-.git
   cd Health_Care_Premium_Prediction-Using_Regression-
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app**
   ```bash
   streamlit run app/main.py
   ```
