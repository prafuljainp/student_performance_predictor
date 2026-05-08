# Student Performance Predictor

A modern AI-powered EdTech analytics dashboard for predicting student grade categories from academic, demographic, attendance, support, and activity-related factors. The application is built with Streamlit, scikit-learn, Plotly, pandas, and joblib, and is designed as a portfolio-ready production-style machine learning project.

## Features

- Premium dashboard UI with glassmorphism cards, gradients, shadows, hover states, and responsive layouts.
- Sidebar navigation with a dark/light theme toggle.
- KPI cards for model accuracy, dataset size, features used, and prediction categories.
- Single-student prediction with grade category, risk level, confidence score, risk badge, progress indicator, and recommendations.
- CSV batch prediction with downloadable template and downloadable prediction results.
- Student comparison workflow for existing dataset records.
- Dedicated AI Insights section for feature importance and natural-language analytics.
- Interactive Plotly charts for grade distribution, study time vs absences, risk distribution, feature importance, and absence trends.
- Clean validation messages for missing or invalid columns.
- Input type validation for `Age` and `StudyTimeWeekly` before model inference.
- Retrainable Random Forest model using `src/train_model.py`.

## Production Highlights

- Modular architecture: `app.py` handles only Streamlit UI and layout, while prediction, validation, loading, and explainability utilities live in `src/prediction_logic.py`.
- Robust error handling: model loading, dataset loading, CSV uploads, validation, and prediction are wrapped with user-friendly Streamlit messages.
- Cross-platform paths: the project uses `pathlib` and relative project paths instead of hardcoded local machine paths.
- Clean code standards: functions include type hints and docstrings for maintainability.
- Interactive analytics: visualization is powered by Plotly for hover tooltips, filtering, and richer dashboard charts.
- Explainable AI: model feature importance and prediction insights help explain why certain risk signals matter.

## Project Structure

```text
Student_Performance_Predictor/
+-- app.py                    # Premium Streamlit dashboard UI
+-- requirements.txt          # Python dependencies
+-- README.md                 # Project documentation
+-- data/
|   +-- raw_data.csv          # Source student performance dataset
+-- models/
|   +-- student_model.pkl     # Trained model used by the app
+-- src/
|   +-- prediction_logic.py   # Model loading, validation, prediction, explainability
    +-- train_model.py        # Model training script
```

## Dataset

The included dataset contains 2,392 student records with the following fields:

- `StudentID`
- `Age`
- `Gender`
- `Ethnicity`
- `ParentalEducation`
- `StudyTimeWeekly`
- `Absences`
- `Tutoring`
- `ParentalSupport`
- `Extracurricular`
- `Sports`
- `Music`
- `Volunteering`
- `GPA`
- `GradeClass`

The model uses all listed fields except `StudentID`, `GPA`, and `GradeClass` as input features. `GradeClass` is the prediction target.

## Setup

1. Create a virtual environment:

```bash
python -m venv .venv
```

2. Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

The dashboard will open in your browser. If it does not open automatically, Streamlit will print a local URL in the terminal.

## How to Use

1. Open the app with `streamlit run app.py`.
2. Use the sidebar to switch between dashboard pages.
3. Open **Command Center** for KPIs, risk distribution, and AI summary charts.
4. Use **Predict One Student** to enter a student profile and generate a grade-risk report.
5. Use **Compare Students** to compare selected sample records from `data/raw_data.csv`.
6. Use **Batch CSV Scoring** to download a template, upload a completed CSV, process predictions, and export results.
7. Use **AI Insights** to inspect model feature importance and natural-language analytics.
8. Use **Dataset Explorer** to filter source data and review grade, attendance, and study-time trends.

## Train the Model

To regenerate `models/student_model.pkl` from `data/raw_data.csv`, run:

```bash
python src/train_model.py
```

The training script validates the expected columns, trains a `RandomForestClassifier`, saves the model with `joblib`, and prints validation accuracy.

## CSV Upload Format

Batch uploads must include these columns:

```text
Age, Gender, Ethnicity, ParentalEducation, StudyTimeWeekly, Absences,
Tutoring, ParentalSupport, Extracurricular, Sports, Music, Volunteering
```

`StudentID` is optional for uploaded files, but it will be shown in the results if present.

The app validates uploads before prediction. If required columns are missing, it shows a custom error box listing the exact missing column names. If values cannot be converted to the expected numeric types, the app displays a readable validation error instead of a Python traceback.

## Explainable AI

The dashboard includes a dedicated AI Insights page and manual-prediction insights based on `model.feature_importances_`, prediction confidence, and key student inputs. This helps explain which habits and support factors the Random Forest model considers most influential across the training data.

Displayed habit-related features include:

- `StudyTimeWeekly`
- `Absences`
- `Tutoring`
- `ParentalSupport`
- `Extracurricular`
- `Sports`
- `Music`
- `Volunteering`

## Visualization Stack

The dashboard uses Plotly for interactive charts:

- Grade distribution
- Study time vs absences by grade or risk level
- Absence trend visualization
- Risk category distribution
- Feature importance horizontal bar chart

Charts include hover tooltips and filtering where relevant.

## Troubleshooting

If you see NumPy, SciPy, or scikit-learn import errors, create a fresh virtual environment and reinstall the pinned dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The dependency file pins `numpy` below version 2.0 to avoid compatibility issues with the current scientific Python stack used by this project.

## Notes for GitHub

- Keep `README.md`, `requirements.txt`, `app.py`, `src/`, `data/`, and `models/` under version control.
- Do not commit virtual environments, cache folders, or local editor settings.
- The app uses relative project paths, so it can run after cloning without editing hardcoded local paths.
