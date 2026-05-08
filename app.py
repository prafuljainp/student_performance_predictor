"""Premium Streamlit UI for the Student Performance Predictor."""

from html import escape
from typing import Any, Literal, Sequence

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from src.prediction_logic import (
    FEATURE_COLUMNS,
    GRADE_LABELS,
    DataValidationError,
    DatasetLoadError,
    ModelLoadError,
    PredictionError,
    PredictionResult,
    PredictiveModel,
    build_batch_template,
    calculate_model_accuracy,
    get_feature_importance,
    get_missing_columns,
    get_risk_level,
    load_dataset,
    load_model,
    predict_grades,
    predict_with_details,
)


ThemeName = Literal["Dark", "Light"]

NAV_ITEMS = {
    "Command Center": "📊",
    "Predict One Student": "🎯",
    "Compare Students": "👥",
    "Batch CSV Scoring": "📁",
    "AI Insights": "🧠",
    "Dataset Explorer": "🔎",
}

RISK_COLORS = {
    "Low": "#22c55e",
    "Medium": "#f59e0b",
    "High": "#ef4444",
}

GRADE_ORDER = ["A", "B", "C", "D", "F"]

HABIT_FEATURE_LABELS: set[str] = {
    "Weekly Study Hours",
    "Absences",
    "Tutoring",
    "Parental Support",
    "Extracurricular",
    "Sports",
    "Music",
    "Volunteering",
}

GENDER_OPTIONS = {
    "Male": 0,
    "Female": 1,
}

ETHNICITY_OPTIONS = {
    "Group 0": 0,
    "Group 1": 1,
    "Group 2": 2,
    "Group 3": 3,
}

PARENT_EDUCATION_OPTIONS = {
    "None": 0,
    "High school": 1,
    "Some college": 2,
    "Bachelor's": 3,
    "Higher degree": 4,
}


def inject_custom_css(theme: ThemeName) -> None:
    """Apply dashboard styling, glassmorphism cards, and responsive polish."""
    is_dark = theme == "Dark"
    colors = {
        "bg_a": "#08111f" if is_dark else "#eef6ff",
        "bg_b": "#0f172a" if is_dark else "#f8fafc",
        "panel": "rgba(15, 23, 42, 0.72)" if is_dark else "rgba(255, 255, 255, 0.78)",
        "panel_strong": "rgba(15, 23, 42, 0.9)" if is_dark else "rgba(255, 255, 255, 0.94)",
        "border": "rgba(148, 163, 184, 0.24)" if is_dark else "rgba(30, 41, 59, 0.12)",
        "text": "#f8fafc" if is_dark else "#0f172a",
        "muted": "#cbd5e1" if is_dark else "#475569",
        "subtle": "#94a3b8" if is_dark else "#64748b",
        "input": "rgba(15, 23, 42, 0.66)" if is_dark else "rgba(255, 255, 255, 0.88)",
        "shadow": "0 22px 60px rgba(0, 0, 0, 0.30)" if is_dark else "0 22px 60px rgba(15, 23, 42, 0.12)",
    }

    st.markdown(
        f"""
        <style>
        :root {{
            --bg-a: {colors["bg_a"]};
            --bg-b: {colors["bg_b"]};
            --panel: {colors["panel"]};
            --panel-strong: {colors["panel_strong"]};
            --border: {colors["border"]};
            --text: {colors["text"]};
            --muted: {colors["muted"]};
            --subtle: {colors["subtle"]};
            --input: {colors["input"]};
            --shadow: {colors["shadow"]};
            --teal: #14b8a6;
            --blue: #38bdf8;
            --violet: #8b5cf6;
            --amber: #f59e0b;
            --rose: #ef4444;
            --green: #22c55e;
        }}

        .stApp {{
            background:
                linear-gradient(135deg, rgba(20, 184, 166, 0.10), transparent 28%),
                linear-gradient(225deg, rgba(139, 92, 246, 0.12), transparent 34%),
                linear-gradient(180deg, var(--bg-a) 0%, var(--bg-b) 100%);
            color: var(--text);
        }}

        .block-container {{
            max-width: 1360px;
            padding-top: 2rem;
            padding-bottom: 3.5rem;
        }}

        [data-testid="stSidebar"] {{
            background: var(--panel-strong);
            border-right: 1px solid var(--border);
        }}

        h1, h2, h3, h4, h5, h6, p, label, span {{
            color: var(--text);
        }}

        .hero-shell {{
            position: relative;
            overflow: hidden;
            background:
                linear-gradient(135deg, rgba(20, 184, 166, 0.18), rgba(56, 189, 248, 0.08)),
                var(--panel);
            border: 1px solid var(--border);
            box-shadow: var(--shadow);
            backdrop-filter: blur(18px);
            border-radius: 24px;
            padding: 1.6rem 1.7rem;
            margin-bottom: 1.1rem;
            animation: fadeUp 0.45s ease-out;
        }}

        .hero-kicker {{
            color: var(--teal);
            font-size: 0.82rem;
            font-weight: 800;
            letter-spacing: 0;
            text-transform: uppercase;
        }}

        .hero-title {{
            margin: 0.35rem 0 0;
            font-size: clamp(2rem, 4vw, 3.4rem);
            line-height: 1.04;
            font-weight: 900;
            color: var(--text);
        }}

        .hero-copy {{
            color: var(--muted);
            max-width: 850px;
            font-size: 1.02rem;
            margin-top: 0.75rem;
        }}

        .glass-card,
        .kpi-card,
        .result-card,
        .insight-card,
        .report-card {{
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 20px;
            box-shadow: var(--shadow);
            backdrop-filter: blur(16px);
            padding: 1.1rem;
            transition: transform 160ms ease, border-color 160ms ease, box-shadow 160ms ease;
            animation: fadeUp 0.4s ease-out;
        }}

        .glass-card:hover,
        .kpi-card:hover,
        .insight-card:hover {{
            transform: translateY(-3px);
            border-color: rgba(20, 184, 166, 0.45);
            box-shadow: 0 28px 72px rgba(20, 184, 166, 0.14);
        }}

        .kpi-card {{
            min-height: 128px;
        }}

        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.7rem;
        }}

        .kpi-icon {{
            display: grid;
            place-items: center;
            width: 42px;
            height: 42px;
            border-radius: 14px;
            background: rgba(20, 184, 166, 0.16);
            color: var(--teal);
            font-size: 1.3rem;
        }}

        .kpi-label {{
            color: var(--subtle);
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
        }}

        .kpi-value {{
            color: var(--text);
            font-size: 1.85rem;
            line-height: 1.1;
            font-weight: 900;
            margin-top: 0.75rem;
        }}

        .kpi-caption,
        .section-lede,
        .muted-text {{
            color: var(--muted);
        }}

        .section-title {{
            margin-top: 0.5rem;
            margin-bottom: 0.25rem;
            font-size: 1.45rem;
            font-weight: 900;
        }}

        .risk-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            border-radius: 999px;
            padding: 0.35rem 0.72rem;
            font-size: 0.82rem;
            font-weight: 900;
            color: #020617;
        }}

        .badge-low {{ background: #22c55e; }}
        .badge-medium {{ background: #f59e0b; }}
        .badge-high {{ background: #ef4444; color: #fff; }}

        .result-grade {{
            font-size: clamp(3rem, 8vw, 5.2rem);
            line-height: 0.95;
            font-weight: 950;
            margin-top: 0.7rem;
            color: var(--text);
        }}

        .result-meta {{
            color: var(--muted);
            margin-top: 0.5rem;
        }}

        .recommendation {{
            border-left: 4px solid var(--teal);
            padding: 0.55rem 0.75rem;
            margin-top: 0.55rem;
            background: rgba(20, 184, 166, 0.08);
            border-radius: 12px;
            color: var(--text);
        }}

        .icon-row {{
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.85rem 0;
        }}

        .mini-signal {{
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 0.8rem;
            background: rgba(148, 163, 184, 0.08);
        }}

        .mini-signal strong {{
            display: block;
            margin-top: 0.15rem;
        }}

        .stButton > button,
        .stDownloadButton > button {{
            border-radius: 14px;
            border: 1px solid var(--border);
            font-weight: 800;
            min-height: 2.8rem;
        }}

        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, #14b8a6, #38bdf8);
            border-color: transparent;
            color: #04111d;
        }}

        div[data-testid="stMetric"] {{
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem;
            box-shadow: var(--shadow);
        }}

        div[data-testid="stDataFrame"] {{
            border-radius: 16px;
            overflow: hidden;
        }}

        div[data-baseweb="select"] > div,
        input,
        textarea {{
            background: var(--input);
            border-color: var(--border);
            border-radius: 14px;
        }}

        @keyframes fadeUp {{
            from {{
                opacity: 0;
                transform: translateY(10px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        @media (max-width: 760px) {{
            .icon-row {{
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }}

            .hero-shell,
            .glass-card,
            .kpi-card,
            .result-card,
            .insight-card {{
                border-radius: 16px;
                padding: 0.95rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def plotly_template(theme: ThemeName) -> str:
    """Return the Plotly template matching the selected app theme."""
    return "plotly_dark" if theme == "Dark" else "plotly_white"


def plotly_layout(fig: go.Figure, theme: ThemeName, height: int = 380) -> go.Figure:
    """Apply consistent Plotly dashboard styling."""
    is_dark = theme == "Dark"
    fig.update_layout(
        template=plotly_template(theme),
        height=height,
        margin=dict(l=20, r=20, t=54, b=28),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f8fafc" if is_dark else "#0f172a", size=13),
        hoverlabel=dict(
            bgcolor="#0f172a" if is_dark else "#ffffff",
            font_size=13,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.18)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.18)")
    return fig


def render_html_card(html: str) -> None:
    """Render a small HTML card through Streamlit markdown."""
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_card(label: str, value: str, caption: str, icon: str) -> None:
    """Render a reusable KPI card."""
    render_html_card(
        f"""
        <div class="kpi-card">
            <div class="kpi-top">
                <div>
                    <div class="kpi-label">{escape(label)}</div>
                    <div class="kpi-value">{escape(value)}</div>
                </div>
                <div class="kpi-icon">{icon}</div>
            </div>
            <div class="kpi-caption">{escape(caption)}</div>
        </div>
        """
    )


def render_section_header(title: str, lede: str) -> None:
    """Render a consistent page section heading."""
    st.markdown(
        f"""
        <div class="section-title">{escape(title)}</div>
        <div class="section-lede">{escape(lede)}</div>
        """,
        unsafe_allow_html=True,
    )


def display_validation_error(error: DataValidationError) -> None:
    """Render validation errors in a user-friendly Streamlit error box."""
    st.error(str(error))

    if error.missing_columns:
        st.write("Missing columns:")
        st.code("\n".join(error.missing_columns), language="text")

    if error.invalid_columns:
        st.write("Invalid fields:")
        st.code("\n".join(error.invalid_columns), language="text")


def display_missing_columns_error(missing_columns: Sequence[str]) -> None:
    """Render a custom error box for CSV files with missing columns."""
    st.error("The uploaded CSV is missing required columns.")
    st.code("\n".join(missing_columns), language="text")


def read_uploaded_csv(uploaded_file: UploadedFile) -> pd.DataFrame | None:
    """Safely read an uploaded CSV file and show clean errors if it fails."""
    try:
        return pd.read_csv(uploaded_file)
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV is empty. Please upload a file with student rows.")
    except pd.errors.ParserError as exc:
        st.error(f"The uploaded CSV could not be parsed: {exc}")
    except Exception as exc:
        st.error(f"Unable to read uploaded CSV: {exc}")

    return None


def build_manual_input(
    age: int,
    gender: int,
    ethnicity: int,
    parental_education: int,
    study_time: float,
    absences: int,
    tutoring: bool,
    parental_support: int,
    extracurricular: bool,
    sports: bool,
    music: bool,
    volunteering: bool,
) -> pd.DataFrame:
    """Build a one-row dataframe from manual predictor controls."""
    return pd.DataFrame(
        [
            {
                "Age": int(age),
                "Gender": int(gender),
                "Ethnicity": int(ethnicity),
                "ParentalEducation": int(parental_education),
                "StudyTimeWeekly": float(study_time),
                "Absences": int(absences),
                "Tutoring": int(tutoring),
                "ParentalSupport": int(parental_support),
                "Extracurricular": int(extracurricular),
                "Sports": int(sports),
                "Music": int(music),
                "Volunteering": int(volunteering),
            }
        ],
        columns=FEATURE_COLUMNS,
    )


def build_recommendations(
    grade: str,
    confidence: float | None,
    study_time: float,
    absences: int,
    parental_support: int,
    tutoring: bool,
) -> list[str]:
    """Create personalized recommendations from prediction and student inputs."""
    recommendations: list[str] = []

    if absences >= 12:
        recommendations.append("Attendance is the most urgent support area. Start with absence reduction.")
    elif absences >= 6:
        recommendations.append("Monitor attendance closely because absence count is moving into risk territory.")

    if study_time < 7:
        recommendations.append("Increase weekly study time with a small, consistent study plan.")
    elif study_time >= 15 and grade in {"D", "F"}:
        recommendations.append("Study time is high, so review study quality, test strategy, and subject gaps.")

    if parental_support <= 1:
        recommendations.append("Schedule parent or mentor check-ins to strengthen academic support.")

    if not tutoring and grade in {"C", "D", "F"}:
        recommendations.append("Consider tutoring because the model predicts elevated academic risk.")

    if confidence is not None and confidence < 0.55:
        recommendations.append("Confidence is moderate, so combine this prediction with teacher review.")

    if not recommendations:
        recommendations.append("Current indicators look stable. Keep tracking study time and attendance.")

    return recommendations


def generate_prediction_insights(
    result: PredictionResult,
    study_time: float,
    absences: int,
    parental_support: int,
    tutoring: bool,
) -> list[str]:
    """Generate natural-language insights for one prediction."""
    confidence_text = (
        f"{result.confidence:.0%}" if result.confidence is not None else "not available"
    )
    insights = [
        f"The model predicts Grade {result.grade} with {confidence_text} confidence.",
        f"Risk category is {result.risk_level}, based on the predicted grade band.",
    ]

    if absences >= 10:
        insights.append("Absences are high and may be a major contributor to risk.")
    else:
        insights.append("Attendance is currently in a healthier range for this dataset.")

    if study_time < 8:
        insights.append("Weekly study time is low, so increasing consistency may improve outlook.")
    else:
        insights.append("Study time is within a stronger range relative to typical student habits.")

    if parental_support <= 1:
        insights.append("Parental support is low, which may reduce academic resilience.")
    elif parental_support >= 3:
        insights.append("Parental support is a positive stabilizing factor.")

    if tutoring:
        insights.append("Tutoring is present and may help offset academic risk.")

    return insights


def get_confidence_text(confidence: float | None) -> str:
    """Format model confidence as a percentage or fallback label."""
    if confidence is None:
        return "N/A"
    return f"{confidence:.0%}"


def get_accuracy_text(accuracy: float | None) -> str:
    """Format model accuracy for KPI display."""
    if accuracy is None:
        return "N/A"
    return f"{accuracy:.1%}"


def build_prediction_report(
    student_name: str,
    result: PredictionResult,
    recommendations: Sequence[str],
    insights: Sequence[str],
) -> str:
    """Create a downloadable text report for one manual prediction."""
    lines = [
        "Student Performance Prediction Report",
        f"Student: {student_name}",
        f"Predicted Grade: {result.grade}",
        f"Risk Level: {result.risk_level}",
        f"Confidence: {get_confidence_text(result.confidence)}",
        "",
        "AI Insights:",
        *[f"- {insight}" for insight in insights],
        "",
        "Recommendations:",
        *[f"- {recommendation}" for recommendation in recommendations],
    ]
    return "\n".join(lines)


def build_scored_dataset(model: PredictiveModel, dataset: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of a dataset with predicted grade and risk columns."""
    scored_df = dataset.copy()
    scored_df["Predicted_Grade"] = predict_grades(model, scored_df)
    scored_df["Risk_Level"] = scored_df["Predicted_Grade"].map(get_risk_level)
    return scored_df


def render_sidebar() -> tuple[str, ThemeName]:
    """Render sidebar navigation and return selected page plus theme."""
    with st.sidebar:
        st.markdown("## EdTech AI Studio")
        st.caption("Student risk analytics and grade prediction")

        theme = st.toggle("Light mode", value=False)
        theme_name: ThemeName = "Light" if theme else "Dark"

        st.divider()
        selected_page = st.radio(
            "Navigation",
            options=list(NAV_ITEMS),
            format_func=lambda label: f"{NAV_ITEMS[label]}  {label}",
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### Prediction Signals")
        st.markdown(
            """
            - Attendance
            - Study time
            - Parental support
            - Tutoring
            - Activities
            """
        )
        st.caption("Predictions support decision-making and should not replace academic judgment.")

    return selected_page, theme_name


def render_header() -> None:
    """Render the premium dashboard header."""
    st.markdown(
        """
        <div class="hero-shell">
            <div class="hero-kicker">AI-powered EdTech analytics</div>
            <h1 class="hero-title">Student Performance Intelligence Dashboard</h1>
            <div class="hero-copy">
                Predict grade risk, understand contributing factors, compare student profiles,
                and score CSV cohorts with an interactive machine learning dashboard.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_strip(
    model: PredictiveModel,
    dataset: pd.DataFrame | None,
    accuracy: float | None,
) -> None:
    """Render portfolio dashboard KPI cards."""
    dataset_size = f"{len(dataset):,}" if dataset is not None else "N/A"
    category_count = len(GRADE_LABELS)

    kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)
    with kpi_1:
        render_kpi_card(
            "Model Accuracy",
            get_accuracy_text(accuracy),
            "Measured on available labeled project data",
            "🎓",
        )
    with kpi_2:
        render_kpi_card(
            "Dataset Size",
            dataset_size,
            "Student records available for analytics",
            "🗂️",
        )
    with kpi_3:
        render_kpi_card(
            "Features Used",
            str(len(FEATURE_COLUMNS)),
            "Academic, support, and activity signals",
            "⚙️",
        )
    with kpi_4:
        render_kpi_card(
            "Prediction Categories",
            str(category_count),
            "Grade labels from A through F",
            "🏷️",
        )

    st.caption(f"Active model: `{model.__class__.__name__}`")


def render_signal_cards(
    study_time: float,
    absences: int,
    parental_support: int,
    extracurricular: bool,
) -> None:
    """Render compact input signal cards for the manual predictor."""
    st.markdown(
        f"""
        <div class="icon-row">
            <div class="mini-signal">📅 Attendance<strong>{absences} absences</strong></div>
            <div class="mini-signal">📚 Study Time<strong>{study_time:.1f} hrs/week</strong></div>
            <div class="mini-signal">🤝 Support<strong>{parental_support}/4 score</strong></div>
            <div class="mini-signal">🏃 Activities<strong>{"Active" if extracurricular else "Not selected"}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_result(result: dict[str, Any] | None) -> None:
    """Render a premium prediction output panel."""
    if result is None:
        render_html_card(
            """
            <div class="result-card">
                <div class="kpi-label">Prediction Panel</div>
                <h3>Ready when the student profile is complete.</h3>
                <p class="muted-text">
                    Run the model to see grade category, confidence, risk state,
                    AI insights, and personalized recommendations.
                </p>
            </div>
            """
        )
        return

    prediction: PredictionResult = result["prediction"]
    student_name = result["student_name"]
    badge_class = {
        "Low": "badge-low",
        "Medium": "badge-medium",
        "High": "badge-high",
    }[prediction.risk_level]

    render_html_card(
        f"""
        <div class="result-card">
            <span class="risk-badge {badge_class}">{escape(prediction.risk_level)} Risk</span>
            <div class="result-grade">Grade {escape(prediction.grade)}</div>
            <div class="result-meta">
                Prediction for <strong>{escape(student_name)}</strong> with
                <strong>{escape(get_confidence_text(prediction.confidence))}</strong> confidence.
            </div>
        </div>
        """
    )

    progress_value = prediction.confidence if prediction.confidence is not None else 0
    st.progress(progress_value, text=f"Confidence: {get_confidence_text(prediction.confidence)}")

    st.write("#### Personalized Recommendations")
    for recommendation in result["recommendations"]:
        render_html_card(f'<div class="recommendation">{escape(recommendation)}</div>')

    st.download_button(
        "Download Prediction Report",
        data=result["report"],
        file_name="student_prediction_report.txt",
        mime="text/plain",
        use_container_width=True,
    )


def render_probability_chart(result: dict[str, Any] | None, theme: ThemeName) -> None:
    """Render class probability bars for manual prediction output."""
    if result is None:
        return

    prediction: PredictionResult = result["prediction"]
    if not prediction.probabilities:
        return

    probability_df = pd.DataFrame(
        {
            "Grade": list(prediction.probabilities.keys()),
            "Probability": list(prediction.probabilities.values()),
        }
    )
    fig = px.bar(
        probability_df,
        x="Grade",
        y="Probability",
        color="Grade",
        category_orders={"Grade": GRADE_ORDER},
        color_discrete_sequence=px.colors.qualitative.Set2,
        title="Class Probability Distribution",
        hover_data={"Probability": ":.1%"},
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(plotly_layout(fig, theme, height=320), use_container_width=True)


def render_manual_predictor(model: PredictiveModel, theme: ThemeName) -> None:
    """Render the individual student prediction workflow."""
    render_section_header(
        "Predict One Student",
        "Create an instant risk profile from attendance, study time, support, and activity signals.",
    )

    input_col, result_col = st.columns([1.25, 0.95], gap="large")

    with input_col:
        with st.form("manual_prediction_form"):
            st.markdown("#### Student Profile")
            profile_col, habit_col = st.columns(2)

            with profile_col:
                student_name = st.text_input("Student name", "John Doe")
                age = st.number_input("Age", min_value=15, max_value=20, value=16, step=1)
                gender_label = st.selectbox("Gender", options=list(GENDER_OPTIONS))
                ethnicity_label = st.selectbox("Ethnicity category", options=list(ETHNICITY_OPTIONS))

            with habit_col:
                study_time = st.number_input(
                    "Weekly study time",
                    min_value=0.0,
                    max_value=25.0,
                    value=10.0,
                    step=0.5,
                    format="%.1f",
                )
                absences = st.number_input("Absences", min_value=0, max_value=30, value=2, step=1)
                parental_support = st.slider("Parental support", 0, 4, 2)
                parental_education_label = st.selectbox(
                    "Parent education level",
                    options=list(PARENT_EDUCATION_OPTIONS),
                    index=2,
                )

            st.markdown("#### Activities and Academic Support")
            activity_1, activity_2, activity_3, activity_4 = st.columns(4)
            with activity_1:
                tutoring = st.checkbox("Tutoring")
            with activity_2:
                extracurricular = st.checkbox("Extracurricular")
            with activity_3:
                sports = st.checkbox("Sports")
            with activity_4:
                music = st.checkbox("Music")
            volunteering = st.checkbox("Volunteering")

            render_signal_cards(study_time, absences, parental_support, extracurricular)
            submitted = st.form_submit_button("Generate AI Prediction", type="primary")

    if submitted:
        try:
            with st.spinner("Running Random Forest inference..."):
                student_features = build_manual_input(
                    age=age,
                    gender=GENDER_OPTIONS[gender_label],
                    ethnicity=ETHNICITY_OPTIONS[ethnicity_label],
                    parental_education=PARENT_EDUCATION_OPTIONS[parental_education_label],
                    study_time=study_time,
                    absences=absences,
                    tutoring=tutoring,
                    parental_support=parental_support,
                    extracurricular=extracurricular,
                    sports=sports,
                    music=music,
                    volunteering=volunteering,
                )
                prediction = predict_with_details(model, student_features)[0]
                recommendations = build_recommendations(
                    grade=prediction.grade,
                    confidence=prediction.confidence,
                    study_time=study_time,
                    absences=absences,
                    parental_support=parental_support,
                    tutoring=tutoring,
                )
                insights = generate_prediction_insights(
                    result=prediction,
                    study_time=study_time,
                    absences=absences,
                    parental_support=parental_support,
                    tutoring=tutoring,
                )
                st.session_state["manual_result"] = {
                    "student_name": student_name,
                    "prediction": prediction,
                    "recommendations": recommendations,
                    "insights": insights,
                    "report": build_prediction_report(
                        student_name=student_name,
                        result=prediction,
                        recommendations=recommendations,
                        insights=insights,
                    ),
                }
        except DataValidationError as exc:
            st.session_state["manual_result"] = None
            display_validation_error(exc)
        except PredictionError as exc:
            st.session_state["manual_result"] = None
            st.error(str(exc))

    with result_col:
        render_prediction_result(st.session_state.get("manual_result"))
        render_probability_chart(st.session_state.get("manual_result"), theme)


def render_ai_insights(
    model: PredictiveModel,
    dataset: pd.DataFrame | None,
    scored_dataset: pd.DataFrame | None,
    theme: ThemeName,
) -> None:
    """Render dedicated explainable AI charts and natural-language insights."""
    render_section_header(
        "AI Insights",
        "Explain what the model pays attention to and surface the most important academic signals.",
    )

    try:
        feature_importance_df = get_feature_importance(model)
    except PredictionError as exc:
        st.warning(str(exc))
        return

    habit_importance_df = feature_importance_df[
        feature_importance_df["Feature"].isin(HABIT_FEATURE_LABELS)
    ].sort_values("Importance")

    insight_col, chart_col = st.columns([0.85, 1.15], gap="large")
    with insight_col:
        top_feature = feature_importance_df.iloc[0]
        render_html_card(
            f"""
            <div class="insight-card">
                <div class="kpi-label">Top Contributing Factor</div>
                <h2>{escape(str(top_feature["Feature"]))}</h2>
                <p class="muted-text">
                    This feature has the highest model-level importance score
                    ({float(top_feature["Importance"]):.3f}) among all inputs.
                </p>
            </div>
            """
        )

        if dataset is not None:
            high_absence_share = (dataset["Absences"] >= 10).mean()
            low_study_share = (dataset["StudyTimeWeekly"] < 8).mean()
            st.write("#### Natural-language analytics")
            st.write(f"- {high_absence_share:.0%} of records have 10 or more absences.")
            st.write(f"- {low_study_share:.0%} of records show fewer than 8 weekly study hours.")
            st.write("- Absences, study time, tutoring, and parental support are the clearest intervention levers.")

    with chart_col:
        fig = px.bar(
            habit_importance_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance by Habit and Support Signal",
            color="Importance",
            color_continuous_scale="Teal",
            hover_data={"Importance": ":.4f"},
        )
        st.plotly_chart(plotly_layout(fig, theme, height=430), use_container_width=True)

    if scored_dataset is not None:
        risk_counts = scored_dataset["Risk_Level"].value_counts().reindex(
            ["Low", "Medium", "High"],
            fill_value=0,
        )
        risk_df = risk_counts.reset_index()
        risk_df.columns = ["Risk Level", "Students"]
        fig = px.pie(
            risk_df,
            names="Risk Level",
            values="Students",
            title="Risk Category Distribution",
            color="Risk Level",
            color_discrete_map=RISK_COLORS,
            hole=0.45,
        )
        st.plotly_chart(plotly_layout(fig, theme, height=380), use_container_width=True)


def render_overview(
    model: PredictiveModel,
    dataset: pd.DataFrame | None,
    scored_dataset: pd.DataFrame | None,
    accuracy: float | None,
    theme: ThemeName,
) -> None:
    """Render command-center summary charts and KPIs."""
    render_header()
    render_kpi_strip(model, dataset, accuracy)

    if dataset is None:
        st.info("Add `data/raw_data.csv` to unlock dashboard analytics.")
        return

    filtered_df = dataset.copy()
    if scored_dataset is not None:
        filtered_df = scored_dataset.copy()

    chart_col_1, chart_col_2 = st.columns(2, gap="large")

    with chart_col_1:
        grade_counts = dataset["GradeClass"].map(lambda value: GRADE_LABELS.get(int(value), str(value)))
        grade_df = grade_counts.value_counts().reindex(GRADE_ORDER, fill_value=0).reset_index()
        grade_df.columns = ["Grade", "Students"]
        fig = px.bar(
            grade_df,
            x="Grade",
            y="Students",
            color="Grade",
            title="Actual Grade Distribution",
            category_orders={"Grade": GRADE_ORDER},
            color_discrete_sequence=px.colors.qualitative.Set2,
            hover_data={"Students": True},
        )
        st.plotly_chart(plotly_layout(fig, theme), use_container_width=True)

    with chart_col_2:
        if "Risk_Level" in filtered_df.columns:
            risk_df = (
                filtered_df["Risk_Level"]
                .value_counts()
                .reindex(["Low", "Medium", "High"], fill_value=0)
                .reset_index()
            )
            risk_df.columns = ["Risk Level", "Students"]
            fig = px.bar(
                risk_df,
                x="Risk Level",
                y="Students",
                color="Risk Level",
                color_discrete_map=RISK_COLORS,
                title="Predicted Risk Distribution",
                hover_data={"Students": True},
            )
            st.plotly_chart(plotly_layout(fig, theme), use_container_width=True)

    render_ai_insights(model, dataset, scored_dataset, theme)


def render_student_comparison(
    model: PredictiveModel,
    dataset: pd.DataFrame | None,
    theme: ThemeName,
) -> None:
    """Render comparison workflow for students in the bundled dataset."""
    render_section_header(
        "Compare Students",
        "Select sample records and compare predicted risk, study time, absences, and support signals.",
    )

    if dataset is None:
        st.info("Add `data/raw_data.csv` to enable student comparison.")
        return

    if "StudentID" not in dataset.columns:
        st.warning("The dataset must include a `StudentID` column for comparison.")
        return

    missing_columns = get_missing_columns(dataset)
    if missing_columns:
        display_missing_columns_error(missing_columns)
        return

    student_ids = list(dataset["StudentID"].unique()[:150])
    selected_ids = st.multiselect(
        "Select student IDs",
        options=student_ids,
        default=student_ids[:5],
        help="Choose records to compare. Hover charts for precise values.",
    )

    if not selected_ids:
        st.info("Select at least one student ID to see a comparison.")
        return

    try:
        with st.spinner("Scoring selected students..."):
            comparison_df = dataset[dataset["StudentID"].isin(selected_ids)].copy()
            comparison_df["Predicted_Grade"] = predict_grades(model, comparison_df)
            comparison_df["Risk_Level"] = comparison_df["Predicted_Grade"].map(get_risk_level)
    except DataValidationError as exc:
        display_validation_error(exc)
        return
    except PredictionError as exc:
        st.error(str(exc))
        return

    col_1, col_2, col_3 = st.columns(3)
    col_1.metric("Selected Students", len(comparison_df))
    col_2.metric("Avg Study Time", f"{comparison_df['StudyTimeWeekly'].mean():.1f} hrs")
    col_3.metric("Avg Absences", f"{comparison_df['Absences'].mean():.1f}")

    fig = px.scatter(
        comparison_df,
        x="StudyTimeWeekly",
        y="Absences",
        color="Risk_Level",
        size="ParentalSupport",
        symbol="Predicted_Grade",
        hover_name="StudentID",
        hover_data=["Predicted_Grade", "ParentalSupport", "Tutoring"],
        color_discrete_map=RISK_COLORS,
        title="Study Time vs Absences by Predicted Risk",
    )
    st.plotly_chart(plotly_layout(fig, theme, height=430), use_container_width=True)

    st.dataframe(
        comparison_df[
            [
                "StudentID",
                "Predicted_Grade",
                "Risk_Level",
                "StudyTimeWeekly",
                "Absences",
                "ParentalSupport",
                "Tutoring",
            ]
        ],
        use_container_width=True,
    )


def render_batch_analysis(model: PredictiveModel, theme: ThemeName) -> None:
    """Render CSV upload, validation, batch prediction, and template download."""
    render_section_header(
        "Batch CSV Scoring",
        "Upload a cohort file, validate required columns, score every row, and export prediction reports.",
    )

    template_df = build_batch_template()
    setup_col, schema_col = st.columns([0.95, 1.05], gap="large")

    with setup_col:
        render_html_card(
            """
            <div class="glass-card">
                <h3>Start with a clean template</h3>
                <p class="muted-text">
                    Download the schema, fill one row per student, and upload the completed CSV.
                </p>
            </div>
            """
        )
        st.download_button(
            label="Download CSV Template",
            data=template_df.to_csv(index=False),
            file_name="student_batch_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.dataframe(template_df, use_container_width=True)

    with schema_col:
        schema_df = pd.DataFrame(
            {
                "Column": FEATURE_COLUMNS,
                "Expected Type": [
                    "integer",
                    "integer code",
                    "integer code",
                    "integer code",
                    "float",
                    "integer",
                    "0 or 1",
                    "integer 0-4",
                    "0 or 1",
                    "0 or 1",
                    "0 or 1",
                    "0 or 1",
                ],
            }
        )
        st.dataframe(schema_df, hide_index=True, use_container_width=True)

    uploaded_file = st.file_uploader("Upload completed student CSV", type="csv")
    if uploaded_file is None:
        return

    batch_df = read_uploaded_csv(uploaded_file)
    if batch_df is None:
        return

    st.write("Preview")
    st.dataframe(batch_df.head(10), use_container_width=True)

    missing_columns = get_missing_columns(batch_df)
    if missing_columns:
        display_missing_columns_error(missing_columns)
        return

    if st.button("Process Batch Predictions", type="primary"):
        try:
            with st.status("Processing batch predictions...", expanded=True) as status:
                st.write("Validating uploaded records")
                result_df = batch_df.copy()

                st.write("Running model inference")
                result_df["Predicted_Grade"] = predict_grades(model, result_df)
                result_df["Risk_Level"] = result_df["Predicted_Grade"].map(get_risk_level)

                status.update(
                    label="Batch processing complete",
                    state="complete",
                    expanded=False,
                )
        except DataValidationError as exc:
            display_validation_error(exc)
            return
        except PredictionError as exc:
            st.error(str(exc))
            return

        st.success(f"Processed {len(result_df)} students.")

        chart_col_1, chart_col_2 = st.columns(2, gap="large")
        with chart_col_1:
            risk_df = result_df["Risk_Level"].value_counts().reset_index()
            risk_df.columns = ["Risk Level", "Students"]
            fig = px.pie(
                risk_df,
                names="Risk Level",
                values="Students",
                title="Batch Risk Category Distribution",
                color="Risk Level",
                color_discrete_map=RISK_COLORS,
                hole=0.45,
            )
            st.plotly_chart(plotly_layout(fig, theme), use_container_width=True)

        with chart_col_2:
            fig = px.scatter(
                result_df,
                x="StudyTimeWeekly",
                y="Absences",
                color="Predicted_Grade",
                hover_data=["Risk_Level", "ParentalSupport", "Tutoring"],
                title="Study Time vs Predicted Grade",
                category_orders={"Predicted_Grade": GRADE_ORDER},
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            st.plotly_chart(plotly_layout(fig, theme), use_container_width=True)

        display_columns = ["Predicted_Grade", "Risk_Level", *FEATURE_COLUMNS]
        if "StudentID" in result_df.columns:
            display_columns.insert(0, "StudentID")

        st.dataframe(result_df[display_columns], use_container_width=True)
        st.download_button(
            label="Download Predictions CSV",
            data=result_df.to_csv(index=False),
            file_name="student_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )


def filter_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    """Render dataset filters and return a filtered dataframe."""
    filter_col_1, filter_col_2, filter_col_3 = st.columns(3)

    grade_values = sorted(dataset["GradeClass"].dropna().unique())
    grade_labels = [GRADE_LABELS.get(int(value), str(value)) for value in grade_values]

    with filter_col_1:
        selected_grade_labels = st.multiselect(
            "Grade filter",
            grade_labels,
            default=grade_labels,
        )
    with filter_col_2:
        study_range = st.slider(
            "Study time range",
            float(dataset["StudyTimeWeekly"].min()),
            float(dataset["StudyTimeWeekly"].max()),
            (
                float(dataset["StudyTimeWeekly"].min()),
                float(dataset["StudyTimeWeekly"].max()),
            ),
        )
    with filter_col_3:
        absence_range = st.slider(
            "Absence range",
            int(dataset["Absences"].min()),
            int(dataset["Absences"].max()),
            (int(dataset["Absences"].min()), int(dataset["Absences"].max())),
        )

    label_to_grade = {
        GRADE_LABELS.get(int(value), str(value)): value
        for value in grade_values
    }
    selected_grade_values = [label_to_grade[label] for label in selected_grade_labels]

    return dataset[
        dataset["GradeClass"].isin(selected_grade_values)
        & dataset["StudyTimeWeekly"].between(study_range[0], study_range[1])
        & dataset["Absences"].between(absence_range[0], absence_range[1])
    ].copy()


def render_dataset_explorer(dataset: pd.DataFrame | None, theme: ThemeName) -> None:
    """Render interactive dataset insights with filters and Plotly charts."""
    render_section_header(
        "Dataset Explorer",
        "Filter the source data and inspect the patterns that shape model behavior.",
    )

    if dataset is None:
        st.info("Add `data/raw_data.csv` to see overall trends.")
        return

    if "GradeClass" not in dataset.columns:
        st.warning("The dataset must include a `GradeClass` column to show grade trends.")
        return

    filtered_df = filter_dataset(dataset)
    if filtered_df.empty:
        st.warning("No records match the selected filters. Adjust the filters to restore charts.")
        return

    filtered_df["GradeLabel"] = filtered_df["GradeClass"].map(
        lambda value: GRADE_LABELS.get(int(value), str(value))
    )

    metric_col_1, metric_col_2, metric_col_3 = st.columns(3)
    metric_col_1.metric("Filtered Students", f"{len(filtered_df):,}")
    metric_col_2.metric("Avg Study Time", f"{filtered_df['StudyTimeWeekly'].mean():.1f} hrs")
    metric_col_3.metric("Avg Absences", f"{filtered_df['Absences'].mean():.1f}")

    chart_col_1, chart_col_2 = st.columns(2, gap="large")

    with chart_col_1:
        grade_df = (
            filtered_df["GradeLabel"]
            .value_counts()
            .reindex(GRADE_ORDER, fill_value=0)
            .reset_index()
        )
        grade_df.columns = ["Grade", "Students"]
        fig = px.bar(
            grade_df,
            x="Grade",
            y="Students",
            color="Grade",
            title="Grade Distribution",
            category_orders={"Grade": GRADE_ORDER},
            color_discrete_sequence=px.colors.qualitative.Set2,
            hover_data={"Students": True},
        )
        st.plotly_chart(plotly_layout(fig, theme), use_container_width=True)

    with chart_col_2:
        fig = px.scatter(
            filtered_df,
            x="StudyTimeWeekly",
            y="Absences",
            color="GradeLabel",
            size="ParentalSupport",
            hover_data=["StudentID", "Tutoring", "Extracurricular", "Sports"],
            title="Study Time vs Grade and Absences",
            category_orders={"GradeLabel": GRADE_ORDER},
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        st.plotly_chart(plotly_layout(fig, theme), use_container_width=True)

    trend_df = (
        filtered_df.groupby("Absences", as_index=False)
        .agg(Average_GPA=("GPA", "mean"), Students=("StudentID", "count"))
        .sort_values("Absences")
    )
    fig = px.line(
        trend_df,
        x="Absences",
        y="Average_GPA",
        markers=True,
        title="Absence Trend Visualization",
        hover_data={"Students": True, "Average_GPA": ":.2f"},
    )
    st.plotly_chart(plotly_layout(fig, theme, height=360), use_container_width=True)

    st.dataframe(filtered_df.head(100), use_container_width=True)


def initialize_resources() -> tuple[PredictiveModel, pd.DataFrame | None]:
    """Load model and optional dataset while converting failures into UI messages."""
    try:
        model = load_model()
    except ModelLoadError as exc:
        st.error(str(exc))
        st.stop()

    try:
        dataset = load_dataset()
    except DatasetLoadError as exc:
        st.warning(str(exc))
        dataset = None

    return model, dataset


def main() -> None:
    """Run the Streamlit application."""
    st.set_page_config(
        page_title="Student Performance Predictor",
        page_icon="🎓",
        layout="wide",
    )

    selected_page, theme = render_sidebar()
    inject_custom_css(theme)

    model, dataset = initialize_resources()
    accuracy = calculate_model_accuracy(model, dataset)

    scored_dataset: pd.DataFrame | None = None
    if dataset is not None:
        try:
            scored_dataset = build_scored_dataset(model, dataset)
        except (DataValidationError, PredictionError):
            scored_dataset = None

    if selected_page == "Command Center":
        render_overview(model, dataset, scored_dataset, accuracy, theme)
    elif selected_page == "Predict One Student":
        render_header()
        render_kpi_strip(model, dataset, accuracy)
        render_manual_predictor(model, theme)
    elif selected_page == "Compare Students":
        render_header()
        render_kpi_strip(model, dataset, accuracy)
        render_student_comparison(model, dataset, theme)
    elif selected_page == "Batch CSV Scoring":
        render_header()
        render_kpi_strip(model, dataset, accuracy)
        render_batch_analysis(model, theme)
    elif selected_page == "AI Insights":
        render_header()
        render_kpi_strip(model, dataset, accuracy)
        render_ai_insights(model, dataset, scored_dataset, theme)
    elif selected_page == "Dataset Explorer":
        render_header()
        render_kpi_strip(model, dataset, accuracy)
        render_dataset_explorer(dataset, theme)


if __name__ == "__main__":
    main()
