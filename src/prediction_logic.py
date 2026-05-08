"""Prediction and validation utilities for the Student Performance app."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import pickle
from typing import Any, Protocol, Sequence

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "student_model.pkl"
DATA_PATH = PROJECT_ROOT / "data" / "raw_data.csv"

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Ethnicity",
    "ParentalEducation",
    "StudyTimeWeekly",
    "Absences",
    "Tutoring",
    "ParentalSupport",
    "Extracurricular",
    "Sports",
    "Music",
    "Volunteering",
]
TARGET_COLUMN = "GradeClass"

GRADE_LABELS = {
    0: "A",
    1: "B",
    2: "C",
    3: "D",
    4: "F",
}

FEATURE_DISPLAY_NAMES = {
    "Age": "Age",
    "Gender": "Gender",
    "Ethnicity": "Ethnicity",
    "ParentalEducation": "Parental Education",
    "StudyTimeWeekly": "Weekly Study Hours",
    "Absences": "Absences",
    "Tutoring": "Tutoring",
    "ParentalSupport": "Parental Support",
    "Extracurricular": "Extracurricular",
    "Sports": "Sports",
    "Music": "Music",
    "Volunteering": "Volunteering",
}


class PredictiveModel(Protocol):
    """Protocol for fitted scikit-learn style classifiers used by the app."""

    classes_: Sequence[Any]
    feature_importances_: Sequence[float]

    def predict(self, input_data: pd.DataFrame) -> Sequence[Any]:
        """Return model predictions for a validated input dataframe."""

    def predict_proba(self, input_data: pd.DataFrame) -> Sequence[Sequence[float]]:
        """Return class probabilities for a validated input dataframe."""

    def score(self, input_data: pd.DataFrame, target: pd.Series) -> float:
        """Return model accuracy for validated features and target labels."""


@dataclass(frozen=True)
class PredictionResult:
    """Structured model output for one student prediction."""

    grade: str
    risk_level: str
    confidence: float | None
    probabilities: dict[str, float]


class PredictionLogicError(Exception):
    """Base exception for prediction module failures."""


class ModelLoadError(PredictionLogicError):
    """Raised when the trained model cannot be loaded."""


class DatasetLoadError(PredictionLogicError):
    """Raised when the source dataset cannot be loaded."""


class DataValidationError(PredictionLogicError):
    """Raised when user input data is not valid for prediction."""

    def __init__(
        self,
        message: str,
        missing_columns: Sequence[str] | None = None,
        invalid_columns: Sequence[str] | None = None,
    ) -> None:
        """Store validation context for user-friendly Streamlit messages."""
        super().__init__(message)
        self.missing_columns = list(missing_columns or [])
        self.invalid_columns = list(invalid_columns or [])


class PredictionError(PredictionLogicError):
    """Raised when model inference fails after validation."""


@lru_cache(maxsize=1)
def load_model(model_path: Path = MODEL_PATH) -> PredictiveModel:
    """Load the trained pickle model from disk."""
    if not model_path.exists():
        raise ModelLoadError(
            f"Model file was not found at {model_path}. Run `python src/train_model.py`."
        )

    try:
        model = joblib.load(model_path)
    except Exception:
        try:
            with model_path.open("rb") as model_file:
                model = pickle.load(model_file)
        except Exception as exc:
            raise ModelLoadError(f"Unable to load model file: {exc}") from exc

    if not hasattr(model, "predict"):
        raise ModelLoadError("Loaded object is not a valid predictive model.")

    return model


@lru_cache(maxsize=1)
def load_dataset(data_path: Path = DATA_PATH) -> pd.DataFrame:
    """Load the bundled student dataset from disk."""
    if not data_path.exists():
        raise DatasetLoadError(f"Dataset file was not found at {data_path}.")

    try:
        return pd.read_csv(data_path)
    except Exception as exc:
        raise DatasetLoadError(f"Unable to load dataset: {exc}") from exc


def get_missing_columns(
    dataframe: pd.DataFrame,
    required_columns: Sequence[str] = FEATURE_COLUMNS,
) -> list[str]:
    """Return required prediction columns that are absent from a dataframe."""
    return [column for column in required_columns if column not in dataframe.columns]


def validate_prediction_input(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Validate and coerce model input into the expected feature schema."""
    if dataframe.empty:
        raise DataValidationError("The input file does not contain any student rows.")

    missing_columns = get_missing_columns(dataframe)
    if missing_columns:
        raise DataValidationError(
            "The input data is missing required prediction columns.",
            missing_columns=missing_columns,
        )

    validated = dataframe.loc[:, FEATURE_COLUMNS].copy()
    invalid_columns: list[str] = []

    age_values = pd.to_numeric(validated["Age"], errors="coerce")
    valid_age = age_values.notna() & (age_values % 1 == 0)
    if not valid_age.all():
        invalid_columns.append("Age must contain integer values.")
    else:
        validated["Age"] = age_values.astype("int64")

    study_time_values = pd.to_numeric(validated["StudyTimeWeekly"], errors="coerce")
    if study_time_values.isna().any():
        invalid_columns.append("StudyTimeWeekly must contain numeric float values.")
    else:
        validated["StudyTimeWeekly"] = study_time_values.astype("float64")

    numeric_columns = [
        column
        for column in FEATURE_COLUMNS
        if column not in {"Age", "StudyTimeWeekly"}
    ]
    for column in numeric_columns:
        numeric_values = pd.to_numeric(validated[column], errors="coerce")
        if numeric_values.isna().any():
            invalid_columns.append(f"{column} must contain numeric values.")
        else:
            validated[column] = numeric_values

    if invalid_columns:
        raise DataValidationError(
            "The input data contains invalid values.",
            invalid_columns=invalid_columns,
        )

    return validated


def predict_grades(model: PredictiveModel, input_data: pd.DataFrame) -> list[str]:
    """Validate input data and return grade labels from the trained model."""
    try:
        validated_data = validate_prediction_input(input_data)
        predictions = model.predict(validated_data)
    except DataValidationError:
        raise
    except Exception as exc:
        raise PredictionError(f"Model prediction failed: {exc}") from exc

    return [GRADE_LABELS.get(int(prediction), "Unknown") for prediction in predictions]


def predict_with_details(
    model: PredictiveModel,
    input_data: pd.DataFrame,
) -> list[PredictionResult]:
    """Return grade labels, risk levels, confidence, and class probabilities."""
    try:
        validated_data = validate_prediction_input(input_data)
        predictions = model.predict(validated_data)
        probability_rows = (
            model.predict_proba(validated_data)
            if hasattr(model, "predict_proba")
            else [None] * len(validated_data)
        )
    except DataValidationError:
        raise
    except Exception as exc:
        raise PredictionError(f"Model prediction failed: {exc}") from exc

    model_classes = getattr(model, "classes_", [])
    results: list[PredictionResult] = []

    for prediction, probability_row in zip(predictions, probability_rows):
        grade = GRADE_LABELS.get(int(prediction), "Unknown")
        probabilities: dict[str, float] = {}
        confidence: float | None = None

        if probability_row is not None:
            probabilities = {
                GRADE_LABELS.get(int(class_label), str(class_label)): float(probability)
                for class_label, probability in zip(model_classes, probability_row)
            }
            confidence = max(probabilities.values()) if probabilities else None

        results.append(
            PredictionResult(
                grade=grade,
                risk_level=get_risk_level(grade),
                confidence=confidence,
                probabilities=probabilities,
            )
        )

    return results


def get_risk_level(grade_label: str) -> str:
    """Map a predicted grade label to a simple academic risk category."""
    if grade_label in {"A", "B"}:
        return "Low"
    if grade_label == "C":
        return "Medium"
    return "High"


def get_feature_importance(model: PredictiveModel) -> pd.DataFrame:
    """Return model feature importance values as a sorted dataframe."""
    if not hasattr(model, "feature_importances_"):
        raise PredictionError("This model does not expose feature importance values.")

    importances = list(model.feature_importances_)
    if len(importances) != len(FEATURE_COLUMNS):
        raise PredictionError("Feature importance length does not match feature columns.")

    importance_df = pd.DataFrame(
        {
            "Feature": [
                FEATURE_DISPLAY_NAMES.get(column, column)
                for column in FEATURE_COLUMNS
            ],
            "Importance": importances,
        }
    )
    return importance_df.sort_values("Importance", ascending=False)


def calculate_model_accuracy(
    model: PredictiveModel,
    dataset: pd.DataFrame | None,
) -> float | None:
    """Calculate model accuracy on available labeled project data."""
    if dataset is None or TARGET_COLUMN not in dataset.columns:
        return None

    try:
        features = validate_prediction_input(dataset)
        target = dataset[TARGET_COLUMN]
        return float(model.score(features, target))
    except Exception:
        return None


def build_batch_template() -> pd.DataFrame:
    """Create a sample CSV template for batch prediction uploads."""
    return pd.DataFrame(
        [
            {
                "StudentID": 1001,
                "Age": 16,
                "Gender": 0,
                "Ethnicity": 0,
                "ParentalEducation": 2,
                "StudyTimeWeekly": 10.5,
                "Absences": 2,
                "Tutoring": 1,
                "ParentalSupport": 3,
                "Extracurricular": 1,
                "Sports": 0,
                "Music": 1,
                "Volunteering": 0,
            }
        ]
    )
