
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier

# --------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

ROOT = Path(__file__).parent

FEATURES = [
    "study_hours_per_day",
    "attendance_percent",
    "previous_exam_score",
    "assignment_completion_percent",
    "sleep_hours_per_day"
]

st.title("🎓 Student Performance Prediction System")

st.write(
    "Predict student examination scores using Regression "
    "and predict Pass/Fail results using Classification."
)

st.divider()

# --------------------------------
# 2. LOAD DATASET
# --------------------------------

DATA_PATH = ROOT / "student_performance_dataset.csv"

if not DATA_PATH.exists():
    st.error(
        "Dataset not found! Upload student_performance_dataset.csv "
        "in the same GitHub folder as app.py."
    )
    st.stop()

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

try:
    df = load_data()
except Exception as e:
    st.error(f"Dataset loading error: {e}")
    st.stop()

required_columns = FEATURES + [
    "final_exam_score",
    "result"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    st.error(f"Missing dataset columns: {missing}")
    st.stop()

# --------------------------------
# 3. TRAIN MACHINE LEARNING MODELS
# --------------------------------

@st.cache_resource
def train_models(data):

    X = data[FEATURES]

    # Regression target
    y_reg = data["final_exam_score"]

    # Classification target
    y_cls = (
        data["result"]
        .astype(str)
        .str.strip()
        .str.lower()
        == "pass"
    ).astype(int)

    if y_cls.nunique() < 2:
        raise ValueError(
            "Classification dataset must contain both Pass and Fail records."
        )

    # Random Forest Regression
    reg_model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    # Random Forest Classification
    clf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    reg_model.fit(X, y_reg)
    clf_model.fit(X, y_cls)

    return reg_model, clf_model


try:
    with st.spinner("Training machine learning models..."):
        reg_model, clf_model = train_models(df)

    st.success("Both ML models loaded and trained successfully!")

except Exception as e:
    st.error(f"Model training error: {e}")
    st.stop()

st.divider()

# --------------------------------
# 4. STUDENT INPUT SECTION
# --------------------------------

st.header("📋 Enter Student Details")

col1, col2 = st.columns(2)

with col1:

    study = st.slider(
        "Study Hours Per Day",
        0.5, 8.0, 4.0, 0.5
    )

    attendance = st.slider(
        "Attendance Percentage",
        45, 100, 80
    )

    previous = st.slider(
        "Previous Exam Score",
        20, 95, 60
    )

with col2:

    assignments = st.slider(
        "Assignment Completion (%)",
        30, 100, 75
    )

    sleep = st.slider(
        "Sleep Hours Per Day",
        4.0, 9.5, 7.0, 0.5
    )

st.divider()

# --------------------------------
# 5. PREDICTION BUTTON
# --------------------------------

if st.button(
    "🔮 Predict Student Performance",
    type="primary",
    use_container_width=True
):

    student_data = pd.DataFrame(
        [{
            "study_hours_per_day": study,
            "attendance_percent": attendance,
            "previous_exam_score": previous,
            "assignment_completion_percent": assignments,
            "sleep_hours_per_day": sleep
        }],
        columns=FEATURES
    )

    # Regression prediction
    predicted_score = reg_model.predict(
        student_data
    )[0]

    predicted_score = max(
        0, min(100, float(predicted_score))
    )

    # Classification prediction
    predicted_result = clf_model.predict(
        student_data
    )[0]

    probabilities = clf_model.predict_proba(
        student_data
    )[0]

    pass_probability = float(
        probabilities[
            list(clf_model.classes_).index(1)
        ]
    )

    # --------------------------------
    # 6. DISPLAY RESULTS
    # --------------------------------

    st.header("📊 Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.metric(
            "Predicted Exam Score",
            f"{predicted_score:.2f} / 100"
        )

        st.progress(
            int(round(predicted_score))
        )

        st.caption(
            "Algorithm: Random Forest Regression"
        )

    with result_col2:

        result_text = (
            "PASS" if predicted_result == 1
            else "FAIL"
        )

        st.metric(
            "Predicted Student Result",
            result_text
        )

        st.write(
            f"Estimated probability of passing: "
            f"**{pass_probability:.1%}**"
        )

        st.caption(
            "Algorithm: Random Forest Classification"
        )

    if predicted_result == 1:
        st.success(
            "Congratulations! The model predicts that "
            "the student is likely to pass."
        )
    else:
        st.warning(
            "The model predicts that the student may be "
            "at risk of failing."
        )

# --------------------------------
# 7. PROJECT INFORMATION
# --------------------------------

st.divider()

st.header("ℹ️ About This Project")

st.write("""
This project uses two machine learning algorithms:

1. Random Forest Regression:
   Predicts the expected final examination score.

2. Random Forest Classification:
   Predicts whether the student will Pass or Fail.

Input features:
- Study hours
- Attendance
- Previous examination score
- Assignment completion
- Sleep hours

The included dataset is synthetically generated
for academic demonstration purposes.
Predictions are estimates and not official grades.
""")

st.divider()

st.caption(
    "RCA Project | Regression and Classification | "
    "Python | Scikit-learn | Streamlit"
)
