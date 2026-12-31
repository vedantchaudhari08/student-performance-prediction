import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

ROOT = Path(__file__).parent
FEATURES = [
    "study_hours_per_day",
    "attendance_percent",
    "previous_exam_score",
    "assignment_completion_percent",
    "sleep_hours_per_day",
]

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")
st.title("🎓 Student Performance Prediction System")
st.write("Predict an expected exam score with regression and a Pass/Fail outcome with classification.")

@st.cache_resource
def load_models():
    data = pd.read_csv(ROOT / "student_performance_dataset.csv")

    X = data[FEATURES]
    y_reg = data["final_exam_score"]
    y_cls = (data["result"] == "Pass").astype(int)

    reg = RandomForestRegressor(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42
    )

    reg.fit(X, y_reg)
    clf.fit(X, y_cls)

    return reg, clf

reg_model, clf_model = load_models()
