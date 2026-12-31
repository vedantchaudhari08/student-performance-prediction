import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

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

reg_path = ROOT / "models" / "regression_model.joblib"
clf_path = ROOT / "models" / "classification_model.joblib"
if not reg_path.exists() or not clf_path.exists():
    st.error("Model files are missing. Keep the models folder beside app.py.")
    st.stop()

reg_model = joblib.load(reg_path)
clf_model = joblib.load(clf_path)

with st.sidebar:
    st.header("Student details")
    study = st.slider("Study hours per day", 0.5, 8.0, 4.0, 0.5)
    attendance = st.slider("Attendance (%)", 45, 100, 80)
    previous = st.slider("Previous exam score", 20, 95, 60)
    assignments = st.slider("Assignment completion (%)", 30, 100, 75)
    sleep = st.slider("Sleep hours per day", 4.0, 9.5, 7.0, 0.5)
    predict = st.button("Predict performance", type="primary", use_container_width=True)

st.subheader("Enter student information")
st.info("Adjust the values in the sidebar, then select **Predict performance**.")
if predict:
    row = pd.DataFrame([{
        "study_hours_per_day": study,
        "attendance_percent": attendance,
        "previous_exam_score": previous,
        "assignment_completion_percent": assignments,
        "sleep_hours_per_day": sleep,
    }], columns=FEATURES)

    predicted_score = float(reg_model.predict(row)[0])
    predicted_score = max(0.0, min(100.0, predicted_score))
    pass_prediction = int(clf_model.predict(row)[0])
    pass_probability = float(clf_model.predict_proba(row)[0][1])

    left, right = st.columns(2)
    with left:
        st.metric("Predicted examination score", f"{predicted_score:.1f} / 100")
        st.progress(int(round(predicted_score)))
        st.caption("Regression model: Random Forest Regressor")
    with right:
        st.metric("Predicted result", "PASS" if pass_prediction else "FAIL")
        st.write(f"Estimated probability of passing: **{pass_probability:.1%}**")
        st.caption("Classification model: Random Forest Classifier")

    if pass_prediction:
        st.success("The model predicts that the student is likely to pass.")
    else:
        st.warning("The model predicts that the student may be at risk of failing. Consider additional study and support.")

st.divider()
st.subheader("About this project")
st.write(
    "This academic demonstration uses a generated sample dataset. "
    "The models learn relationships between study hours, attendance, previous scores, "
    "assignment completion and sleep duration. Predictions are estimates, not official grades."
)
st.caption("Dataset: student_performance_dataset.csv | Models: Random Forest Regression and Classification")
