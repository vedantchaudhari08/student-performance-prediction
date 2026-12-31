"""Train the regression and classification models from the included CSV dataset."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, accuracy_score, confusion_matrix

ROOT = Path(__file__).parent
df = pd.read_csv(ROOT / "student_performance_dataset.csv")
features = [
    "study_hours_per_day", "attendance_percent", "previous_exam_score",
    "assignment_completion_percent", "sleep_hours_per_day"
]
X = df[features]
y_reg = df["final_exam_score"]
y_cls = (df["result"] == "Pass").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.20, random_state=42
)
reg = RandomForestRegressor(
    n_estimators=250, max_depth=12, min_samples_leaf=2,
    random_state=42, n_jobs=-1
)
reg.fit(X_train, y_train)
reg_pred = reg.predict(X_test)

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_cls, test_size=0.20, random_state=42, stratify=y_cls
)
clf = RandomForestClassifier(
    n_estimators=250, max_depth=12, min_samples_leaf=2,
    random_state=42, n_jobs=-1
)
clf.fit(X_train_c, y_train_c)
cls_pred = clf.predict(X_test_c)

metrics = {
    "regression_mae": float(mean_absolute_error(y_test, reg_pred)),
    "regression_rmse": float(np.sqrt(mean_squared_error(y_test, reg_pred))),
    "regression_r2": float(r2_score(y_test, reg_pred)),
    "classification_accuracy": float(accuracy_score(y_test_c, cls_pred)),
    "classification_confusion_matrix": confusion_matrix(y_test_c, cls_pred).tolist()
}
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(reg, ROOT / "models" / "regression_model.joblib")
joblib.dump(clf, ROOT / "models" / "classification_model.joblib")
(ROOT / "models" / "metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
