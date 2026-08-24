
"""
Predictive Modeling Using Machine Learning
Student Performance Prediction Project

This project demonstrates:
1. Regression: predict final_score
2. Classification: predict pass/fail
3. Train/test split
4. Linear Regression, Decision Tree, Random Forest
5. Logistic Regression for classification
6. Accuracy, precision, recall, F1, ROC-AUC
7. Confusion matrices, ROC curve, residual plot, feature importance
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
DATA_FILE = "student_performance_dataset.csv"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv(DATA_FILE)

features = [
    "study_hours", "attendance", "assignment_score",
    "previous_score", "sleep_hours", "quiz_avg",
    "extracurricular"
]

X = df[features]

# =========================================================
# PART A: REGRESSION - Predict final_score
# =========================================================
y_reg = df["final_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y_reg, test_size=0.20, random_state=RANDOM_STATE
)

regression_models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(
        max_depth=5, min_samples_leaf=5, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_leaf=3,
        random_state=RANDOM_STATE
    )
}

regression_results = []
reg_predictions = {}

for name, model in regression_models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    reg_predictions[name] = pred

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    regression_results.append({
        "Model": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2 Score": round(r2, 3)
    })

regression_results_df = pd.DataFrame(regression_results)
print("\n=== REGRESSION RESULTS ===")
print(regression_results_df.to_string(index=False))

# Best regression model = lowest RMSE
best_reg_name = regression_results_df.sort_values("RMSE").iloc[0]["Model"]
best_reg_pred = reg_predictions[best_reg_name]

# Actual vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, best_reg_pred, alpha=0.65)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], linestyle="--")
plt.xlabel("Actual Final Score")
plt.ylabel("Predicted Final Score")
plt.title(f"Actual vs Predicted - {best_reg_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "actual_vs_predicted.png"), dpi=160)
plt.close()

# Residual plot
residuals = y_test - best_reg_pred
plt.figure(figsize=(8, 6))
plt.scatter(best_reg_pred, residuals, alpha=0.65)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted Final Score")
plt.ylabel("Residual")
plt.title(f"Residual Plot - {best_reg_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "residual_plot.png"), dpi=160)
plt.close()

# =========================================================
# PART B: CLASSIFICATION - Predict pass/fail
# =========================================================
y_clf = df["pass_fail"]

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X, y_clf, test_size=0.20, random_state=RANDOM_STATE, stratify=y_clf
)

classification_models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    ]),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=5, random_state=RANDOM_STATE
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=3,
        random_state=RANDOM_STATE
    )
}

classification_results = []
roc_data = {}
clf_predictions = {}

for name, model in classification_models.items():
    model.fit(X_train_c, y_train_c)
    pred = model.predict(X_test_c)
    prob = model.predict_proba(X_test_c)[:, 1]

    clf_predictions[name] = pred
    fpr, tpr, _ = roc_curve(y_test_c, prob)
    auc = roc_auc_score(y_test_c, prob)
    roc_data[name] = (fpr, tpr, auc)

    classification_results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test_c, pred), 3),
        "Precision": round(precision_score(y_test_c, pred, zero_division=0), 3),
        "Recall": round(recall_score(y_test_c, pred, zero_division=0), 3),
        "F1 Score": round(f1_score(y_test_c, pred, zero_division=0), 3),
        "ROC-AUC": round(auc, 3)
    })

classification_results_df = pd.DataFrame(classification_results)
print("\n=== CLASSIFICATION RESULTS ===")
print(classification_results_df.to_string(index=False))

# Confusion matrix for best classifier by ROC-AUC
best_clf_name = classification_results_df.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
best_clf_pred = clf_predictions[best_clf_name]

cm = confusion_matrix(y_test_c, best_clf_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Fail", "Pass"])
disp.plot()
plt.title(f"Confusion Matrix - {best_clf_name}")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=160)
plt.close()

# ROC curve
plt.figure(figsize=(8, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Classification Models")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=160)
plt.close()

# Feature importance from Random Forest
rf_reg = regression_models["Random Forest"]
importance = pd.Series(
    rf_reg.feature_importances_, index=features
).sort_values(ascending=True)

plt.figure(figsize=(8, 6))
importance.plot(kind="barh")
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=160)
plt.close()

# Save result tables
regression_results_df.to_csv(os.path.join(OUTPUT_DIR, "regression_results.csv"), index=False)
classification_results_df.to_csv(os.path.join(OUTPUT_DIR, "classification_results.csv"), index=False)

# =========================================================
# PART C: Predict a new student's result
# =========================================================
new_student = pd.DataFrame([{
    "study_hours": 6.0,
    "attendance": 85.0,
    "assignment_score": 82.0,
    "previous_score": 76.0,
    "sleep_hours": 7.0,
    "quiz_avg": 80.0,
    "extracurricular": 1
}])

best_reg_model = regression_models[best_reg_name]
predicted_score = best_reg_model.predict(new_student)[0]

best_clf_model = classification_models[best_clf_name]
predicted_class = best_clf_model.predict(new_student)[0]
pass_probability = best_clf_model.predict_proba(new_student)[0, 1]

print("\n=== NEW STUDENT PREDICTION ===")
print(f"Predicted final score: {predicted_score:.2f}")
print(f"Predicted result: {'PASS' if predicted_class == 1 else 'FAIL'}")
print(f"Probability of passing: {pass_probability:.2%}")

print("\nProject completed successfully. Check the 'outputs' folder for visualizations.")
