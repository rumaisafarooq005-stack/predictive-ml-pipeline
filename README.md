# Predictive Modeling Using Machine Learning

## Project Overview
This project builds supervised machine-learning models to predict student academic outcomes.

It contains two prediction tasks:

1. **Regression:** predict a student's final score.
2. **Classification:** predict whether the student will pass or fail.

## Algorithms Used
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Dataset
The dataset is self-contained and generated for educational use. It includes:
- study hours
- attendance
- assignment score
- previous score
- sleep hours
- quiz average
- extracurricular participation
- final score
- pass/fail outcome (60+ final score = Pass)

## Evaluation Metrics

### Regression
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

### Classification
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

## Project Structure

```text
Predictive_Modeling_ML/
├── Predictive_Modeling_ML.ipynb
├── predictive_modeling.py
├── student_performance_dataset.csv
├── requirements.txt
├── README.md
└── outputs/
    ├── actual_vs_predicted.png
    ├── residual_plot.png
    ├── confusion_matrix.png
    ├── roc_curves.png
    ├── feature_importance.png
    ├── regression_results.csv
    └── classification_results.csv
```

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Python script
```bash
python predictive_modeling.py
```

### 3. Or open the notebook
```bash
jupyter notebook Predictive_Modeling_ML.ipynb
```

## Learning Outcomes
After completing this project, you will understand:
- supervised learning
- regression vs classification
- train/test splitting
- model comparison
- model evaluation
- confusion matrices
- ROC curves and AUC
- feature importance
- making predictions on new data

## Future Improvements
- Use a real-world public dataset.
- Add GridSearchCV and cross-validation.
- Tune model hyperparameters.
- Add SHAP explainability.
- Build a Streamlit dashboard.
- Deploy the model as a web application.
