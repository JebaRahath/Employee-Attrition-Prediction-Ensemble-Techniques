# Employee Attrition Prediction Using Ensemble Techniques

## Overview

This project predicts whether an IBM employee is likely to leave the organization using four tree-based ensemble classifiers: Gradient Boosting, Random Forest, AdaBoost, and XGBoost. It follows a complete supervised machine-learning workflow, including dataset inspection, exploratory analysis, reproducible preprocessing, model training, test-set evaluation, and feature-importance analysis.

## Problem Statement

Employee turnover is costly because it involves recruitment, onboarding, and loss of institutional knowledge. The binary target is `Attrition`:

- `1` / `Yes`: the employee left the organization
- `0` / `No`: the employee remained

The primary model is `GradientBoostingClassifier`. `RandomForestClassifier`, `AdaBoostClassifier`, and `XGBClassifier` are comparative benchmark models.

## Objectives

- Profile and visualize employee attributes associated with attrition.
- Remove static identifiers and apply leakage-safe preprocessing.
- Train all four specified ensemble classifiers.
- Compare them using accuracy, precision, recall, F1-score, and ROC-AUC.
- Identify influential employee characteristics.
- Provide reproducible, portfolio-ready analysis.

## Dataset

The project uses `data/HR_Employee_Attrition.csv`. The dataset has 1,470 records and 35 columns. Inspection found no missing values and no duplicate rows. The target distribution is 1,233 retained employees (83.88%) and 237 leavers (16.12%), indicating class imbalance.

The `EmployeeCount`, `EmployeeNumber`, `StandardHours`, and `Over18` columns are removed before modeling. `EmployeeCount` and `StandardHours` are constants, while `EmployeeNumber` is an identifier and `Over18` is constant.

## Algorithms

1. Gradient Boosting Classifier (primary model)
2. Random Forest Classifier
3. AdaBoost Classifier
4. XGBoost Classifier

No additional algorithms or ensemble aggregation methods are used.

## Project Workflow

1. Import and inspect the dataset.
2. Analyze missing values, duplicates, types, target balance, and descriptive statistics.
3. Perform EDA for attrition and employee characteristics.
4. Remove static/identifier columns and encode `Attrition`.
5. Split stratified 80/20 train and test sets with random state 42.
6. Fit preprocessing only on training data using a `Pipeline` and `ColumnTransformer`.
7. Train four baseline ensemble models.
8. Evaluate all models on the unseen test set.
9. Compare metrics, confusion matrices, ROC curves, and feature importance.
10. Document conclusions and business implications.

## Preprocessing

Numeric features use median imputation and standard scaling. Categorical features use most-frequent imputation and one-hot encoding. Tree-based ensemble methods do not strictly require scaling, but scaling is applied consistently because the instructor reference requests feature scaling and it does not change the tree structure.

## Evaluation Metrics

- Accuracy
- Precision for the positive attrition class
- Recall for the positive attrition class
- F1-score for the positive attrition class
- ROC-AUC

Recall and F1-score are emphasized because failing to identify an employee who will leave can be more costly than a false alert.

## Key Findings

The executed 294-record test set produced the following benchmark:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 0.853741 | 0.642857 | 0.191489 | 0.295082 | 0.802825 |
| Random Forest | 0.836735 | 0.484848 | 0.340426 | 0.400000 | 0.791240 |
| AdaBoost | 0.850340 | 0.560000 | 0.297872 | 0.388889 | 0.797571 |
| XGBoost | 0.860544 | 0.714286 | 0.212766 | 0.327869 | 0.796968 |

**Random Forest** is the best model by F1-score (0.4000), with the highest recall among the four (0.3404). XGBoost has the highest accuracy (0.8605) and precision (0.7143), while Gradient Boosting has the highest ROC-AUC (0.8028). These results show that accuracy alone does not identify the strongest attrition detector.

Recall is low across all four models (0.1915–0.3404) in part because attrition is the minority class: only 16.12% of the full dataset, and 47 of 294 test records, are leavers. With the current default prediction threshold, every model misses many actual leavers; even the highest-recall Random Forest identifies about one third of the test-set leavers. The ROC-AUC results (0.7912–0.8028) indicate useful ranking signal across thresholds, but do not guarantee high recall at the current threshold. Threshold selection should be evaluated on validation data against intervention capacity and the costs of missed leavers versus false alerts.

Across the feature-importance rankings, `Age` and `TotalWorkingYears` appear in the top 10 for all four models. `MonthlyIncome`, `NumCompaniesWorked`, `EnvironmentSatisfaction`, and `YearsWithCurrManager` appear in the top 10 for at least three models. The interpretation should be correlational rather than causal.

## How to Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name employee-attrition
jupyter notebook
```

Open `notebooks/Employee_Attrition_Ensemble_Analysis.ipynb` and run all cells.

## Repository Structure

```text
Employee-Attrition-Prediction-Ensemble-Techniques/
├── data/
│   └── HR_Employee_Attrition.csv
├── notebooks/
│   └── Employee_Attrition_Ensemble_Analysis.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Conclusion

The notebook provides an end-to-end, reproducible benchmark of the four required ensemble classifiers. On this test split, Random Forest is best by F1-score (0.4000) and recall (0.3404), XGBoost has the highest accuracy (0.8605) and precision (0.7143), and Gradient Boosting has the highest ROC-AUC (0.8028). The low recall across models, alongside the 16.12% attrition rate, means the current predictions should not be used as automatic decisions; threshold choice and business costs require validation before operational use. Feature importance suggests associations, not causes.
