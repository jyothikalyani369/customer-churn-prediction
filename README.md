# Customer Churn Prediction

Predicts whether a telecom customer will leave (churn) using Python, Pandas and scikit-learn.
The project cleans the data, explores what drives churn, trains two classifiers and compares them.

## Problem
Losing customers is expensive. If a company can flag customers who are likely to leave, it can
offer them a retention deal in time. This project builds a model that predicts churn
(Yes/No) from account and service information.

## Dataset
Telco Customer Churn (IBM sample dataset): 7,043 customers and 21 columns, including contract
type, tenure, monthly charges, internet service and the `Churn` label.
The file is in `data/telco_churn.csv`. Source: IBM telco-customer-churn sample data (also on Kaggle).
About 26.5% of customers churned, so the classes are imbalanced.

## Steps
1. **Load and explore** the data with Pandas (shape, churn rate).
2. **Clean:** `TotalCharges` loads as text because of blank values. I converted it to numbers and set the 11 blank rows (brand-new customers with tenure 0) to 0. Dropped `customerID`.
3. **Visualise** churn by contract type, tenure and monthly charges.
4. **Split** 80% train / 20% test, stratified so both sets keep the same churn rate.
5. **Preprocess** with a scikit-learn `ColumnTransformer`: scale numeric columns, one-hot encode categorical columns.
6. **Train two models:** Logistic Regression and Random Forest, both with `class_weight="balanced"` to handle the imbalance.
7. **Evaluate** with accuracy, precision, recall, F1 and confusion matrices.
8. **Explain** the model using Random Forest feature importance.

## Results (test set, 1,409 customers, `random_state=42`)

| Model | Accuracy | Precision (churn) | Recall (churn) | F1 (churn) |
|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 |
| Random Forest | 0.754 | 0.525 | 0.751 | 0.618 |

- Random Forest has slightly higher accuracy and F1. Logistic Regression catches slightly more churners (higher recall).
- For churn, **recall matters**: missing a customer who leaves costs more than sending an offer to one who would have stayed. The trade-off is lower precision, so about half of the flagged customers would not actually have left.
- Accuracy alone is misleading here, because always predicting "stayed" would already score about 73%.

### Main factors driving churn
- Month-to-month contract customers churn far more: **42.7%** vs 11.3% (one year) and 2.8% (two year).
- Short tenure: customers who churned had a median tenure of 10 months, vs 38 months for those who stayed.
- Other important features: total and monthly charges, no online security, no tech support, fiber optic internet and paying by electronic check.

![EDA](images/eda_churn.png)
![Confusion matrices](images/confusion_matrices.png)
![Feature importance](images/feature_importance.png)

## How to run
```bash
git clone https://github.com/jyothikalyani369/customer-churn-prediction.git
cd customer-churn-prediction
pip install -r requirements.txt
python churn_prediction.py
```
This prints the metrics and saves the charts in `images/` and the metrics in `results.csv`.

## Limitations and next steps
- No hyperparameter tuning yet (try `GridSearchCV`).
- Try Gradient Boosting or XGBoost, and adjust the decision threshold to trade precision against recall.
- Add cross-validation for a more stable estimate.
- Wrap the best model in a FastAPI endpoint that returns a churn probability.

## Tech stack
Python, Pandas, NumPy, scikit-learn, Matplotlib
