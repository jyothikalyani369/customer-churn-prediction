"""
Customer Churn Prediction
-------------------------
Predicts whether a telecom customer will churn, using Pandas for data
cleaning and scikit-learn for modelling.

Run:  python churn_prediction.py
"""
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
DATA_PATH = Path("data/telco_churn.csv")
IMG = Path("images")
IMG.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(DATA_PATH)
print("Shape:", df.shape)
print("\nChurn counts:\n", df["Churn"].value_counts())
print("\nChurn rate: %.1f%%" % (100 * (df["Churn"] == "Yes").mean()))

# --------------------------------------------------------------- 2. Clean
# TotalCharges loads as text because some rows contain blank spaces.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
print("\nMissing TotalCharges:", int(df["TotalCharges"].isna().sum()))
# These rows are brand-new customers (tenure = 0), so their total is 0.
df["TotalCharges"] = df["TotalCharges"].fillna(0)

df = df.drop(columns=["customerID"])
df["Churn"] = (df["Churn"] == "Yes").astype(int)

# ------------------------------------------------------- 3. Visualisation
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
df.groupby("Contract")["Churn"].mean().mul(100).plot.bar(ax=axes[0], color="#2a6f97")
axes[0].set_title("Churn rate by contract type (%)")
axes[0].set_ylabel("Churn rate (%)")
axes[0].tick_params(axis="x", rotation=15)

df.boxplot(column="tenure", by="Churn", ax=axes[1])
axes[1].set_title("Tenure (months) by churn")
axes[1].set_xlabel("Churn (0 = stayed, 1 = left)")

df.boxplot(column="MonthlyCharges", by="Churn", ax=axes[2])
axes[2].set_title("Monthly charges by churn")
axes[2].set_xlabel("Churn (0 = stayed, 1 = left)")
plt.suptitle("")
plt.tight_layout()
plt.savefig(IMG / "eda_churn.png", dpi=130)
plt.close()

# ------------------------------------------------------------ 4. Split
X = df.drop(columns=["Churn"])
y = df["Churn"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

numeric = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
categorical = [c for c in X.columns if c not in numeric]

preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
])

# ------------------------------------------------------------- 5. Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, max_depth=10, class_weight="balanced",
        random_state=RANDOM_STATE, n_jobs=-1),
}

results, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    fitted[name] = (pipe, pred)
    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
    })
    print("\n=== %s ===" % name)
    print(classification_report(y_test, pred, target_names=["Stayed", "Churned"]))

res = pd.DataFrame(results).round(3)
print("\nModel comparison:\n", res.to_string(index=False))
res.to_csv("results.csv", index=False)

# ----------------------------------------------------- 6. Confusion matrix
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, (name, (_, pred)) in zip(axes, fitted.items()):
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Stayed", "Churned"], ax=ax, colorbar=False)
    ax.set_title(name)
plt.tight_layout()
plt.savefig(IMG / "confusion_matrices.png", dpi=130)
plt.close()

# ---------------------------------------------------- 7. Feature importance
rf_pipe = fitted["Random Forest"][0]
names = rf_pipe.named_steps["prep"].get_feature_names_out()
imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=names)
imp.index = [n.split("__", 1)[1] for n in imp.index]
top = imp.sort_values(ascending=False).head(10)
print("\nTop 10 features (Random Forest):\n", top.round(3).to_string())

plt.figure(figsize=(8, 5))
top[::-1].plot.barh(color="#2a6f97")
plt.title("Top 10 factors driving churn (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(IMG / "feature_importance.png", dpi=130)
plt.close()
print("\nSaved charts to images/ and metrics to results.csv")
