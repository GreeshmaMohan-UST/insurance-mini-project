"""Part A - Insurance Claim Prediction (classification).

Covers Tasks 1-4 of the brief: dataset understanding, EDA, preprocessing
(leakage-safe via a scikit-learn Pipeline), model training, predictions,
probabilities and evaluation. Figures and a metrics file are written to ./outputs_partA.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score,
                             roc_auc_score, RocCurveDisplay)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(r"C:\Users\290791\Documents\Greesh\Mini project\insurance2 (1).csv")
OUT = Path(__file__).resolve().parent / "outputs_partA"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42
TARGET = "insuranceclaim"
NUMERIC = ["age", "bmi", "children", "charges"]
BINARY = ["sex", "smoker"]          # already 0/1
NOMINAL = ["region"]                # 4 codes, no order -> one-hot

# ---------------- Task 1: dataset understanding ----------------
df = pd.read_csv(DATA)
print("=== First 5 records ===\n", df.head().to_string())
print("\n=== Last 5 records ===\n", df.tail().to_string())
print("\nRows, columns:", df.shape)
print("\nColumn names:", list(df.columns))
print("\nData types:\n", df.dtypes.to_string())
print("\nMissing values per column:\n", df.isna().sum().to_string())
print("\nExact duplicate rows:", int(df.duplicated().sum()))

print("\nTarget distribution:\n", df[TARGET].value_counts().to_string())
print("Target proportions:\n", df[TARGET].value_counts(normalize=True).round(4).to_string())

# ---------------- Task 2: EDA ----------------
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
sns.histplot(df["age"], bins=20, kde=True, ax=axes[0, 0], color="#1f6f78")
axes[0, 0].set_title("Age distribution")
sns.histplot(df["bmi"], bins=25, kde=True, ax=axes[0, 1], color="#1f6f78")
axes[0, 1].set_title("BMI distribution")
sns.histplot(df["charges"], bins=30, kde=True, ax=axes[1, 0], color="#1f6f78")
axes[1, 0].set_title("Charges distribution (right-skewed)")
counts = df[TARGET].value_counts().sort_index()
axes[1, 1].bar(["No claim (0)", "Claim (1)"], counts.values, color=["#9aa5ab", "#1f6f78"])
for i, v in enumerate(counts.values):
    axes[1, 1].text(i, v + 10, f"{v} ({v / len(df):.1%})", ha="center")
axes[1, 1].set_title("Insurance claim (target)")
plt.tight_layout()
plt.savefig(OUT / "eda_univariate.png", dpi=120)
plt.close()

# Bivariate look at the strongest signals (useful for the write-up)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
sns.boxplot(x=TARGET, y="charges", data=df, ax=axes[0], palette=["#9aa5ab", "#1f6f78"])
axes[0].set_title("Charges by claim")
sns.boxplot(x=TARGET, y="bmi", data=df, ax=axes[1], palette=["#9aa5ab", "#1f6f78"])
axes[1].set_title("BMI by claim")
sns.countplot(x="smoker", hue=TARGET, data=df, ax=axes[2], palette=["#9aa5ab", "#1f6f78"])
axes[2].set_title("Smoker vs claim")
plt.tight_layout()
plt.savefig(OUT / "eda_bivariate.png", dpi=120)
plt.close()

plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="BrBG", center=0)
plt.title("Correlation matrix")
plt.tight_layout()
plt.savefig(OUT / "eda_correlation.png", dpi=120)
plt.close()

# ---------------- Task 3: preprocessing (leakage-safe) ----------------
X = df.drop(columns=[TARGET])
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
print("\nTrain size:", X_train.shape, "Test size:", X_test.shape)

def build_preprocessor(scale: bool) -> ColumnTransformer:
    """Scaling and one-hot encoding are *fitted inside the Pipeline*, so during
    cross-validation and final fitting they only ever see training-fold data."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), NUMERIC),
        ("bin", "passthrough", BINARY),
        ("nom", OneHotEncoder(handle_unknown="ignore", drop="first"), NOMINAL),
    ])

# ---------------- Task 4: models ----------------
models = {
    "Logistic Regression": Pipeline([
        ("prep", build_preprocessor(scale=True)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("prep", build_preprocessor(scale=False)),  # trees do not need scaling
        ("clf", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                       random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
rows = []
fitted = {}
for name, pipe in models.items():
    cvres = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
    pipe.fit(X_train, y_train)                       # train on training set only
    y_pred = pipe.predict(X_test)                    # predictions
    y_proba = pipe.predict_proba(X_test)[:, 1]       # prediction probabilities
    fitted[name] = (pipe, y_pred, y_proba)
    rows.append({
        "model": name,
        "CV accuracy": cvres["test_accuracy"].mean(),
        "CV f1": cvres["test_f1"].mean(),
        "CV roc_auc": cvres["test_roc_auc"].mean(),
        "test accuracy": accuracy_score(y_test, y_pred),
        "test precision": precision_score(y_test, y_pred),
        "test recall": recall_score(y_test, y_pred),
        "test f1": f1_score(y_test, y_pred),
        "test roc_auc": roc_auc_score(y_test, y_proba),
    })

results = pd.DataFrame(rows).set_index("model").round(4)
print("\n=== Model comparison ===\n", results.to_string())
results.to_csv(OUT / "model_comparison.csv")

# Detailed report for each model + confusion matrices and ROC
fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 5))
for ax, (name, (pipe, y_pred, y_proba)) in zip(np.atleast_1d(axes), fitted.items()):
    print(f"\n--- {name}: classification report (test) ---")
    print(classification_report(y_test, y_pred, target_names=["No claim", "Claim"]))
    ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred),
                           display_labels=["No claim", "Claim"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name} - confusion matrix")
plt.tight_layout()
plt.savefig(OUT / "confusion_matrices.png", dpi=120)
plt.close()

fig, ax = plt.subplots(figsize=(6, 5))
for name, (_, _, y_proba) in fitted.items():
    RocCurveDisplay.from_predictions(y_test, y_proba, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_title("ROC curves (test set)")
plt.tight_layout()
plt.savefig(OUT / "roc_curves.png", dpi=120)
plt.close()

# Sample predictions with probabilities for the report
pred_df = X_test.copy()
pred_df["actual"] = y_test.values
for name, (_, y_pred, y_proba) in fitted.items():
    key = name.split()[0].lower()
    pred_df[f"{key}_pred"] = y_pred
    pred_df[f"{key}_prob_claim"] = y_proba.round(4)
pred_df.to_csv(OUT / "test_predictions.csv", index=False)

# Explain the preprocessing question with a demonstration of the leakage risk
leak_free_mean = X_train["charges"].mean()
print("\nScaler mean learned on TRAIN only:", round(leak_free_mean, 2))
print("Scaler mean if computed on FULL data (leaky):", round(X["charges"].mean(), 2))
print("Outputs written to:", OUT)
