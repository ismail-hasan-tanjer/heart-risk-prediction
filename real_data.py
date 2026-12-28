"""Repeat the analysis on real patients: the UCI Heart Disease data (920 people, four hospitals).

Two tests: cross-validation inside the Cleveland hospital, then a model trained on
Cleveland and tested on the three other hospitals.

Usage: python real_data.py
Writes real_data_metrics.json and images/real_data.png.
"""
import json

import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.{}.data"
HOSPITALS = {"Cleveland": "cleveland", "Hungary": "hungarian",
             "Switzerland": "switzerland", "Long Beach VA": "va"}
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal", "num"]
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang"]
# slope, ca and thal are left out: they are mostly blank outside Cleveland.


def clean(df):
    """Mark impossible zeros as missing and reduce the diagnosis to yes/no."""
    df = df.copy()
    df[["chol", "trestbps"]] = df[["chol", "trestbps"]].replace(0, np.nan)
    df["disease"] = (df["num"] > 0).astype(int)
    return df


def load(name):
    return clean(pd.read_csv(URL.format(HOSPITALS[name]), names=COLUMNS, na_values="?"))


def build(model):
    return make_pipeline(make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                       StandardScaler()), NUMERIC),
        (make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                       OneHotEncoder(handle_unknown="ignore")), CATEGORICAL)), model)


def main():
    data = {name: load(name) for name in HOSPITALS}
    features = NUMERIC + CATEGORICAL
    home = data["Cleveland"]
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                random_state=SEED),
    }
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    report = {"patients": {k: len(v) for k, v in data.items()}, "cross_validation": {}}
    for name, model in models.items():
        s = cross_validate(build(model), home[features], home["disease"], cv=cv,
                           scoring=["accuracy", "recall", "roc_auc"])
        report["cross_validation"][name] = {
            m: float(s[f"test_{m}"].mean()) for m in ("accuracy", "recall", "roc_auc")}

    best = max(models, key=lambda n: report["cross_validation"][n]["roc_auc"])
    final = build(models[best]).fit(home[features], home["disease"])
    report["model_for_other_hospitals"] = best
    report["other_hospitals"] = {}

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    colors = {"Hungary": "#1d4ed8", "Switzerland": "#c2410c", "Long Beach VA": "#0f766e"}
    for name, color in colors.items():
        df = data[name]
        y, p = df["disease"], final.predict_proba(df[features])[:, 1]
        auc = roc_auc_score(y, p)
        report["other_hospitals"][name] = {
            "patients": len(df), "disease_rate": float(y.mean()), "roc_auc": float(auc),
            "accuracy": float(accuracy_score(y, p >= 0.5)),
            "always_majority_accuracy": float(max(y.mean(), 1 - y.mean())),
            "recall": float(recall_score(y, p >= 0.5)),
        }
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=color, label=f"{name} (AUC {auc:.2f})")
    ax.plot([0, 1], [0, 1], color="#64748b", linestyle="--", label="Random guess (AUC 0.50)")
    ax.set(xlabel="False alarm rate", ylabel="Share of patients with disease found",
           title="Trained in Cleveland, tested in other hospitals")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("images/real_data.png", dpi=150)

    with open("real_data_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
