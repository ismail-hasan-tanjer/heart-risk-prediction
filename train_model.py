"""Compare heart risk models with a simple rule that counts risk factors.

Usage: python train_model.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA = "heart_disease_risk_clean_dataset_.csv"
TARGET = "Heart_Risk"


def main():
    raw = pd.read_csv(DATA)
    # Identical rows could otherwise land in both the training and test sets.
    df = raw.drop_duplicates()
    X, y = df.drop(columns=TARGET), df[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    # Baseline: flag anyone with at least k yes/no risk factors, k chosen on training data.
    factors = [c for c in X.columns if c not in ("Age", "Gender")]
    train_count = X_train[factors].sum(axis=1)
    k = max(range(len(factors) + 1), key=lambda n: ((train_count >= n) == y_train).mean())
    rule_accuracy = float(((X_test[factors].sum(axis=1) >= k) == y_test).mean())

    models = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Random Forest": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=SEED),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_accuracy = {name: float(np.mean(cross_val_score(m, X_train, y_train, cv=cv)))
                   for name, m in models.items()}

    best = max(cv_accuracy, key=cv_accuracy.get)
    model = models[best].fit(X_train, y_train)
    pred = model.predict(X_test)
    report = {
        "rows": len(raw), "duplicates_removed": len(raw) - len(df), "test_rows": len(X_test),
        "counting_rule": {"factors": len(factors), "at_least": k, "test_accuracy": rule_accuracy},
        "cv_accuracy": cv_accuracy,
        "best_model": best,
        "test": {
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred),
            "recall": recall_score(y_test, pred),
            "roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
        },
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
