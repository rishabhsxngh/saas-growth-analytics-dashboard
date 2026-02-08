from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

def build_churn_model(mrr_df: pd.DataFrame, company: str) -> dict:
    df = mrr_df[mrr_df["company"] == company].copy()
    df = df[df["month"] < df["month"].max()].copy()

    if df["is_churned"].sum() < 30:
        return {"error": "Not enough churn events to train a model"}

    X = pd.DataFrame(
        {
            "log_mrr": np.log(df["mrr"].astype(float) + 1.0),
            "events": df["events"].astype(float),
            "support_cost": df["support_cost"].astype(float),
        }
    )
    y = df["is_churned"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, prob)

    coefs = dict(zip(X.columns, model.coef_[0].tolist()))
    return {"auc": float(auc), "coefficients": coefs}
