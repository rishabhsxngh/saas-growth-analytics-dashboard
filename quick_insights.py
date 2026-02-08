from __future__ import annotations

import pandas as pd

def quick_insights(customers_df: pd.DataFrame, mrr_df: pd.DataFrame) -> dict:
    paid = mrr_df[mrr_df["mrr"] > 0].copy()
    if paid.empty:
        return {"error": "No paid rows found"}

    churn_events = mrr_df[mrr_df["is_churned"]].groupby(["company", "month"])["customer_id"].nunique()
    paid_customers = paid.groupby(["company", "month"])["customer_id"].nunique()
    churn_rate = (churn_events / paid_customers).fillna(0.0)

    mrr_by_month = mrr_df.groupby(["company", "month"])["mrr"].sum()
    latest_month = mrr_df["month"].max()

    first_paid = customers_df[customers_df["became_paid"]].copy()
    new_paid = first_paid.groupby(["company", "first_paid_month"])["customer_id"].nunique()
    cac_spend = mrr_df[mrr_df["acq_cost"] > 0].groupby(["company", "month"])["acq_cost"].sum()
    cac = (cac_spend / new_paid).replace([float("inf")], pd.NA)

    out = {}
    for c in sorted(mrr_df["company"].unique()):
        out[c] = {
            "latest_month": str(latest_month.date()),
            "latest_mrr": float(mrr_by_month.get((c, latest_month), 0.0)),
            "avg_monthly_churn_rate": float(churn_rate.loc[c].mean()) if c in churn_rate.index.get_level_values(0) else None,
            "avg_cac": float(cac.loc[c].mean()) if c in cac.index.get_level_values(0) else None,
        }
    return out
