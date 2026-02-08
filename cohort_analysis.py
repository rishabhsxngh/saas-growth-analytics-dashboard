from __future__ import annotations

import numpy as np
import pandas as pd

def _cohort_index(df: pd.DataFrame, cohort_col: str, month_col: str) -> pd.Series:
    """Month offset from cohort start (0,1,2,...)"""
    cohort = pd.to_datetime(df[cohort_col])
    month = pd.to_datetime(df[month_col])
    return (month.dt.year - cohort.dt.year) * 12 + (month.dt.month - cohort.dt.month)

def logo_retention_matrix(
    customers_df: pd.DataFrame,
    mrr_df: pd.DataFrame,
    company: str,
    max_months: int = 18,
) -> pd.DataFrame:
    """
    Logo retention for PAID customers: % of cohort still paid at month k.
    Cohort = first_paid_month.
    """
    base = customers_df[(customers_df["company"] == company) & (customers_df["became_paid"])].copy()
    if base.empty:
        return pd.DataFrame()

    panel = mrr_df[mrr_df["company"] == company].copy()
    panel = panel.merge(base[["customer_id", "first_paid_month"]], on="customer_id", how="inner")

    panel["cohort_month"] = pd.to_datetime(panel["first_paid_month"])
    panel["k"] = _cohort_index(panel, "cohort_month", "month")
    panel = panel[(panel["k"] >= 0) & (panel["k"] <= max_months)]

    # Active paid at month k means MRR > 0 that month
    panel["active"] = panel["mrr"] > 0

    cohort_sizes = panel[panel["k"] == 0].groupby("cohort_month")["customer_id"].nunique()
    active_counts = panel[panel["active"]].groupby(["cohort_month", "k"])["customer_id"].nunique()

    mat = active_counts.unstack("k").reindex(sorted(cohort_sizes.index))
    mat = mat.div(cohort_sizes, axis=0)
    return mat

def revenue_retention_matrix(
    customers_df: pd.DataFrame,
    mrr_df: pd.DataFrame,
    company: str,
    max_months: int = 18,
) -> pd.DataFrame:
    """
    Revenue retention for PAID cohorts: cohort revenue at month k / cohort revenue at k=0.
    Cohort = first_paid_month.
    """
    base = customers_df[(customers_df["company"] == company) & (customers_df["became_paid"])].copy()
    if base.empty:
        return pd.DataFrame()

    panel = mrr_df[mrr_df["company"] == company].copy()
    panel = panel.merge(base[["customer_id", "first_paid_month"]], on="customer_id", how="inner")

    panel["cohort_month"] = pd.to_datetime(panel["first_paid_month"])
    panel["k"] = _cohort_index(panel, "cohort_month", "month")
    panel = panel[(panel["k"] >= 0) & (panel["k"] <= max_months)]

    rev = panel.groupby(["cohort_month", "k"])["mrr"].sum().unstack("k").sort_index()
    denom = rev.get(0)
    if denom is None:
        return pd.DataFrame()
    return rev.div(denom, axis=0)

def latest_retention_summary(
    customers_df: pd.DataFrame,
    mrr_df: pd.DataFrame,
    company: str,
    k: int = 6,
) -> dict:
    logo = logo_retention_matrix(customers_df, mrr_df, company, max_months=max(k, 12))
    rev = revenue_retention_matrix(customers_df, mrr_df, company, max_months=max(k, 12))
    out = {"company": company, "k": k}

    if not logo.empty and k in logo.columns:
        out["logo_retention_k"] = float(np.nanmean(logo[k].values))
    else:
        out["logo_retention_k"] = None

    if not rev.empty and k in rev.columns:
        out["revenue_retention_k"] = float(np.nanmean(rev[k].values))
    else:
        out["revenue_retention_k"] = None

    return out
