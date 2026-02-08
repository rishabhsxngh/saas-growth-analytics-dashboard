from __future__ import annotations

import pandas as pd

def mrr_by_month(mrr_df: pd.DataFrame, company: str | None = None) -> pd.DataFrame:
    df = mrr_df.copy()
    if company is not None:
        df = df[df["company"] == company]
    out = df.groupby(["company", "month"], as_index=False)["mrr"].sum()
    out = out.sort_values(["company", "month"])
    return out

def mrr_waterfall(mrr_df: pd.DataFrame, company: str, month: pd.Timestamp) -> pd.DataFrame:
    """
    Decompose MRR change from prev month -> month into:
      - New
      - Expansion
      - Churn
      - Net (delta)
    Uses customer-level MRR diffs.
    """
    df = mrr_df[mrr_df["company"] == company].copy()
    month = pd.to_datetime(month)
    prev = month - pd.offsets.MonthBegin(1)

    cur = df[df["month"] == month][["customer_id", "mrr"]].rename(columns={"mrr": "mrr_cur"})
    prv = df[df["month"] == prev][["customer_id", "mrr"]].rename(columns={"mrr": "mrr_prev"})

    x = prv.merge(cur, on="customer_id", how="outer").fillna(0.0)
    x["diff"] = x["mrr_cur"] - x["mrr_prev"]

    new = x.loc[(x["mrr_prev"] == 0) & (x["mrr_cur"] > 0), "diff"].sum()
    expansion = x.loc[(x["mrr_prev"] > 0) & (x["mrr_cur"] > 0) & (x["diff"] > 0), "diff"].sum()
    churn = x.loc[(x["mrr_prev"] > 0) & (x["mrr_cur"] == 0), "diff"].sum()  # negative
    contraction = x.loc[(x["mrr_prev"] > 0) & (x["mrr_cur"] > 0) & (x["diff"] < 0), "diff"].sum()  # negative

    net = x["diff"].sum()

    return pd.DataFrame(
        {
            "component": ["New", "Expansion", "Contraction", "Churn", "Net Change"],
            "amount": [float(new), float(expansion), float(contraction), float(churn), float(net)],
        }
    )

def nrr_for_month(mrr_df: pd.DataFrame, company: str, month: pd.Timestamp) -> float | None:
    """
    Net Revenue Retention (NRR) from prev month to month:
      (Starting MRR + Expansion - Contraction - Churn) / Starting MRR
    Implemented via customer-level mrr diffs.
    """
    df = mrr_df[mrr_df["company"] == company].copy()
    month = pd.to_datetime(month)
    prev = month - pd.offsets.MonthBegin(1)

    cur = df[df["month"] == month][["customer_id", "mrr"]].rename(columns={"mrr": "mrr_cur"})
    prv = df[df["month"] == prev][["customer_id", "mrr"]].rename(columns={"mrr": "mrr_prev"})
    x = prv.merge(cur, on="customer_id", how="outer").fillna(0.0)

    start = x["mrr_prev"].sum()
    if start <= 0:
        return None

    # Only consider customers who existed last month (start > 0)
    existed = x[x["mrr_prev"] > 0].copy()
    existed["diff"] = existed["mrr_cur"] - existed["mrr_prev"]

    expansion = existed.loc[existed["diff"] > 0, "diff"].sum()
    contraction = (-existed.loc[existed["diff"] < 0, "diff"].sum())
    churn = existed.loc[existed["mrr_cur"] == 0, "mrr_prev"].sum()

    nrr = (start + expansion - contraction - churn) / start
    return float(nrr)
