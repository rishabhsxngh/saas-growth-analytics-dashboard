from __future__ import annotations

import pandas as pd

def funnel_rates(customers_df: pd.DataFrame, company: str | None = None) -> pd.DataFrame:
    df = customers_df.copy()
    if company is not None:
        df = df[df["company"] == company]

    g = df.groupby(["company", "channel"], as_index=False).agg(
        signups=("customer_id", "nunique"),
        activated=("activated", "sum"),
        paid=("became_paid", "sum"),
    )

    g["activation_rate"] = g["activated"] / g["signups"]
    g["paid_rate_from_signup"] = g["paid"] / g["signups"]
    g["paid_rate_from_activation"] = g["paid"] / g["activated"].replace({0: pd.NA})
    return g.sort_values(["company", "signups"], ascending=[True, False])
