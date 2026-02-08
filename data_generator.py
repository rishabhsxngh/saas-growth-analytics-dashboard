from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Tuple

COMPANIES = ["Stripe", "Notion", "Figma", "Datadog", "Snowflake", "HubSpot"]
PLAN_TIERS = ["Free", "Starter", "Pro", "Business", "Enterprise"]
CHANNELS = ["Organic", "Paid Search", "Sales", "Partner", "Referral", "Content"]

@dataclass
class CompanyProfile:
    name: str
    plg_strength: float
    enterprise_strength: float
    base_price: float
    churn_base: float
    activation_base: float
    referral_base: float

def _profiles() -> Dict[str, CompanyProfile]:
    return {
        "Stripe": CompanyProfile("Stripe", 0.55, 0.70, 220, 0.030, 0.55, 0.10),
        "Notion": CompanyProfile("Notion", 0.85, 0.40, 110, 0.040, 0.62, 0.18),
        "Figma": CompanyProfile("Figma", 0.80, 0.55, 140, 0.035, 0.60, 0.16),
        "Datadog": CompanyProfile("Datadog", 0.45, 0.85, 320, 0.025, 0.52, 0.08),
        "Snowflake": CompanyProfile("Snowflake", 0.35, 0.90, 380, 0.020, 0.48, 0.06),
        "HubSpot": CompanyProfile("HubSpot", 0.70, 0.60, 180, 0.032, 0.58, 0.12),
    }

def _month_starts(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(pd.to_datetime(start), pd.to_datetime(end), freq="MS")

def _tier_price_multiplier(tier: str) -> float:
    return {"Free": 0.0, "Starter": 0.65, "Pro": 1.00, "Business": 1.60, "Enterprise": 2.50}[tier]

def _sales_cost_multiplier(tier: str) -> float:
    return {"Free": 0.05, "Starter": 0.35, "Pro": 0.55, "Business": 0.90, "Enterprise": 1.35}[tier]

def _assign_tier(rng: np.random.Generator, prof: CompanyProfile) -> str:
    probs = np.array([0.55, 0.22, 0.14, 0.07, 0.02], dtype=float)
    shift = prof.enterprise_strength - 0.5
    probs = probs + shift * np.array([-0.12, -0.04, 0.04, 0.07, 0.05])
    probs = np.clip(probs, 0.01, None)
    probs = probs / probs.sum()
    return rng.choice(PLAN_TIERS, p=probs)

def generate_saas_data(
    start: str = "2024-01-01",
    end: str = "2025-12-01",
    customers_per_company: int = 1800,
    seed: int = 7,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns:
      customers_df: one row per customer
      events_df: signup/activation/paid events (month granularity)
      mrr_df: customer-month panel with MRR and churn/expansion flags
    """
    rng = np.random.default_rng(seed)
    profiles = _profiles()
    months = _month_starts(start, end)
    n_months = len(months)

    customers_rows = []
    events_rows = []
    mrr_rows = []

    channel_base = np.array([0.32, 0.22, 0.14, 0.10, 0.14, 0.08], dtype=float)

    for company in COMPANIES:
        prof = profiles[company]

        mix = channel_base.copy()
        mix += (prof.plg_strength - 0.5) * np.array([0.06, -0.02, -0.06, -0.01, 0.03, 0.00])
        mix += (prof.enterprise_strength - 0.5) * np.array([-0.04, -0.02, 0.10, 0.03, -0.02, -0.05])
        mix = np.clip(mix, 0.02, None)
        mix = mix / mix.sum()

        base_weights = np.linspace(0.8, 1.2, n_months)
        growth_boost = 0.35 * (prof.plg_strength + prof.enterprise_strength - 1.0)
        weights = base_weights * (1 + growth_boost * np.linspace(0.0, 1.0, n_months))
        weights = weights / weights.sum()

        for i in range(customers_per_company):
            cust_id = f"{company[:2].upper()}_{i:05d}"
            signup_month = rng.choice(months, p=weights)
            channel = rng.choice(CHANNELS, p=mix)
            tier = _assign_tier(rng, prof)

            activation_p = np.clip(
                prof.activation_base + 0.06 * (tier != "Free") + 0.05 * (channel == "Referral"),
                0.08,
                0.95,
            )
            activated = rng.random() < activation_p
            activation_month = signup_month + pd.offsets.MonthBegin(int(rng.choice([0, 1], p=[0.75, 0.25]))) if activated else pd.NaT

            paid_base = 0.18 + 0.18 * prof.plg_strength + 0.12 * prof.enterprise_strength
            paid_boost = 0.10 * (tier in ["Pro", "Business", "Enterprise"]) + 0.05 * (channel in ["Sales", "Partner"])
            paid_p = np.clip(paid_base + paid_boost - (0.10 if tier == "Free" else 0.0), 0.02, 0.92)
            became_paid = activated and (rng.random() < paid_p)
            first_paid_month = (
                signup_month + pd.offsets.MonthBegin(int(rng.choice([0, 1, 2], p=[0.55, 0.30, 0.15])))
                if became_paid
                else pd.NaT
            )

            customers_rows.append(
                {
                    "company": company,
                    "customer_id": cust_id,
                    "signup_month": pd.Timestamp(signup_month),
                    "channel": channel,
                    "plan_tier": tier,
                    "activated": bool(activated),
                    "activation_month": pd.Timestamp(activation_month) if activated else pd.NaT,
                    "became_paid": bool(became_paid),
                    "first_paid_month": pd.Timestamp(first_paid_month) if became_paid else pd.NaT,
                }
            )

            events_rows.append({"company": company, "customer_id": cust_id, "event": "signup", "event_month": pd.Timestamp(signup_month)})
            if activated:
                events_rows.append({"company": company, "customer_id": cust_id, "event": "activation", "event_month": pd.Timestamp(activation_month)})
            if became_paid:
                events_rows.append({"company": company, "customer_id": cust_id, "event": "paid", "event_month": pd.Timestamp(first_paid_month)})

            if not became_paid:
                for m in months[months >= signup_month]:
                    mrr_rows.append(
                        {
                            "company": company,
                            "customer_id": cust_id,
                            "month": pd.Timestamp(m),
                            "mrr": 0.0,
                            "is_paid": False,
                            "is_churned": False,
                            "is_expansion": False,
                            "acq_cost": float(rng.lognormal(mean=3.2, sigma=0.5) * (1.0 if channel != "Sales" else 1.7)),
                            "support_cost": 0.5 + 0.2 * (prof.enterprise_strength),
                            "events": 0,
                        }
                    )
                continue

            churn_rate = np.clip(
                prof.churn_base + (0.012 if channel == "Paid Search" else 0.0) - (0.008 if channel == "Sales" else 0.0),
                0.005,
                0.12,
            )
            expand_p = np.clip(0.05 + 0.06 * prof.enterprise_strength + 0.02 * (tier in ["Business", "Enterprise"]), 0.02, 0.30)

            base_mrr = prof.base_price * _tier_price_multiplier(tier)
            base_mrr *= float(rng.lognormal(mean=0.0, sigma=0.35))

            churned = False
            current_mrr = float(max(base_mrr, 20.0))
            acq_cost = float(rng.lognormal(mean=4.4, sigma=0.55) * (0.9 if channel != "Sales" else 1.7) * _sales_cost_multiplier(tier))
            support_cost = float((6.0 + 3.0 * prof.enterprise_strength) * _sales_cost_multiplier(tier))

            for m in months[months >= first_paid_month]:
                is_churned = False
                is_expansion = False

                if not churned:
                    if rng.random() < churn_rate:
                        churned = True
                        is_churned = True
                        current_mrr = 0.0
                    else:
                        if rng.random() < expand_p:
                            is_expansion = True
                            current_mrr *= float(1.0 + rng.uniform(0.05, 0.30))

                if churned:
                    events = int(rng.poisson(lam=1.0))
                else:
                    lam = 6.0 + 4.0 * prof.plg_strength + 2.0 * (tier in ["Business", "Enterprise"])
                    events = int(rng.poisson(lam=lam))

                mrr_rows.append(
                    {
                        "company": company,
                        "customer_id": cust_id,
                        "month": pd.Timestamp(m),
                        "mrr": float(current_mrr),
                        "is_paid": (not churned),
                        "is_churned": bool(is_churned),
                        "is_expansion": bool(is_expansion),
                        "acq_cost": acq_cost if m == first_paid_month else 0.0,
                        "support_cost": support_cost,
                        "events": events,
                    }
                )

    customers_df = pd.DataFrame(customers_rows)
    events_df = pd.DataFrame(events_rows)
    mrr_df = pd.DataFrame(mrr_rows)

    customers_df["signup_month"] = pd.to_datetime(customers_df["signup_month"])
    customers_df["activation_month"] = pd.to_datetime(customers_df["activation_month"])
    customers_df["first_paid_month"] = pd.to_datetime(customers_df["first_paid_month"])
    events_df["event_month"] = pd.to_datetime(events_df["event_month"])
    mrr_df["month"] = pd.to_datetime(mrr_df["month"])

    return customers_df, events_df, mrr_df

def save_parquet(customers_df: pd.DataFrame, events_df: pd.DataFrame, mrr_df: pd.DataFrame, out_dir: str = "data") -> None:
    import os
    os.makedirs(out_dir, exist_ok=True)
    customers_df.to_parquet(f"{out_dir}/customers.parquet", index=False)
    events_df.to_parquet(f"{out_dir}/events.parquet", index=False)
    mrr_df.to_parquet(f"{out_dir}/mrr.parquet", index=False)

if __name__ == "__main__":
    customers, events, mrr = generate_saas_data()
    print("customers", customers.shape, "events", events.shape, "mrr", mrr.shape)
    save_parquet(customers, events, mrr)
    print("Saved to ./data/*.parquet")
