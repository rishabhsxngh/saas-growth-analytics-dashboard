from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cohort_analysis import logo_retention_matrix, revenue_retention_matrix, latest_retention_summary
from funnel_analysis import funnel_rates
from revenue_analytics import mrr_by_month, mrr_waterfall, nrr_for_month
from predictive_analytics import build_churn_model
from quick_insights import quick_insights

st.set_page_config(page_title="SaaS Growth Analytics Dashboard", layout="wide")

@st.cache_data
def load_data():
    customers = pd.read_parquet("data/customers.parquet")
    events = pd.read_parquet("data/events.parquet")
    mrr = pd.read_parquet("data/mrr.parquet")
    return customers, events, mrr

customers_df, events_df, mrr_df = load_data()

st.title("SaaS Growth Analytics Portfolio Dashboard")
st.caption("Synthetic dataset across Stripe, Notion, Figma, Datadog, Snowflake, HubSpot.")

companies = sorted(customers_df["company"].unique().tolist())
company = st.sidebar.selectbox("Company", ["All"] + companies, index=0)

if company == "All":
    cdf = customers_df
    mdf = mrr_df
else:
    cdf = customers_df[customers_df["company"] == company].copy()
    mdf = mrr_df[mrr_df["company"] == company].copy()

# ---- Executive Summary ----
st.subheader("Executive Summary")

ins = quick_insights(cdf if company != "All" else customers_df, mdf if company != "All" else mrr_df)

col1, col2, col3, col4 = st.columns(4)
if company != "All":
    col1.metric("Latest Month", ins[company]["latest_month"])
    col2.metric("Latest MRR", f"${ins[company]['latest_mrr']:,.0f}")
    churn = ins[company]["avg_monthly_churn_rate"]
    col3.metric("Avg Monthly Churn", f"{churn*100:.2f}%" if churn is not None else "n/a")
    cac = ins[company]["avg_cac"]
    col4.metric("Avg CAC (approx)", f"${cac:,.0f}" if cac is not None else "n/a")
else:
    latest_month = mrr_df["month"].max()
    latest_mrr = mrr_df[mrr_df["month"] == latest_month].groupby("company")["mrr"].sum().sum()
    col1.metric("Latest Month", str(latest_month.date()))
    col2.metric("Total Latest MRR", f"${latest_mrr:,.0f}")
    col3.metric("Companies", str(len(companies)))
    col4.metric("Rows (mrr panel)", f"{len(mrr_df):,}")

# ---- MRR Trend ----
st.subheader("MRR Trend")
mrr_month = mrr_by_month(mrr_df if company == "All" else mdf, company=None if company == "All" else company)
fig = px.line(mrr_month, x="month", y="mrr", color="company" if company == "All" else None)
st.plotly_chart(fig, use_container_width=True)

# ---- Cohort Analysis ----
st.subheader("Cohort Analysis (Paid cohorts)")
if company == "All":
    st.info("Select a company to view cohort matrices.")
else:
    max_k = st.slider("Max cohort months", 6, 24, 18, step=1)
    logo = logo_retention_matrix(customers_df, mrr_df, company, max_months=max_k)
    rev = revenue_retention_matrix(customers_df, mrr_df, company, max_months=max_k)

    c1, c2 = st.columns(2)

    if not logo.empty:
        logo_fig = px.imshow(
            logo.round(3),
            aspect="auto",
            labels=dict(x="Months since conversion", y="Cohort (first paid month)", color="Logo Retention"),
        )
        c1.plotly_chart(logo_fig, use_container_width=True)
    else:
        c1.warning("No logo retention available.")

    if not rev.empty:
        rev_fig = px.imshow(
            rev.round(3),
            aspect="auto",
            labels=dict(x="Months since conversion", y="Cohort (first paid month)", color="Revenue Retention"),
        )
        c2.plotly_chart(rev_fig, use_container_width=True)
    else:
        c2.warning("No revenue retention available.")

    summ = latest_retention_summary(customers_df, mrr_df, company, k=6)
    st.write(
        f"**6-month logo retention (avg across cohorts):** {summ['logo_retention_k']*100:.1f}%  \n"
        f"**6-month revenue retention (avg across cohorts):** {summ['revenue_retention_k']*100:.1f}%"
        if summ["logo_retention_k"] is not None and summ["revenue_retention_k"] is not None
        else "Retention summary unavailable."
    )

# ---- Funnel ----
st.subheader("Funnel Analysis (Signup → Activation → Paid)")
fr = funnel_rates(customers_df, company=None if company == "All" else company)
st.dataframe(fr, use_container_width=True, hide_index=True)

# ---- Revenue Waterfall + NRR ----
st.subheader("Revenue Deep Dive (MRR Waterfall + NRR)")
if company == "All":
    st.info("Select a company to view the waterfall and NRR.")
else:
    months = sorted(mdf["month"].unique().tolist())
    pick = st.selectbox("Month (waterfall vs previous month)", months, index=max(1, len(months)-1))
    wf = mrr_waterfall(mrr_df, company, pd.Timestamp(pick))
    nrr = nrr_for_month(mrr_df, company, pd.Timestamp(pick))

    c1, c2 = st.columns(2)
    bar = px.bar(wf, x="component", y="amount")
    c1.plotly_chart(bar, use_container_width=True)
    c2.metric("NRR (prev → month)", f"{nrr*100:.1f}%" if nrr is not None else "n/a")

# ---- Predictive ----
st.subheader("Predictive Analytics (Churn model)")
if company == "All":
    st.info("Select a company to train a churn model.")
else:
    res = build_churn_model(mrr_df, company)
    if "error" in res:
        st.warning(res["error"])
    else:
        st.metric("ROC AUC", f"{res['auc']:.3f}")
        st.write("Coefficients (higher = more churn risk):")
        st.json(res["coefficients"])
