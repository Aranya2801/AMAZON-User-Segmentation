"""Small Streamlit front-end for the segmentation results.

    streamlit run app/dashboard.py

Needs `python -m amzseg.pipeline` to have been run first (it reads
data/processed/ and models/).
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "customers_segmented.csv"
MODEL = ROOT / "models" / "segmenter.joblib"
FIGS = ROOT / "reports" / "figures"

st.set_page_config(page_title="Customer segments", layout="wide")


@st.cache_data
def load():
    return pd.read_csv(DATA)


@st.cache_resource
def load_model():
    return joblib.load(MODEL)


if not DATA.exists() or not MODEL.exists():
    st.error("Run `python -m amzseg.pipeline` first, then reload this page.")
    st.stop()

df = load()
bundle = load_model()

st.sidebar.header("Filters")
regions = st.sidebar.multiselect("Region", sorted(df["region"].unique()))
prime = st.sidebar.radio("Prime", ["All", "Prime", "Non-Prime"], horizontal=True)
if regions:
    df = df[df["region"].isin(regions)]
if prime != "All":
    df = df[df["prime_status"] == prime]

tab_overview, tab_segment, tab_score, tab_method = st.tabs(
    ["Overview", "Segment drill-down", "Score a customer", "Method"])

with tab_overview:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(df):,}")
    c2.metric("Revenue", f"${df['total_spend_usd'].sum() / 1e6:.2f}M")
    c3.metric("Median orders", f"{df['total_orders'].median():.0f}")
    c4.metric("Prime share", f"{(df['prime_status'] == 'Prime').mean():.0%}")

    seg = df.groupby("cluster_name").agg(customers=("customer_id", "size"),
                                         revenue=("total_spend_usd", "sum")).reset_index()
    left, right = st.columns(2)
    left.plotly_chart(px.pie(seg, names="cluster_name", values="customers", hole=0.5,
                             title="Customers by segment"), width="stretch")
    right.plotly_chart(px.bar(seg.sort_values("revenue"), x="revenue", y="cluster_name",
                              orientation="h", title="Revenue by segment"),
                       width="stretch")

    sample = df.sample(min(len(df), 2000), random_state=0)
    st.plotly_chart(px.scatter(sample, x="total_orders", y="total_spend_usd", color="cluster_name",
                               log_y=True, opacity=0.6, title="Orders vs. spend (log scale)"),
                    width="stretch")

with tab_segment:
    name = st.selectbox("Segment", sorted(df["cluster_name"].unique()))
    d = df[df["cluster_name"] == name]
    cols = ["total_orders", "total_spend_usd", "avg_order_value", "return_rate_pct",
            "avg_review_score", "wishlist_items", "avg_daily_browsing_min"]
    comp = pd.DataFrame({name: d[cols].median(), "all customers": df[cols].median()})
    st.dataframe(comp.style.format("{:.1f}"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(d, x="preferred_device", title="Device"), width="stretch")
    b.plotly_chart(px.histogram(d, x="top_category", title="Top category"), width="stretch")

with tab_score:
    st.write("Enter a customer's numbers and the saved model assigns a segment.")
    with st.form("score"):
        a, b, c = st.columns(3)
        orders = a.number_input("Total orders", 0, 500, 12)
        spend = a.number_input("Total spend (USD)", 0.0, 50000.0, 600.0)
        returns = b.number_input("Returned orders", 0, 500, 1)
        review = b.slider("Avg review score", 1.0, 5.0, 3.5, 0.1)
        wishlist = c.number_input("Wishlist items", 0, 500, 15)
        browse = c.number_input("Daily browsing (min)", 0, 600, 60)
        go = st.form_submit_button("Assign segment")
    if go:
        if returns > max(orders, 1):
            st.warning("Returns can't exceed orders.")
        else:
            o = max(orders, 1)
            row = pd.DataFrame([{
                "log_spend": np.log1p(spend), "log_orders": np.log1p(o),
                "log_aov": np.log1p(spend / o), "return_rate": returns / o,
                "avg_review_score": review, "log_wishlist": np.log1p(wishlist),
                "browsing_min": browse,
            }])[bundle["columns"]]
            cid = int(bundle["model"].predict(bundle["scaler"].transform(row))[0])
            st.success(f"Segment: **{bundle['names'][cid]}**")

with tab_method:
    st.markdown("Full write-up: `reports/REPORT.md`. Key figures:")
    for f in ["02_k_selection.png", "03_stability_null.png", "06_cluster_vs_label.png"]:
        if (FIGS / f).exists():
            st.image(str(FIGS / f))
