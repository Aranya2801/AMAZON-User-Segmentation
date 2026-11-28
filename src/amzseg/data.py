"""Loading, sanity checks and cleaning.

The raw file has a few rows that can't be real (more returns than orders,
spend with zero orders). I'd rather flag and handle them explicitly than let
them quietly push the clusters around.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LABEL = "customer_segment_label"
ID = "customer_id"

NUMERIC_COLS = [
    "age", "registration_year", "account_age_years", "total_orders",
    "total_spend_usd", "avg_order_value", "return_rate_pct", "num_returns",
    "unique_categories_browsed", "avg_review_score", "num_reviews_written",
    "wishlist_items", "avg_daily_browsing_min", "discount_usage_rate_pct",
    "coupon_redemptions", "subscription_services", "last_purchase_days_ago",
    "customer_lifetime_value", "churn_risk_score",
]
CATEGORICAL_COLS = [
    "gender", "region", "prime_status", "membership_tier", "top_category",
    "preferred_device", "preferred_payment", "satisfaction_rating",
]
REQUIRED_COLS = [ID, *NUMERIC_COLS, *CATEGORICAL_COLS]


def load_raw(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return df


@dataclass
class AuditResult:
    n_rows: int
    n_duplicate_ids: int
    n_missing: int
    issues: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "n_rows": self.n_rows,
            "n_duplicate_ids": self.n_duplicate_ids,
            "n_missing": self.n_missing,
            **self.issues,
        }


def audit(df: pd.DataFrame) -> AuditResult:
    """Count rows that break basic accounting rules."""
    orders = df["total_orders"]
    issues = {
        "returns_gt_orders": int((df["num_returns"] > orders).sum()),
        "zero_orders_with_spend": int(((orders == 0) & (df["total_spend_usd"] > 0)).sum()),
        "negative_values": int((df[NUMERIC_COLS] < 0).any(axis=1).sum()),
        "churn_score_out_of_range": int((~df["churn_risk_score"].between(0, 1)).sum()),
    }

    # derived columns should agree with what they're derived from
    aov = df["total_spend_usd"] / orders.replace(0, np.nan)
    issues["aov_mismatch"] = int(((aov - df["avg_order_value"]).abs() > 0.05).sum())

    return AuditResult(
        n_rows=len(df),
        n_duplicate_ids=int(df[ID].duplicated().sum()),
        n_missing=int(df.isna().sum().sum()),
        issues=issues,
    )


def clean(df: pd.DataFrame, drop_impossible_returns=True, repair_zero_order_spend=True):
    df = df.drop_duplicates(subset=ID).copy()

    if drop_impossible_returns:
        df = df[df["num_returns"] <= df["total_orders"]]

    if repair_zero_order_spend:
        # spend with 0 orders: the most plausible reading is a single order
        # that wasn't counted, so treat it as one order.
        mask = (df["total_orders"] == 0) & (df["total_spend_usd"] > 0)
        df.loc[mask, "total_orders"] = 1
        df.loc[mask, "avg_order_value"] = df.loc[mask, "total_spend_usd"]
        df.loc[mask, "return_rate_pct"] = 100 * df.loc[mask, "num_returns"]

    return df.reset_index(drop=True)
