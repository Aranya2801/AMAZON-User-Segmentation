"""Feature engineering + a quick check of which raw columns carry any signal."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

from .data import CATEGORICAL_COLS, LABEL, NUMERIC_COLS


def rfm_scores(df: pd.DataFrame, n_bins: int = 5) -> pd.DataFrame:
    """Classic quintile RFM. Recency is inverted so 5 = bought most recently.

    rank(method="first") avoids qcut failing on ties (lots of customers have
    the same order count).
    """
    def _q(s, reverse=False):
        r = s.rank(method="first")
        labels = list(range(n_bins, 0, -1)) if reverse else list(range(1, n_bins + 1))
        return pd.qcut(r, n_bins, labels=labels).astype(int)

    out = pd.DataFrame(index=df.index)
    out["R"] = _q(df["last_purchase_days_ago"], reverse=True)
    out["F"] = _q(df["total_orders"])
    out["M"] = _q(df["total_spend_usd"])
    out["rfm_code"] = out["R"].astype(str) + out["F"].astype(str) + out["M"].astype(str)
    out["rfm_sum"] = out[["R", "F", "M"]].sum(axis=1)
    return out


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=df.index)
    # spend, orders, AOV and wishlist are heavily right-skewed (spend skew ~1.7)
    # so log them, otherwise k-means mostly just splits on spend.
    f["log_spend"] = np.log1p(df["total_spend_usd"])
    f["log_orders"] = np.log1p(df["total_orders"])
    f["log_aov"] = np.log1p(df["avg_order_value"])
    f["log_wishlist"] = np.log1p(df["wishlist_items"])
    # return_rate_pct is in [0,100] after cleaning; keep it as a fraction
    f["return_rate"] = df["return_rate_pct"] / 100
    f["avg_review_score"] = df["avg_review_score"]
    f["browsing_min"] = df["avg_daily_browsing_min"]

    # kept for profiling / the dashboard, not used for clustering
    f["recency_days"] = df["last_purchase_days_ago"]
    f["discount_rate"] = df["discount_usage_rate_pct"] / 100
    f["spend_per_browse_min"] = df["total_spend_usd"] / (df["avg_daily_browsing_min"] + 1)
    f["clv_to_spend"] = df["customer_lifetime_value"] / df["total_spend_usd"].clip(lower=0.01)
    return f


def scale(X: pd.DataFrame):
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    return Z, scaler


def signal_audit(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """How much does each raw column tell us about the provided segment label?

    Numeric: Kruskal-Wallis H across segments + mutual information.
    Categorical: chi-square + Cramer's V.

    This is the reason half the columns are left out of clustering: they are
    flat across segments and only add noise to distance computations.
    """
    y = df[LABEL]
    rows = []

    mi = mutual_info_classif(df[NUMERIC_COLS], y, random_state=seed)
    for col, m in zip(NUMERIC_COLS, mi):
        groups = [g.values for _, g in df.groupby(LABEL)[col]]
        h, p = stats.kruskal(*groups)
        # epsilon-squared effect size for Kruskal-Wallis
        eps2 = h / (len(df) - 1)
        rows.append({"feature": col, "type": "numeric", "mutual_info": m,
                     "effect_size": eps2, "p_value": p})

    for col in CATEGORICAL_COLS:
        ct = pd.crosstab(df[col], y)
        chi2, p, _, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        rows.append({"feature": col, "type": "categorical", "mutual_info": np.nan,
                     "effect_size": v, "p_value": p})

    out = pd.DataFrame(rows)
    # Bonferroni over all tests we ran
    out["significant"] = out["p_value"] < 0.05 / len(out)
    return out.sort_values("effect_size", ascending=False).reset_index(drop=True)
