"""How well can the provided segment label be recovered, and from what?

The old README reported 98.8% F1 for a random forest and presented it as a
result. On this data that number mostly says the label was generated from a
handful of columns. The experiments here make that explicit:

1. full model vs. a depth-3 decision tree (if a 3-level tree gets close,
   the label is basically a rule)
2. ablations: drop one feature group at a time
3. leakage check: satisfaction_rating alone
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

from .data import LABEL, NUMERIC_COLS

FEATURE_GROUPS = {
    "spend": ["total_spend_usd", "avg_order_value", "customer_lifetime_value"],
    "orders": ["total_orders"],
    "returns": ["return_rate_pct", "num_returns"],
    "engagement": ["avg_daily_browsing_min", "wishlist_items"],
    "reviews": ["avg_review_score"],
}


def _numeric_model(name, seed):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)
    if name == "hist_gb":
        return HistGradientBoostingClassifier(random_state=seed)
    if name == "tree_depth3":
        return DecisionTreeClassifier(max_depth=3, random_state=seed)
    raise ValueError(name)


def _cv_f1(model, X, y, folds, seed):
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    s = cross_val_score(model, X, y, cv=cv, scoring="f1_macro", n_jobs=1)
    return s.mean(), s.std()


def model_comparison(df, folds=5, seed=42) -> pd.DataFrame:
    X, y = df[NUMERIC_COLS], df[LABEL]
    rows = []
    for name in ["logreg", "random_forest", "hist_gb", "tree_depth3"]:
        m, s = _cv_f1(_numeric_model(name, seed), X, y, folds, seed)
        rows.append({"model": name, "f1_macro_mean": m, "f1_macro_std": s})

    # majority-class baseline so the numbers above have a floor to compare to
    maj = y.value_counts(normalize=True).iloc[0]
    rows.append({"model": "majority_class", "f1_macro_mean": 2 * maj / (1 + maj) / y.nunique(),
                 "f1_macro_std": 0.0})
    return pd.DataFrame(rows)


def ablation(df, folds=5, seed=42) -> pd.DataFrame:
    y = df[LABEL]
    rows = []
    base, _ = _cv_f1(_numeric_model("random_forest", seed), df[NUMERIC_COLS], y, folds, seed)
    rows.append({"dropped": "(none)", "f1_macro": base, "delta": 0.0})
    for group, cols in FEATURE_GROUPS.items():
        keep = [c for c in NUMERIC_COLS if c not in cols]
        m, _ = _cv_f1(_numeric_model("random_forest", seed), df[keep], y, folds, seed)
        rows.append({"dropped": group, "f1_macro": m, "delta": m - base})

    # the opposite: only the columns the signal audit says are noise
    noise = ["age", "registration_year", "account_age_years", "unique_categories_browsed",
             "num_reviews_written", "discount_usage_rate_pct", "coupon_redemptions",
             "subscription_services", "last_purchase_days_ago", "churn_risk_score"]
    m, _ = _cv_f1(_numeric_model("random_forest", seed), df[noise], y, folds, seed)
    rows.append({"dropped": "only the 10 flat columns", "f1_macro": m, "delta": m - base})
    return pd.DataFrame(rows)


def satisfaction_leak(df, folds=5, seed=42) -> float:
    """F1 from satisfaction_rating alone. It's a survey answer that partly
    encodes the segment (e.g. 'Very Dissatisfied' only occurs in Inactive)."""
    pre = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), ["satisfaction_rating"])])
    model = make_pipeline(pre, LogisticRegression(max_iter=1000))
    m, _ = _cv_f1(model, df[["satisfaction_rating"]], df[LABEL], folds, seed)
    return m


def shallow_tree_rules(df, seed=42) -> str:
    tree = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(df[NUMERIC_COLS], df[LABEL])
    return export_text(tree, feature_names=NUMERIC_COLS, decimals=1)


def feature_importance(df, seed=42) -> pd.Series:
    """Permutation importance on a held-out split (impurity importance is biased
    toward high-cardinality continuous columns, which is all of them here)."""
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import train_test_split

    X, y = df[NUMERIC_COLS], df[LABEL]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    rf = _numeric_model("random_forest", seed).fit(Xtr, ytr)
    r = permutation_importance(rf, Xte, yte, n_repeats=10, random_state=seed, scoring="f1_macro")
    return pd.Series(r.importances_mean, index=NUMERIC_COLS).sort_values(ascending=False)
