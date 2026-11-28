from pathlib import Path

import pytest

from amzseg import data, features

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "raw" / "amazon_customer_data.csv"


@pytest.fixture(scope="session")
def raw_df():
    return data.load_raw(CSV)


@pytest.fixture(scope="session")
def clean_df(raw_df):
    return data.clean(raw_df)


@pytest.fixture(scope="session")
def Z(clean_df):
    cols = ["log_spend", "log_orders", "log_aov", "return_rate",
            "avg_review_score", "log_wishlist", "browsing_min"]
    z, _ = features.scale(features.build_features(clean_df)[cols])
    return z
