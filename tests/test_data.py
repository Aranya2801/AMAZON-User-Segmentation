import pandas as pd
import pytest

from amzseg import data


def test_raw_file_has_expected_shape(raw_df):
    assert raw_df.shape == (5000, 29)
    assert raw_df[data.ID].is_unique


def test_load_rejects_missing_columns(tmp_path):
    p = tmp_path / "bad.csv"
    pd.DataFrame({"customer_id": ["a"], "age": [30]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        data.load_raw(p)


def test_audit_finds_known_issues(raw_df):
    a = data.audit(raw_df)
    assert a.issues["returns_gt_orders"] == 211
    assert a.issues["zero_orders_with_spend"] == 227
    assert a.n_missing == 0


def test_clean_removes_impossible_rows(raw_df):
    df = data.clean(raw_df)
    assert (df["num_returns"] <= df["total_orders"]).all()
    assert not ((df["total_orders"] == 0) & (df["total_spend_usd"] > 0)).any()
    assert df["return_rate_pct"].between(0, 100).all()


def test_clean_keeps_aov_consistent(clean_df):
    aov = clean_df["total_spend_usd"] / clean_df["total_orders"]
    assert (aov - clean_df["avg_order_value"]).abs().max() < 0.05


def test_clean_does_not_touch_input(raw_df):
    before = raw_df.copy()
    data.clean(raw_df)
    pd.testing.assert_frame_equal(raw_df, before)
