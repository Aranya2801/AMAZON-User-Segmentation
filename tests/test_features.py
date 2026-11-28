import numpy as np

from amzseg import features


def test_rfm_scores_are_1_to_5(clean_df):
    rfm = features.rfm_scores(clean_df)
    for c in "RFM":
        assert set(rfm[c].unique()) == {1, 2, 3, 4, 5}
    assert rfm["rfm_sum"].between(3, 15).all()


def test_recency_score_is_inverted(clean_df):
    rfm = features.rfm_scores(clean_df)
    most_recent = clean_df["last_purchase_days_ago"].idxmin()
    assert rfm.loc[most_recent, "R"] == 5


def test_build_features_no_nans(clean_df):
    f = features.build_features(clean_df)
    assert not f.isna().any().any()
    assert np.isfinite(f.values).all()


def test_scaled_matrix_is_standardised(Z):
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-8)
    assert np.allclose(Z.std(axis=0), 1, atol=1e-8)


def test_signal_audit_flags_noise_columns(clean_df):
    sig = features.signal_audit(clean_df).set_index("feature")
    assert sig.loc["total_spend_usd", "significant"]
    # these are flat across segments in this dataset
    for col in ["churn_risk_score", "last_purchase_days_ago", "region"]:
        assert not sig.loc[col, "significant"]
