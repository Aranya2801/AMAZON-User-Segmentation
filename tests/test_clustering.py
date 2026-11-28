import numpy as np
import pandas as pd
import pytest

from amzseg import clustering


@pytest.mark.parametrize("algo", ["kmeans", "gmm", "ward"])
def test_fit_predict_returns_k_labels(Z, algo):
    lab = clustering.fit_predict(algo, 4, Z[:1500])
    assert len(np.unique(lab)) == 4


def test_unknown_algorithm():
    with pytest.raises(ValueError):
        clustering.make_model("dbscan-ish", 3)


def test_kmeans_is_deterministic(Z):
    a = clustering.fit_predict("kmeans", 5, Z, seed=1)
    b = clustering.fit_predict("kmeans", 5, Z, seed=1)
    assert (a == b).all()


def test_stability_high_for_kmeans_k5(Z):
    ari = clustering.bootstrap_stability(Z, "kmeans", 5, n_boot=5)
    assert ari.mean() > 0.9


def test_real_structure_beats_null(Z):
    lab = clustering.fit_predict("kmeans", 5, Z)
    real = clustering.internal_scores(Z, lab)["silhouette"]
    null = clustering.null_silhouette(Z, 5, n_rep=3)
    assert real > null.max() + 0.1


def test_pick_k_respects_min_k():
    sw = pd.DataFrame({
        "algorithm": ["kmeans"] * 4, "k": [2, 3, 4, 5],
        "silhouette": [0.5, 0.4, 0.3, 0.35], "davies_bouldin": [0.9, 1.0, 1.2, 1.1],
        "calinski_harabasz": [400, 300, 250, 260], "stability_mean": [1, 1, 0.8, 0.97],
    })
    assert clustering.pick_k(sw, "kmeans") == 2
    assert clustering.pick_k(sw, "kmeans", min_k=4, min_stability=0.95) == 5


def test_name_clusters_unique():
    prof = pd.DataFrame({
        "total_orders": [40, 3, 8, 18, 1], "total_spend_usd": [4500, 50, 340, 470, 95],
        "avg_order_value": [120, 20, 40, 26, 75], "avg_daily_browsing_min": [95, 10, 35, 160, 18],
    })
    names = clustering.name_clusters(prof)
    assert len(set(names.values())) == 5
    assert names[0] == "High Value"
    assert names[3] == "Browser / Deal Seeker"
