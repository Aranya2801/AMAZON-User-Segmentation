"""Clustering: model selection over k, bootstrap stability and a null baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestCentroid


def make_model(name: str, k: int, seed: int = 42):
    if name == "kmeans":
        return KMeans(n_clusters=k, n_init=10, random_state=seed)
    if name == "gmm":
        return GaussianMixture(n_components=k, covariance_type="full", n_init=3, random_state=seed)
    if name == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward")
    raise ValueError(f"unknown algorithm {name!r}")


def fit_predict(name: str, k: int, Z: np.ndarray, seed: int = 42) -> np.ndarray:
    return make_model(name, k, seed).fit_predict(Z)


def internal_scores(Z, labels, seed=42) -> dict:
    # silhouette is O(n^2); 4k rows is fine but sample anyway so the k-sweep stays quick
    n = min(len(Z), 3000)
    return {
        "silhouette": silhouette_score(Z, labels, sample_size=n, random_state=seed),
        "davies_bouldin": davies_bouldin_score(Z, labels),
        "calinski_harabasz": calinski_harabasz_score(Z, labels),
    }


def sweep(Z, algorithms, k_range, seed=42) -> pd.DataFrame:
    rows = []
    for algo in algorithms:
        for k in k_range:
            model = make_model(algo, k, seed)
            labels = model.fit_predict(Z)
            row = {"algorithm": algo, "k": k, **internal_scores(Z, labels, seed)}
            if algo == "kmeans":
                row["inertia"] = model.inertia_
            if algo == "gmm":
                row["bic"] = model.bic(Z)
            rows.append(row)
    return pd.DataFrame(rows)


def stability_sweep(Z, algorithms, k_range, n_boot=20, frac=0.8, seed=42) -> pd.DataFrame:
    rows = []
    for algo in algorithms:
        for k in k_range:
            a = bootstrap_stability(Z, algo, k, n_boot, frac, seed)
            rows.append({"algorithm": algo, "k": k, "stability_mean": a.mean(),
                         "stability_min": a.min()})
    return pd.DataFrame(rows)


def pick_k(sweep_df: pd.DataFrame, algorithm: str, min_k: int = 2,
           min_stability: float | None = None) -> int:
    """Rank-average of the three internal indices. No single index is trusted on its own.

    If the sweep has a stability column, unstable k values are dropped first.
    min_k is a business constraint, not a statistical one: k=2 (active vs.
    dormant) always wins on silhouette here but is useless for targeting.
    """
    d = sweep_df[(sweep_df["algorithm"] == algorithm) & (sweep_df["k"] >= min_k)].copy()
    if min_stability is not None and "stability_mean" in d:
        stable = d[d["stability_mean"] >= min_stability]
        if len(stable):
            d = stable
    d["r_sil"] = d["silhouette"].rank(ascending=False)
    d["r_db"] = d["davies_bouldin"].rank(ascending=True)
    d["r_ch"] = d["calinski_harabasz"].rank(ascending=False)
    d["mean_rank"] = d[["r_sil", "r_db", "r_ch"]].mean(axis=1)
    return int(d.sort_values(["mean_rank", "k"]).iloc[0]["k"])


def _predict_full(name, k, Z_sub, Z_full, seed):
    """Fit on a subsample, assign every point of the full data."""
    model = make_model(name, k, seed)
    sub_labels = model.fit_predict(Z_sub)
    if hasattr(model, "predict"):
        return model.predict(Z_full)
    # ward has no predict -> assign by nearest cluster centroid
    nc = NearestCentroid().fit(Z_sub, sub_labels)
    return nc.predict(Z_full)


def bootstrap_stability(Z, name, k, n_boot=50, frac=0.8, seed=42) -> np.ndarray:
    """ARI between the full-data solution and solutions fit on random 80% subsamples.

    Same idea as Hennig (2007) / Lange et al. (2004): a real cluster structure
    should survive resampling. Returns one ARI per bootstrap round.
    """
    rng = np.random.default_rng(seed)
    ref = fit_predict(name, k, Z, seed)
    n = len(Z)
    aris = []
    for b in range(n_boot):
        idx = rng.choice(n, size=int(frac * n), replace=False)
        pred = _predict_full(name, k, Z[idx], Z, seed + b + 1)
        aris.append(adjusted_rand_score(ref, pred))
    return np.array(aris)


def null_silhouette(Z, k, n_rep=10, seed=42) -> np.ndarray:
    """Silhouette of k-means on data with each column shuffled independently.

    Shuffling keeps every marginal distribution but destroys the joint
    structure, so this is the score you'd get from 'clusters' that are just
    artefacts of the marginals. Real clusters should beat it clearly.
    """
    rng = np.random.default_rng(seed)
    out = []
    for r in range(n_rep):
        Zp = np.column_stack([rng.permutation(Z[:, j]) for j in range(Z.shape[1])])
        lab = KMeans(n_clusters=k, n_init=5, random_state=seed + r).fit_predict(Zp)
        out.append(silhouette_score(Zp, lab, sample_size=min(len(Zp), 3000), random_state=seed))
    return np.array(out)


def external_scores(labels, reference) -> dict:
    return {
        "ARI": adjusted_rand_score(reference, labels),
        "NMI": normalized_mutual_info_score(reference, labels),
    }


def name_clusters(profile: pd.DataFrame) -> dict[int, str]:
    """Readable names from the median profile of each cluster.

    Greedy: each rule takes the best remaining cluster. Rules were written
    after looking at the profiles, they're a labelling convenience for the
    report and the dashboard, not part of the model.
    """
    left = list(profile.index)
    names = {}

    def take(col, name, largest=True):
        if not left:
            return
        sub = profile.loc[left, col]
        cid = sub.idxmax() if largest else sub.idxmin()
        names[cid] = name
        left.remove(cid)

    n = len(profile)
    if n >= 6:
        take("avg_order_value", "Premium Spender")
        take("total_orders", "Loyal Frequent Buyer")
    else:
        take("total_spend_usd", "High Value")
    take("avg_daily_browsing_min", "Browser / Deal Seeker")
    take("total_orders", "One-off Buyer", largest=False)
    take("total_spend_usd", "Low Engagement", largest=False)
    take("total_orders", "Occasional Buyer")
    for i, cid in enumerate(left, 1):
        names[cid] = f"Mid-tier {i}"
    return names
