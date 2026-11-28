"""Figures for the report. Everything is saved as PNG at 150 dpi."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "font.size": 10,
})
PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
           "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"]


def _save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / name, bbox_inches="tight")
    plt.close(fig)


def signal_audit(audit_df: pd.DataFrame, out: Path):
    d = audit_df.sort_values("effect_size")
    colors = np.where(d["effect_size"] > 0.05, "#1f77b4", "#c7c7c7")
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.barh(d["feature"], d["effect_size"], color=colors)
    ax.axvline(0.05, ls="--", c="k", lw=0.8)
    ax.set_xlabel("effect size (epsilon² for numeric, Cramér's V for categorical)")
    ax.set_title("Which columns differ across the provided segments?")
    _save(fig, out, "01_signal_audit.png")


def k_sweep(sweep_df: pd.DataFrame, out: Path, chosen: dict):
    metrics = [("silhouette", "higher is better"), ("davies_bouldin", "lower is better"),
               ("calinski_harabasz", "higher is better")]
    if "stability_mean" in sweep_df:
        metrics.append(("stability_mean", "bootstrap ARI"))
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 3.8))
    for ax, (m, hint) in zip(axes, metrics):
        for i, (algo, g) in enumerate(sweep_df.groupby("algorithm")):
            ax.plot(g["k"], g[m], marker="o", label=algo, c=PALETTE[i])
        for algo, k in chosen.items():
            ax.axvline(k, c="grey", lw=0.6, ls=":")
        ax.set_title(f"{m.replace('_', '-')} ({hint})", fontsize=10)
        ax.set_xlabel("k")
    axes[0].legend(frameon=False)
    _save(fig, out, "02_k_selection.png")


def stability(stab: dict[str, np.ndarray], null_sil: np.ndarray, real_sil: float, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    data = pd.DataFrame([(a, v) for a, arr in stab.items() for v in arr], columns=["algorithm", "ARI"])
    sns.boxplot(data=data, x="algorithm", y="ARI", ax=axes[0], color="#9ecae1", width=0.5)
    sns.stripplot(data=data, x="algorithm", y="ARI", ax=axes[0], color="k", size=2.5, alpha=0.5)
    axes[0].set_ylim(min(0.5, data["ARI"].min() - 0.05), 1.01)
    axes[0].set_title("Bootstrap stability (80% subsamples)")

    axes[1].hist(null_sil, bins=10, color="#c7c7c7", label="column-shuffled data")
    axes[1].axvline(real_sil, c="#d62728", lw=2, label=f"real data ({real_sil:.3f})")
    axes[1].set_xlim(0, max(real_sil, null_sil.max()) + 0.05)
    axes[1].set_xlabel("silhouette")
    axes[1].set_title("Is the structure real? Null baseline")
    axes[1].legend(frameon=False)
    _save(fig, out, "03_stability_null.png")


def pca_scatter(Z, labels, names: dict, out: Path, seed=42):
    pca = PCA(n_components=2, random_state=seed)
    P = pca.fit_transform(Z)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i, c in enumerate(sorted(np.unique(labels))):
        m = labels == c
        ax.scatter(P[m, 0], P[m, 1], s=6, alpha=0.6, c=PALETTE[i], label=names.get(c, c))
    ev = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ev[0]:.0%})")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
    ax.set_title("Clusters in the first two principal components")
    ax.legend(markerscale=3, frameon=False, fontsize=8)
    _save(fig, out, "04_pca_clusters.png")


def profile_heatmap(profile: pd.DataFrame, out: Path, ref: pd.DataFrame | None = None):
    # z-score against the whole customer base, not across the 5 medians,
    # otherwise tiny differences (e.g. recency 352 vs 370 days) look huge
    ref = profile if ref is None else ref
    z = (profile - ref.mean()) / ref.std(ddof=0)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    sns.heatmap(z, annot=profile.round(1), fmt="", cmap="RdBu_r", center=0, cbar_kws={"label": "z"},
                ax=ax, annot_kws={"size": 8})
    ax.set_title("Cluster medians (colour = z-score vs. all customers)")
    ax.set_ylabel("")
    _save(fig, out, "05_cluster_profiles.png")


def contingency(ct: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.heatmap(ct.div(ct.sum(axis=1), axis=0), annot=ct, fmt="d", cmap="Blues", ax=ax, cbar=False)
    ax.set_xlabel("provided label")
    ax.set_ylabel("discovered cluster")
    ax.set_title("Discovered clusters vs. provided segment labels")
    _save(fig, out, "06_cluster_vs_label.png")


def flat_columns(df: pd.DataFrame, label: str, out: Path):
    """Recency and churn score by segment. If RFM 'R' or churn meant anything
    here, these boxes would be shifted."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    order = sorted(df[label].unique())
    sns.boxplot(data=df, x=label, y="last_purchase_days_ago", order=order, ax=axes[0], color="#c6dbef")
    sns.boxplot(data=df, x=label, y="churn_risk_score", order=order, ax=axes[1], color="#fdd0a2")
    for ax in axes:
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=25)
    axes[0].set_title("Recency by segment")
    axes[1].set_title("churn_risk_score by segment")
    _save(fig, out, "07_recency_churn_flat.png")


def ablation(abl: pd.DataFrame, out: Path):
    d = abl.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.barh(d["dropped"], d["f1_macro"], color="#6baed6")
    for y, v in enumerate(d["f1_macro"]):
        ax.text(v + 0.01, y, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("macro F1 (5-fold CV, random forest)")
    ax.set_title("Label recovery when a feature group is removed")
    _save(fig, out, "08_ablation.png")


def revenue_share(seg: pd.DataFrame, out: Path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(seg))
    ax.bar(x - 0.2, seg["customer_share"], 0.4, label="share of customers", color="#9ecae1")
    ax.bar(x + 0.2, seg["revenue_share"], 0.4, label="share of revenue", color="#3182bd")
    ax.set_xticks(x, seg.index, rotation=20)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(frameon=False)
    ax.set_title("Customers vs. revenue by cluster")
    _save(fig, out, "09_revenue_share.png")
