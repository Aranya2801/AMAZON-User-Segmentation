"""Run the whole study end to end.

    python -m amzseg.pipeline                 # uses configs/config.yaml
    python -m amzseg.pipeline --fast          # fewer bootstrap rounds, for CI
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from . import classify, clustering, data, features, plots


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cfg: dict, root: Path, fast: bool = False) -> dict:
    seed = cfg["seed"]
    out = root / cfg["out_dir"]
    fig_dir, tab_dir = out / "figures", out / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    n_boot = 10 if fast else cfg["clustering"]["n_bootstrap"]

    # 1. data -----------------------------------------------------------------
    raw = data.load_raw(root / cfg["data_path"])
    raw_audit = data.audit(raw)
    log(f"loaded {len(raw)} rows; issues: {raw_audit.issues}")
    df = data.clean(raw, **cfg["audit"])
    log(f"{len(df)} rows after cleaning")

    sig = features.signal_audit(df, seed)
    sig.to_csv(tab_dir / "signal_audit.csv", index=False)
    plots.signal_audit(sig, fig_dir)
    plots.flat_columns(df, data.LABEL, fig_dir)

    # 2. features -------------------------------------------------------------
    feats = features.build_features(df)
    rfm = features.rfm_scores(df)
    X = feats[cfg["features"]["cluster_cols"]]
    Z, scaler = features.scale(X)

    # 3. clustering -----------------------------------------------------------
    algos = cfg["clustering"]["algorithms"]
    k_range = cfg["clustering"]["k_range"]
    log("sweeping k ...")
    sw = clustering.sweep(Z, algos, k_range, seed)
    log("stability across k ...")
    st = clustering.stability_sweep(Z, algos, k_range, n_boot=5 if fast else 20,
                                    frac=cfg["clustering"]["bootstrap_frac"], seed=seed)
    sw = sw.merge(st, on=["algorithm", "k"])
    sw.to_csv(tab_dir / "k_sweep.csv", index=False)
    chosen_k = {a: clustering.pick_k(sw, a, cfg["clustering"]["min_k"],
                                     cfg["clustering"]["min_stability"]) for a in algos}
    log(f"chosen k per algorithm: {chosen_k}")
    plots.k_sweep(sw, fig_dir, chosen_k)

    log(f"bootstrap stability ({n_boot} rounds) ...")
    stab = {a: clustering.bootstrap_stability(Z, a, chosen_k[a], n_boot,
                                              cfg["clustering"]["bootstrap_frac"], seed)
            for a in algos}

    rows = []
    all_labels = {}
    for a in algos:
        lab = clustering.fit_predict(a, chosen_k[a], Z, seed)
        all_labels[a] = lab
        rows.append({
            "algorithm": a, "k": chosen_k[a],
            **clustering.internal_scores(Z, lab, seed),
            "stability_ari_mean": stab[a].mean(), "stability_ari_std": stab[a].std(),
            **clustering.external_scores(lab, df[data.LABEL]),
        })
    comp = pd.DataFrame(rows)
    comp.to_csv(tab_dir / "algorithm_comparison.csv", index=False)

    # most stable first, silhouette breaks ties
    best = comp.sort_values(["stability_ari_mean", "silhouette"], ascending=False).iloc[0]
    algo, k = best["algorithm"], int(best["k"])
    labels = all_labels[algo]
    log(f"selected {algo} with k={k} (stability {best['stability_ari_mean']:.3f})")

    null = clustering.null_silhouette(Z, k, n_rep=5 if fast else 20, seed=seed)
    plots.stability(stab, null, float(best["silhouette"]), fig_dir)

    # 4. profiles -------------------------------------------------------------
    prof_cols = ["total_orders", "total_spend_usd", "avg_order_value", "return_rate_pct",
                 "avg_review_score", "wishlist_items", "avg_daily_browsing_min",
                 "last_purchase_days_ago", "churn_risk_score"]
    df["cluster"] = labels
    profile = df.groupby("cluster")[prof_cols].median()
    names = clustering.name_clusters(profile)
    df["cluster_name"] = df["cluster"].map(names)
    profile.index = profile.index.map(names)

    seg = df.groupby("cluster_name").agg(
        customers=("customer_id", "size"),
        revenue=("total_spend_usd", "sum"),
        median_spend=("total_spend_usd", "median"),
        median_orders=("total_orders", "median"),
        prime_rate=("prime_status", lambda s: (s == "Prime").mean()),
    )
    seg["customer_share"] = seg["customers"] / seg["customers"].sum()
    seg["revenue_share"] = seg["revenue"] / seg["revenue"].sum()
    seg = seg.sort_values("revenue_share", ascending=False)
    seg.round(4).to_csv(tab_dir / "segment_summary.csv")
    profile.round(3).to_csv(tab_dir / "cluster_profiles.csv")

    ct = pd.crosstab(df["cluster_name"], df[data.LABEL])
    ct.to_csv(tab_dir / "cluster_vs_label.csv")

    plots.pca_scatter(Z, labels, names, fig_dir, seed)
    plots.profile_heatmap(profile, fig_dir, ref=df[prof_cols])
    plots.contingency(ct, fig_dir)
    plots.revenue_share(seg, fig_dir)

    # sensitivity: same algorithm, one more cluster
    k_alt = k + 1
    lab_alt = clustering.fit_predict(algo, k_alt, Z, seed)
    alt_prof = df.assign(c=lab_alt).groupby("c")[prof_cols].median()
    alt_names = clustering.name_clusters(alt_prof)
    ct_alt = pd.crosstab(pd.Series(lab_alt).map(alt_names).values, df[data.LABEL])
    ct_alt.index.name = "cluster_name"
    ct_alt.to_csv(tab_dir / f"cluster_vs_label_k{k_alt}.csv")
    sens = {"k": k_alt, **clustering.external_scores(lab_alt, df[data.LABEL]),
            **clustering.internal_scores(Z, lab_alt, seed)}

    # 5. label recovery -------------------------------------------------------
    log("classification experiments ...")
    folds = cfg["classification"]["cv_folds"]
    mc = classify.model_comparison(df, folds, seed)
    abl = classify.ablation(df, folds, seed)
    leak = classify.satisfaction_leak(df, folds, seed)
    imp = classify.feature_importance(df, seed)
    mc.to_csv(tab_dir / "classifier_comparison.csv", index=False)
    abl.to_csv(tab_dir / "ablation.csv", index=False)
    imp.rename("perm_importance").rename_axis("feature").to_csv(tab_dir / "permutation_importance.csv")
    (tab_dir / "shallow_tree_rules.txt").write_text(classify.shallow_tree_rules(df, seed))
    plots.ablation(abl, fig_dir)

    # 6. save -----------------------------------------------------------------
    proc = root / "data" / "processed"
    proc.mkdir(parents=True, exist_ok=True)
    pd.concat([df, rfm, feats.drop(columns=df.columns, errors="ignore")], axis=1) \
        .to_csv(proc / "customers_segmented.csv", index=False)

    model_dir = root / "models"
    model_dir.mkdir(exist_ok=True)
    final_model = clustering.make_model(algo, k, seed).fit(Z)
    joblib.dump({"scaler": scaler, "model": final_model, "algorithm": algo,
                 "columns": list(X.columns), "names": names}, model_dir / "segmenter.joblib")

    summary = {
        "rows_raw": len(raw), "rows_clean": len(df),
        "audit": raw_audit.as_dict(),
        "chosen_k": chosen_k,
        "selected": {"algorithm": algo, "k": k},
        "selected_scores": {c: float(best[c]) for c in
                            ["silhouette", "davies_bouldin", "calinski_harabasz",
                             "stability_ari_mean", "ARI", "NMI"]},
        "null_silhouette_mean": float(null.mean()), "null_silhouette_max": float(null.max()),
        "sensitivity_k_plus_1": {kk: float(v) for kk, v in sens.items()},
        "satisfaction_only_f1": float(leak),
        "informative_columns": sig.loc[sig["effect_size"] > 0.05, "feature"].tolist(),
        "fast_mode": fast,
    }
    (tab_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log("done")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()

    root = Path.cwd()
    cfg = yaml.safe_load((root / args.config).read_text())
    np.random.seed(cfg["seed"])
    summary = run(cfg, root, fast=args.fast)
    print(json.dumps(summary["selected_scores"], indent=2))


if __name__ == "__main__":
    main()
