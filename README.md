<p align="center"><img src="docs/amazon_logo.png" width="160" alt="logo"></p>

# Amazon customer segmentation

![ci](https://github.com/Aranya2801/AMAZON-User-Segmentation/actions/workflows/ci.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Unsupervised segmentation of 5,000 e-commerce customers. The work covers a data audit, stability-checked clustering, a comparison against the labels that ship with the dataset, and a small Streamlit dashboard on top.

The full write-up with all the figures is in **[reports/REPORT.md](reports/REPORT.md)**.

## Main findings

- **Only 10 of the 27 columns carry any signal.** Recency (`last_purchase_days_ago`) and `churn_risk_score` are flat noise, with r = −0.009 between them. Classic RFM therefore reduces to F + M here, and the data can't support churn claims.
- **k-means with k = 5 on 7 log-scaled behavioural features**: silhouette 0.369 (null baseline 0.12), bootstrap ARI 0.991. Ward agrees closely. The GMM is unstable (ARI 0.81 ± 0.19).
- **41.8% of customers (High Value) bring in 93.8% of revenue.**
- **A "One-off Buyer" group** (4%): one order, which was then returned. The provided labels split this group between Inactive and Occasional at about $100 of spend.
- **The provided label is close to a rule.** A depth-3 decision tree recovers it with 0.963 macro-F1, against 0.991 for a random forest. High classifier accuracy on this label tells you how the label was generated, not that the model is good.

![clusters](reports/figures/04_pca_clusters.png)

| segment | customers | revenue share | median orders | median spend |
|---|---|---|---|---|
| High Value | 41.8% | 93.8% | 38 | $4,534 |
| Browser / Deal Seeker | 19.9% | 3.5% | 18 | $471 |
| Occasional Buyer | 16.1% | 2.0% | 8 | $338 |
| Low Engagement | 18.0% | 0.4% | 3 | $55 |
| One-off Buyer | 4.2% | 0.3% | 1 | $95 |

## Repo layout

```
configs/config.yaml        every setting the pipeline uses
data/raw/                  amazon_customer_data.csv (+ .xlsx copy)
data/legacy/               unrelated 200-row mall dataset from the first upload
src/amzseg/
    data.py                loading, audit, cleaning
    features.py            feature building, RFM, signal audit
    clustering.py          k sweep, bootstrap stability, null baseline, naming
    classify.py            label-recovery experiments + ablation
    plots.py               report figures
    pipeline.py            runs everything -> reports/
app/dashboard.py           Streamlit app
tests/                     pytest (22 tests)
reports/REPORT.md          write-up
reports/figures, tables    generated outputs (committed so you can read them on GitHub)
```

## Running it

```bash
git clone https://github.com/Aranya2801/AMAZON-User-Segmentation.git
cd AMAZON-User-Segmentation
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python -m amzseg.pipeline          # full run, ~2-3 min
python -m amzseg.pipeline --fast   # fewer bootstrap rounds
pytest -q
streamlit run app/dashboard.py     # needs the pipeline to have run once
```

Or use `make run`, `make test` and `make app`.

The pipeline writes:
- `reports/tables/*.csv`, plus `summary.json` with the headline numbers
- `reports/figures/*.png`
- `data/processed/customers_segmented.csv`, with cluster, RFM scores and engineered features per customer
- `models/segmenter.joblib` (the scaler and fitted model, used by the dashboard's "score a customer" tab)

## Dashboard

There are four tabs:
- **Overview:** KPIs, segment sizes and revenue, and an orders-vs-spend scatter.
- **Segment drill-down:** a segment's medians compared with all customers, plus its device and category mix.
- **Score a customer:** enter the numbers and the saved model assigns a segment.
- **Method:** the key figures.

The sidebar filters by region and Prime status.

## Method in short

1. **Audit.** Drop 211 rows with more returns than orders, and fix 227 rows that have spend but zero orders.
2. **Signal audit.** Kruskal–Wallis ε² and Cramér's V per column against the label, with Bonferroni correction. This decides which columns go into clustering.
3. **Cluster.** k-means, GMM and Ward for k = 2…10. k is chosen by the rank-average of silhouette, Davies–Bouldin and Calinski–Harabasz, among values of k with bootstrap ARI ≥ 0.95, with k ≥ 4. The k ≥ 4 rule is a business constraint: k = 2 always wins on the indices but only separates active from inactive customers.
4. **Validate.** Compare against a column-shuffled null baseline, then run a sensitivity check at k + 1. External ARI/NMI against the provided labels is computed only after clustering.
5. **Explain the label.** Classifier comparison including a depth-3 tree, feature-group ablation, permutation importance, and a satisfaction-rating leak check.

## Caveats

The data looks synthetic: independent uniform columns, and segments generated from a handful of variables. Treat the segment numbers as a property of this dataset. The pipeline and the validation steps are what carry over to real data. See section 6 of the report.

## Changelog

See [CHANGELOG.md](CHANGELOG.md). v1 of this README listed results and code that weren't in the repo, so v2 replaces them with things you can actually run.

## License

MIT
