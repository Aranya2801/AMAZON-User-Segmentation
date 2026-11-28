# Changelog

## 2.0.0 (Nov 2026)

Rewrite. The previous README described a pipeline, tests, figures and a
dashboard that were never committed, and its numbers couldn't be reproduced.

- added the actual code: `src/amzseg/` package, `python -m amzseg.pipeline`
- data audit: 211 rows with returns > orders dropped, 227 zero-order rows fixed
- signal audit per column; recency and churn_risk_score shown to be noise
- clustering with stability-based k selection + null baseline
- label-recovery experiments (shallow tree, ablation, leakage check)
- 9 figures and the tables behind them in `reports/`, write-up in `reports/REPORT.md`
- Streamlit dashboard (`app/dashboard.py`)
- 22 pytest tests, GitHub Actions on 3.10 and 3.12
- moved data into `data/raw/`; the unrelated 200-row mall dataset into `data/legacy/`
- corrected the claims from v1 (see REPORT.md section 5)

## 1.0.0

- dataset upload and first README
