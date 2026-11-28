# Contributing

Issues and PRs are welcome.

1. `pip install -r requirements.txt && pip install -e .`
2. make the change; add a test if it changes behaviour
3. `pytest -q` and `python -m amzseg.pipeline --fast` should both pass
4. if your change moves any reported number, regenerate `reports/` and update REPORT.md
