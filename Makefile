.PHONY: install run fast test app clean

install:
	pip install -r requirements.txt
	pip install -e .

run:
	python -m amzseg.pipeline

fast:
	python -m amzseg.pipeline --fast

test:
	pytest -q

app:
	streamlit run app/dashboard.py

clean:
	rm -rf data/processed models reports/figures/*.png reports/tables/*
