.PHONY: install test lint pipeline ablations figures demo app

install:
	pip install -e ".[app,ulog,dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts app

pipeline:            ## simulate 6 fleets, train, evaluate (~30 min on 4 cores)
	python -m flightline.pipeline

ablations:           ## 3 fleets, one piece removed at a time
	python scripts/ablations.py

figures:
	python scripts/make_figures.py

demo:                ## refresh the small sample the dashboard ships with
	python scripts/make_demo.py

app:
	streamlit run app/dashboard.py
