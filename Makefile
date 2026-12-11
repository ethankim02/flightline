.PHONY: install test lint pipeline figures demo app

install:
	pip install -e ".[app,ulog,dev]"

test:
	pytest -q

lint:
	ruff check src tests scripts app

pipeline:            ## simulate 3 fleets, train, evaluate (~10 min on a laptop)
	python -m flightline.pipeline --seeds 7 11 23

figures: 
	python scripts/make_figures.py

demo:                ## refresh the small sample the dashboard ships with
	python scripts/make_demo.py

app:
	streamlit run app/dashboard.py
