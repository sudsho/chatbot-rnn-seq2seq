.PHONY: smoke test install

# Tiny-CPU offline smoke: tiny seq2seq on synthetic data, no GPU, no download.
smoke:
	python scripts/smoke.py

test:
	python -m pytest -q tests/

install:
	pip install -r requirements.txt
