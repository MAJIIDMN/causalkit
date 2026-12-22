# Keep system-wide PYTHONPATH entries (e.g. ROS) out of the project venv.
unexport PYTHONPATH
# --no-sync: keep what `make setup` installed.
RUN := uv run --no-sync

CONFIG ?= configs/sim-observational.yaml
SEEDS ?= 50

.PHONY: setup hooks test lint format demo run coverage stages clean

setup:            ## core + dev tools; enough for tests and the offline demo
	uv sync

hooks:
	$(RUN) pre-commit install

test:
	$(RUN) pytest

lint:
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

format:
	$(RUN) ruff check --fix src tests
	$(RUN) ruff format src tests

demo:             ## the three simulated configs, offline; reports go to runs/
	$(RUN) causalkit experiment -c configs/sim-rct.yaml
	$(RUN) causalkit estimate -c configs/sim-observational.yaml
	$(RUN) causalkit sensitivity -c configs/sim-observational.yaml
	$(RUN) causalkit uplift -c configs/uplift.yaml

run:              ## every section for CONFIG
	$(RUN) causalkit run -c $(CONFIG)

coverage:         ## bias and interval coverage of the estimators in CONFIG over SEEDS datasets
	$(RUN) causalkit coverage -c $(CONFIG) --seeds $(SEEDS)

stages:
	$(RUN) causalkit stages

clean:            ## remove run outputs
	rm -rf runs
