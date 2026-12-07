.PHONY: install test quick full verify audit-seed lint clean docker-test
PY ?= python

install:
	$(PY) -m pip install -e ".[dev]"

# unit + integration tests with the coverage gate on core, verify and packs (>=85%)
test:
	$(PY) -m pytest tests --cov=visionprobe.core --cov=visionprobe.verify --cov=visionprobe.packs --cov-report=term --cov-fail-under=85

quick:
	vp all --mock --config quick

full:
	vp generate --config full && vp perturb --config full
	@echo "Add models to configs/full.yaml (see configs/models.example.yaml), then: vp evaluate --config full && vp analyze --config full && vp verify --config full --regen"

verify:
	vp verify --config quick --regen

audit-seed:
	$(PY) scripts/seed_human_audit.py --data data/quick

docker-test:
	docker build -t visionprobe . && docker run --rm visionprobe

clean:
	rm -rf data cache .pytest_cache .coverage htmlcov
