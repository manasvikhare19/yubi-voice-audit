PYTHON ?= python
IMAGE_NAME ?= yubi-voice-audit

.PHONY: install test run docker-build docker-run clean

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest

run:
	$(PYTHON) -m pytest
	$(PYTHON) -m src.cli --n-calls 400 --output-dir outputs

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm -v "$(CURDIR)/outputs:/app/outputs" $(IMAGE_NAME)

clean:
	rm -rf outputs .pytest_cache __pycache__
