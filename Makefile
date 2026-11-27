# Install the generator with: python -m pip install --group readme
PYTHON ?= python3
.PHONY: readme
readme:
	$(PYTHON) -m martinpdes_maintenance.cli readme
