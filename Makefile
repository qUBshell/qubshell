SHELL := /bin/sh

.DEFAULT_GOAL := help

PYTHON ?= python
PIP ?= $(PYTHON) -m pip
PYTEST ?= pytest
MAKE ?= make
DOCS_DIR ?= docs
BENCHMARK_DIR ?= tests/benchmarks

PROFILE_DIR ?= .profiles

# OPTIONAL SETTING
PROFILE_SORT ?= cumtime
PROFILE_TAG ?= latest

PROFILE_TOP ?= 15
PROFILE_DASHBOARD_PORT ?= 8765
PROFILE_SNAKEVIZ_PORT ?= 8080
PROFILE_VIEWER := $(PROFILE_DIR)/profile_viewer.py

.PHONY: help test bench bench-profile profile profile-stats profile-viz profile-ui bench-clean dev install install-all install-qibo install-qiskit docs docs-all docs-html docs-clean docs-linkcheck docs-help snakeviz viz

help:
	@printf '%s\n' \
		'Available targets:' \
		'  make test            Run the regular test suite (pytest)' \
		'  make bench           Run benchmark tests' \
		'  make bench-profile   Run benchmark tests and dump cProfile files into $(PROFILE_DIR)' \
		'  make profile         Print cProfile stats in the terminal from existing dumps' \
		'  make profile-viz     Open the dashboard that switches SnakeViz files with a dropdown' \
		'  make bench-clean     Remove benchmark/profile artifacts' \
		'  make dev             Editable install plus test/docs tools (pip install -e ".[dev]")' \
		'  make install         Plain editable install of the project (pip install -e .)' \
		'  make docs-html       Build Sphinx HTML docs via docs/Makefile' \
		'  make docs-clean      Clean Sphinx docs via docs/Makefile' \
		'  make docs-all        Runs clean and html of docs' \
		'  make docs-linkcheck  Run Sphinx linkcheck via docs/Makefile' \
		'  make docs-help       Show Sphinx make targets'

test:
	$(PYTEST) tests

bench:
	$(PYTEST) $(BENCHMARK_DIR) --benchmark-only --benchmark-autosave

# profile with CProfile, and save results to .profile. Only prints 15 rows to not overload.
bench-profile:
	$(PYTEST) $(BENCHMARK_DIR) --benchmark-only --benchmark-cprofile=$(PROFILE_SORT) --benchmark-cprofile-dump=$(PROFILE_DIR)/$(PROFILE_TAG) --benchmark-cprofile-top=$(PROFILE_TOP)

profile: profile-stats

profile-stats:
	$(PYTHON) $(PROFILE_VIEWER) stats --profile-dir $(PROFILE_DIR) --tag $(PROFILE_TAG) --sort $(PROFILE_SORT) --top $(PROFILE_TOP)

profile-viz:
	$(PYTHON) $(PROFILE_VIEWER) serve --profile-dir $(PROFILE_DIR) --dashboard-port $(PROFILE_DASHBOARD_PORT) --snakeviz-port $(PROFILE_SNAKEVIZ_PORT)

profile-ui: profile-viz

snakeviz: profile-viz

viz: profile-viz

dev:
	$(PIP) install -e ".[dev]"

install:
	$(PIP) install -e .

install-all: 
	$(PIP) install -e ".[all]"

install-qibo:
	$(PIP) install -e ".[qibo]"

install-qiskit:
	$(PIP) install -e ".[qiskit]"

docs: docs-all

docs-html:
	$(MAKE) -C $(DOCS_DIR) html

docs-clean:
	$(MAKE) -C $(DOCS_DIR) clean

docs-all:
	$(MAKE) -C $(DOCS_DIR) clean
	$(MAKE) -C $(DOCS_DIR) html

docs-linkcheck:
	$(MAKE) -C $(DOCS_DIR) linkcheck

docs-help:
	$(MAKE) -C $(DOCS_DIR) help
