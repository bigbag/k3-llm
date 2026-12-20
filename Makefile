.PHONY: all help build build-screened check test test-tools test-k3

all: help

build: ## Build the standard engine on K3
	./k3.sh build

build-screened: ## Build the screened engine and memory planner on K3
	./k3.sh build-screened

check: ## Check archives, scripts, links and KV boundaries on the host
	bash tests/check.sh

test-tools: ## Test the HTTP API without models or a listening port
	uv run --offline --no-project python -m unittest discover -s tests -p 'test_*.py'

test: check test-tools ## Run all portable checks

test-k3: ## Test chat, vision and decisions with installed K3 models
	uv run --offline --no-project python tests/flows.py

help: ## Show this help
	@echo 'Usage: make TARGET'
	@awk -F ':.*## ' '/^[a-zA-Z0-9_-]+:.*## / {printf "  %-18s %s\n", $$1, $$2}' $(MAKEFILE_LIST)
