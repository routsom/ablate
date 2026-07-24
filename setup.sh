#!/usr/bin/env bash
set -euo pipefail

echo "Setting up ablate development environment..."

python3 -m venv .venv
source .venv/bin/activate

pip install -e ".[dev]"

echo ""
echo "Setup complete. Activate the virtualenv with:"
echo "  source .venv/bin/activate"
echo ""
echo "Run tests with:"
echo "  pytest tests/ -v"
