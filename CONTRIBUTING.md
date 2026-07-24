# Contributing to ablate

Thanks for your interest in contributing!

## Development Setup

```bash
git clone https://github.com/routsom/ablate
cd ablate
bash setup.sh
```

Or manually:

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## Making Changes

1. Fork the repo and create a branch from `main`
2. Write tests for any new functionality
3. Run the test suite: `pytest tests/ -v`
4. Run the linter: `ruff check src/ablate/`
5. Open a pull request

## Code Style

- Python 3.10+ with type annotations
- Formatted with `ruff`
- Tests in `tests/` using pytest

## Reporting Issues

Open an issue at https://github.com/routsom/ablate/issues with:
- What you expected
- What happened
- Steps to reproduce
- Your Python version and OS
