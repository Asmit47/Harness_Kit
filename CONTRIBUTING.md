# Contributing

Use Python 3.11 or newer. Install the development extra and run the same checks as CI.

```sh
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
mypy
pytest --cov=harness_kit --cov-fail-under=90
python -m build
```

For a workflow change, include a deterministic repro that reaches its public entry point.
Update the corresponding capability report when changing behavior or evaluation.
Use synthetic inputs for committed benchmarks and examples.
