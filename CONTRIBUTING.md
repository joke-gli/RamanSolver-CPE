# Contributing

Thank you for considering a contribution to RamanSolver-CPE.

## Development setup

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -e ".[dev,gui,api]"
```

Run the quality gates before opening a pull request:

```bash
python -m ruff check .
python -m compileall -q raman_solver tests
python -m unittest discover -s tests -v
python -m build
python -m twine check dist/*
```

## Numerical changes

Changes to equations, interpolation, integration, shooting, defaults, or output
definitions must include self-contained numerical evidence. State the tested
invariants, backends, precision, tolerances, hardware, sample count, failure
count, and cross-backend error where applicable. Do not replace a failed sample
with a fabricated numerical value.

## Parameter files

Only contribute parameter files that you have the right to redistribute. Add
their source, units, conversion rules, license status, and SHA-256 checksum to
`docs/PARAMETER_PROVENANCE.md`. Do not commit proprietary VPI project files.

## Pull requests

Keep changes focused, add or update tests, update the changelog when behavior
changes, and use English for public code, comments, documentation, and UI text.
