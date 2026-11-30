# Expectation Isotonic Regression

Post-hoc calibration technique for binary classification.

## Documentation

- [Tuning with GridSearchCV](docs/grid-search.md) covers scoring and convergence.
- [Preconditioning](docs/preconditioning.md) describes the gradient-informed preconditioning design.
- [CI test policy](docs/ci-tests.md) explains when tests run in CI.

## Dev dependencies

When installing the development workspace (such as with the provided `just sync` command, which runs
`uv sync --all-packages`), you will need a C/C++ compiler and the `Python.h` header file matching the version of Python
in this repo (currently 3.14, but see `.python-version`, which is authoritative).
This is because the dev workspace requires `probmetrics[extra]`, which requires `splinecalib`, which only ships as an
sdist with a C/C++ build step.

Fedora:
```bash
sudo dnf install gcc python3.14-devel
```

Ubuntu:
```bash
sudo apt-get install build-essential python3.14-dev
```

The dev package also depends indirectly on PyTorch. You can cause `uv` to replace the PyTorch package with the version
with the right backend by running this after installing the venv:

```bash
uv pip install --torch-backend=auto --reinstall torch
```
