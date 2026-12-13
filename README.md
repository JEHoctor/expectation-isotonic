# Expectation Isotonic Regression

Post-hoc calibration technique for binary classification.

## Documentation

- [Tuning with GridSearchCV](docs/grid-search.md) covers scoring and convergence.
- [Preconditioning](docs/preconditioning.md) describes the gradient-informed preconditioning design.
- [CI test policy](docs/ci-tests.md) explains when tests run in CI.
- [Branches](docs/branches.md) explains branch names and what it takes to reach `main`.

## Dev dependencies

When installing the development workspace with `just sync`, you will need a C/C++ compiler and the `Python.h` header file matching the version of Python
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

The workbench uses PyTorch and XGBoost. Install the workspace with:

```bash
just sync
```

This selects CUDA 13.2 when `nvidia-smi` reports a compatible driver, and CPU otherwise. Detection is a convenience and cannot verify GPU architecture or runtime access. Override it if necessary:

```bash
just sync cpu
just sync cuda
```

The CPU choice uses CPU-only Torch and, on supported platforms, `xgboost-cpu`; the CUDA choice uses CUDA Torch and GPU-capable XGBoost. CI explicitly selects the CPU choice. After syncing, the `just` check and test recipes use the existing environment without changing the selected backend. When running tools directly, use `uv run --no-sync` to preserve it. Run `just sync` again when dependencies change.
