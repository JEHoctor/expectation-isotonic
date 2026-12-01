"""Expectation isotonic regression."""

from expectation_isotonic.main import (
    DEFAULT_INITIALIZATION_METHOD,
    DEFAULT_MCMC_SAMPLER_METHOD,
    DEFAULT_TERMINATION_METHOD,
    EIRDiagnostics,
    ExpectationIsotonicRegression,
    InvalidParameterError,
    MCMCConvergenceError,
)
from expectation_isotonic.main import _check_sample_weight as _check_sample_weight
from expectation_isotonic.main import _make_unique as _make_unique

__all__ = [
    "DEFAULT_INITIALIZATION_METHOD",
    "DEFAULT_MCMC_SAMPLER_METHOD",
    "DEFAULT_TERMINATION_METHOD",
    "EIRDiagnostics",
    "ExpectationIsotonicRegression",
    "InvalidParameterError",
    "MCMCConvergenceError",
]
