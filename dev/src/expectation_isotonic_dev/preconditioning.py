"""Tooling for comparing alternative preconditioning methods against the same data.

See docs/preconditioning.md for why preconditioning exists and the design space around it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from expectation_isotonic_dev.dev_eir import DevEIR

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np

    from expectation_isotonic import PreconditioningMethod

__all__ = ["fit_with_preconditioning_methods"]


def fit_with_preconditioning_methods(
    X: np.ndarray,
    y: np.ndarray,
    methods: Mapping[str, Literal["linear"] | PreconditioningMethod],
    *,
    random_state: int | None = None,
    **fit_kwargs: Any,  # noqa: ANN401 # ignore any-type, this forwards arbitrary DevEIR constructor kwargs
) -> dict[str, DevEIR]:
    """Fit the same data once per preconditioning method, all with the same random_state, for comparison.

    Every other DevEIR constructor argument (gibbs_rounds, n_chains, increasing, etc.) is shared across all
    methods; pass it through fit_kwargs. Using the same random_state for every fit means any difference in the
    resulting chains (e.g. via DevEIR's plot_gibbs_chains_pca) is attributable to the preconditioning method, not
    to independent randomness.

    Args:
        X (np.ndarray): Training data.
        y (np.ndarray): Training target.
        methods (Mapping[str, Literal["linear"] | PreconditioningMethod]): Preconditioning methods to compare,
            keyed by a name of your choosing (used as the dict key in the return value).
        random_state (int | None, optional): Random state shared by every fit. Defaults to None.
        **fit_kwargs (Any): Additional keyword arguments forwarded to every `DevEIR(...)` constructor call, e.g.
            `gibbs_rounds`, `n_chains`, `increasing`.

    Returns:
        dict[str, DevEIR]: One fitted DevEIR per entry in `methods`, under the same keys.
    """
    return {
        name: DevEIR(preconditioning_method=method, random_state=random_state, **fit_kwargs).fit(X, y)
        for name, method in methods.items()
    }
