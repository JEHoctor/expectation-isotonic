import pytest

from expectation_isotonic.termination import FixedDrawCount


@pytest.fixture
def ten_rounds() -> FixedDrawCount:
    """Terminate sampling after ten draws per chain."""
    return FixedDrawCount(rounds=10, batch_size=10)
