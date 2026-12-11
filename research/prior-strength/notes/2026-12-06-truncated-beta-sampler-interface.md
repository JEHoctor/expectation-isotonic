# Truncated Beta Sampler Interface Implementation Plan (PR #62)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Simplify the truncated Beta strategy interface, document its contract, and test that contract.

**Architecture:** `GibbsSampler` alone owns the even/odd split. It asks a `TruncatedBetaSamplerMethod` for one state per block in a single `build` call, so strategies can share precomputation. Strategies with nothing to share subclass `IndependentTruncatedBetaSamplerMethod`.

**Tech Stack:** Python 3.14, NumPy `RandomState`, SciPy, pytest, uv, Just.

**Spec:** none; the decisions from our discussion are recorded below.

## Global Constraints

- Work on `dev/abstract-truncated-beta-sampler`, on top of the unpushed commit `43512a1`.
- Seeded draws must be bit-for-bit the same as before this plan.
- All strategies accept a leading chain dimension. `GibbsSampler` keeps looping over chains in this PR.
- States do not hold the RNG.
- `just check` passes after every task (run as `UV_NO_SYNC=1 just check`).
- Ruff `select = ["ALL"]`, 120 columns, Google docstrings; mypy strict and ty both pass.
- Commits end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`. No remote URL in commits or tracked files.
- This plan file stays untracked.

## Not in this PR

- Cleanups to revisit later: export the strategy classes from `expectation_isotonic.sampling`; stale `sampling/gibbs.py` path in `CLAUDE.md`; old function name in a `main.py` comment and the `dev/tests` docstring.
- Redoing PR #54 (tail handling) as a strategy, closed-form Beta(2,1)/(1,2), Bernstein mixture, composite sampler.
- Vectorizing the Gibbs sweep over chains.

## Review Focus

1. Unresolved tails: inverse CDF stays in bounds but its distribution can be wrong there (PR #54's subject). Documented on `InverseCDFSampler`; only bounds are tested.
2. `low == high`, including at 0 and 1: returns that value. (Task 2)
3. A one-position fit gives an empty second block: no error. (Tasks 2 and 3)
4. A strategy that writes into `low`/`high` would corrupt the Gibbs state: inputs stay unchanged. (Task 2)
5. Positions with different shapes in one block: each uses its own `alpha`/`beta`. (Task 2)

---

### Task 1: New interface and contract docstrings

**Files** (under `src/expectation_isotonic/sampling/gibbs/` unless shown otherwise):
- Modify: `truncated_beta/base.py`, `truncated_beta/inverse_cdf.py`, `truncated_beta/__init__.py`, `main.py`
- Test: `tests/test_gibbs_sampler.py`

**Interfaces (produces):**

```python
class TruncatedBetaSamplerState(ABC):
    @abstractmethod
    def sample(self, low: np.ndarray, high: np.ndarray, rng: RandomState) -> np.ndarray: ...

class TruncatedBetaSamplerMethod(ABC):
    @abstractmethod
    def build(self, *groups: tuple[np.ndarray, np.ndarray]) -> list[TruncatedBetaSamplerState]: ...

class IndependentTruncatedBetaSamplerMethod(TruncatedBetaSamplerMethod):
    def build(self, *groups): ...  # [self._build_single(alpha, beta) for alpha, beta in groups]

    @abstractmethod
    def _build_single(self, alpha: np.ndarray, beta: np.ndarray) -> TruncatedBetaSamplerState: ...
```

- `InverseCDFSampler(IndependentTruncatedBetaSamplerMethod)`; `InverseCDFSamplerState.sample` calls `_inverse_cdf_truncated_beta` (name unchanged).
- `GibbsSamplerState` fields: `block_one`, `block_two: TruncatedBetaSamplerState`, `rng`, `increasing`.
- `GibbsSampler.build`: `block_one, block_two = method.build((alpha[0::2], beta[0::2]), (alpha[1::2], beta[1::2]))`.

- [ ] **Step 1: Record seeded draws from the current code.** Write `baseline.py` in the session scratchpad. It saves, with `np.savez`, the draws from `GibbsSampler().build(alpha, beta, RandomState(7), increasing=inc).sample(points, 20)` for `n` in (1, 4, 5, 50), `inc` in (True, False), 3 chains, `alpha`/`beta` from `RandomState(n).uniform(1, 6, n)`, and `points` sorted uniforms (reversed when decreasing).

- [ ] **Step 2: Update the tests to the new interface.**
  - `_RecordingState.sample` records `(low.copy(), high.copy(), rng)`; each instance has a `block` number.
  - `_RecordingMethod(TruncatedBetaSamplerMethod).build(*groups)` records the groups and returns states 1 and 2, sharing one call log.
  - The delegation test asserts one `build` call with groups `(alpha[0::2], beta[0::2])` and `(alpha[1::2], beta[1::2])`; the expected bounds and draws stay as they are.
  - The moments test becomes `[state] = method.build((alpha, beta))`, then `state.sample(np.zeros((10_000, 5)), np.ones((10_000, 5)), rng)`, comparing `draws.mean(axis=0)` with `alpha / (alpha + beta)` at `atol=0.015`. The tiling goes away.

- [ ] **Step 3: Run `UV_NO_SYNC=1 uv run pytest tests/test_gibbs_sampler.py`.** Expected: FAIL (no `sample` / new `build` yet).

- [ ] **Step 4: Implement the interfaces above**, with this contract in the docstrings of `TruncatedBetaSamplerState.sample` and `TruncatedBetaSamplerMethod.build`:
  - `alpha`, `beta`: shape `(n_positions,)`, each at least 1.
  - `low`, `high`: same shape `(..., n_positions)`, `0 <= low <= high <= 1`.
  - Result: shape of `low`; independent draws from Beta(alpha, beta) truncated to `[low, high]`; always within the bounds.
  - Inputs are not modified. `low == high` and `n_positions == 0` are valid.
  - `build` returns one state per group, in order; groups may share precomputation.
  - `InverseCDFSampler` additionally notes that where floating point cannot resolve the interval's probability mass, draws stay in bounds but may not follow the distribution.

- [ ] **Step 5: Run `baseline.py` again into a second file and compare** every array with `np.array_equal`. Expected: all equal.

- [ ] **Step 6: Run `UV_NO_SYNC=1 just check`.** Expected: PASS.

- [ ] **Step 7: Commit** `Simplify the truncated Beta sampler interface`.

---

### Task 2: Contract tests for strategies

**Files:** Modify `tests/test_gibbs_sampler.py`

**Interfaces (consumes):** `method.build((alpha, beta))`, `state.sample(low, high, rng)`.

All tests are parametrized over one list, `STRATEGIES = [InverseCDFSampler()]`, so a new strategy is one added entry.

- [ ] **Step 1: Add the tests.**

```python
@pytest.mark.parametrize("method", STRATEGIES)
@pytest.mark.parametrize(
    ("alpha", "beta", "low", "high"),
    [(1, 1, 0.2, 0.7), (2, 1, 0.1, 0.4), (1, 2, 0.6, 0.95), (8, 3, 0.3, 0.35), (2.5, 3.7, 0.05, 0.9), (40, 60, 0.5, 0.6)],
)
def test_draws_follow_the_truncated_distribution(method, alpha, beta, low, high):
    [state] = method.build((np.full(3, alpha, dtype=float), np.full(3, beta, dtype=float)))
    draws = state.sample(np.full((10_000, 3), low), np.full((10_000, 3), high), RandomState(0))

    assert draws.shape == (10_000, 3)
    assert np.all((draws >= low) & (draws <= high))
    dist = stats.beta(alpha, beta)
    cdf = lambda x: (dist.cdf(x) - dist.cdf(low)) / (dist.cdf(high) - dist.cdf(low))
    for column in draws.T:
        assert stats.kstest(column, cdf).pvalue > 0.01


@pytest.mark.parametrize("method", STRATEGIES)
def test_draws_stay_in_bounds_for_tails_and_degenerate_intervals(method):
    alpha, beta = np.array([5000.0, 2.0, 3.0]), np.array([2.0, 5000.0, 3.0])
    low = np.array([[0.0, 0.999999, 0.0], [1e-3, 0.9, 1.0]])
    high = np.array([[1e-6, 1.0, 0.0], [1e-3, 0.9000001, 1.0]])
    original = low.copy(), high.copy()
    [state] = method.build((alpha, beta))
    draws = state.sample(low, high, RandomState(0))

    assert np.all((draws >= low) & (draws <= high))
    np.testing.assert_array_equal(low, original[0])
    np.testing.assert_array_equal(high, original[1])


@pytest.mark.parametrize("method", STRATEGIES)
@pytest.mark.parametrize("shape", [(0,), (3, 0)])
def test_empty_blocks_are_valid(method, shape):
    [state] = method.build((np.empty(0), np.empty(0)))
    assert state.sample(np.empty(shape), np.empty(shape), RandomState(0)).shape == shape
```

Add type annotations (mypy strict) and docstrings; replace the lambda with a nested `def` if ruff asks. The moments test from Task 1 stays: it covers different shapes within one block.

- [ ] **Step 2: Show the tests can fail.** Temporarily make `InverseCDFSamplerState.sample` pass `np.zeros_like(low), np.ones_like(high)`. Expected: the distribution and bounds tests FAIL. Revert; `git diff src` is empty.

- [ ] **Step 3: Run `UV_NO_SYNC=1 just check`.** Expected: PASS.

- [ ] **Step 4: Commit** `Test the truncated Beta sampler contract`.

---

### Task 3: Broader Gibbs delegation coverage

**Files:** Modify `tests/test_gibbs_sampler.py`

**Interfaces (consumes):** `_RecordingMethod` from Task 1, whose states return the interval midpoint.

- [ ] **Step 1: Make `_RecordingState.sample` assert `np.all(low <= high)`,** so swapped bounds in the decreasing case fail even though the midpoint is symmetric.

- [ ] **Step 2: Add the test.**

```python
@pytest.mark.parametrize("n_params", [1, 2, 4, 5])
@pytest.mark.parametrize("increasing", [True, False])
def test_gibbs_carries_state_across_rounds_and_chains(n_params, increasing):
    initial = np.sort(RandomState(1).uniform(size=(2, n_params)), axis=1)
    if not increasing:
        initial = initial[:, ::-1]
    original = initial.copy()
    ends = (0.0, 1.0) if increasing else (1.0, 0.0)

    expected = np.empty((2, 3, n_params))
    for chain in range(2):
        u = [ends[0], *initial[chain], ends[1]]
        for round_ in range(3):
            for first in (1, 2):
                for i in range(first, n_params + 1, 2):
                    u[i] = (u[i - 1] + u[i + 1]) / 2
            expected[chain, round_] = u[1:-1]

    ones = np.ones(n_params)
    method = _RecordingMethod()
    sampler = GibbsSampler(truncated_beta_sampler=method).build(ones, ones, RandomState(0), increasing=increasing)

    np.testing.assert_allclose(sampler.sample(initial, 3), expected)
    np.testing.assert_array_equal(initial, original)
```

- [ ] **Step 3: Run `UV_NO_SYNC=1 just check`.** Expected: PASS.

- [ ] **Step 4: Commit** `Cover Gibbs delegation across rounds, chains and lengths`.

---

### Task 4: Publish

- [ ] **Step 1:** `git log --oneline origin/dev/abstract-truncated-beta-sampler..HEAD` shows `43512a1` plus the three commits above.
- [ ] **Step 2:** `git push` to the PR branch. Do not merge.
