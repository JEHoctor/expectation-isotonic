Additional detail on this PR (written by Claude Code).

**Interface** (`sampling/gibbs/truncated_beta/`)
- `TruncatedBetaSamplerState.sample(low, high, rng)` draws once per position; leading axes such as chains are vectorized.
- `TruncatedBetaSamplerMethod.build(*groups)` takes several `(alpha, beta)` groups at once, so a strategy can share precomputation between them.
- `IndependentTruncatedBetaSamplerMethod` is a base class for strategies that only need `_build_single`.
- `InverseCDFSampler` is the one implementation, and the default.

**Contract**
- Every draw lies in the closed interval `[low, high]`. Accuracy of the distribution is limited by each implementation's floating-point arithmetic.
- Shapes must be in `[1, MAX_SHAPE]`, where `MAX_SHAPE = 1e15`. Inverse CDF returned NaN or raised from about `1e16` in a probe with SciPy 1.18.0.

**Behaviour changes**
- `GibbsSampler` now raises `ValueError` for shapes outside that range, which in `fit` means a very large total sample weight at one X value. `GibbsSampler(validate_shapes=False)` skips the check for testing and numerical evaluation.
- All dataclasses are now frozen, keyword-only and slotted, including `LinearPreconditioningInitialization` and the two in `dev/`.

**Tests**
- Contract tests in `tests/test_truncated_beta_samplers.py`; add new strategies to `STRATEGIES`. No KS or other hypothesis tests. One seeded test checks draws against a wide tolerance, using very concentrated shapes.
- `tests/test_gibbs_sampler.py` covers the even/odd split, neighbor bounds, state across rounds and chains, and shape validation.

**Follow-ups**
- Redo #54 as a strategy after this merges.
- Scripts comparing strategies with KS tests, in a separate PR.
