# Alternative preconditioning methods

`_precondition` (in `src/expectation_isotonic/__init__.py`) exists because PAVA pools tied points into flat
runs, and a flat run fed straight into Gibbs sampling gives every truncated-beta draw in the pool the same
`low`/`high` bounds as its neighbors, with no data-driven reason to break ties in one direction over another.
Preconditioning nudges each pool into a small increasing (or decreasing) ramp before sampling starts, so the
chain has somewhere to move locally without leaving the neighborhood of the isotonic-optimal solution.

## Today's method: linear ramp

The current (and, as of this writing, only) method is a fixed-strength linear ramp: each pool's values are
offset by a `np.linspace` between two endpoints derived from its immediate neighbor pools' values, scaled by
`preconditioning_strength`. It only looks at neighboring pool values — never at how the individual points
*within* a pool relate to each other or to the pool's own average.

## Motivation to explore alternatives

- The ramp shape is uninformed by the pool's own data. A pool made of two very unequal-weight, far-apart `y`
  values arguably wants a different ramp than a pool of many similar-weight, similar `y` values — the linear
  method treats them identically.
- `preconditioning_strength` is a single global knob. There's no mechanism for a method to decide, per pool,
  how far it's safe or useful to move.
- See the TODO.md item "Alternative preconditioning strategies" for the original prompt to look into this.

## A candidate under discussion: gradient-informed preconditioning

This is **not implemented**. It's being worked out in conversation, and is recorded here so the reasoning
isn't lost. Some of it is settled; some is still an open design question.

### Settled

For a pool with fitted value `p_k` (the isotonic solution's constant value on that pool), treating each point
`i` in the pool as if it could move independently, with its own target `unique_y[i]` and weight
`unique_sample_weight[i]`, the per-point log-loss `l_i(p) = -w_i*(y_i*log(p) + (1-y_i)*log(1-p))` has:

- `l_i'(p)  = w_i * (p - y_i) / (p*(1-p))`
- `l_i''(p) = w_i * [y_i/p² + (1-y_i)/(1-p)²]`
- `l_i'''(p) = w_i * [-2*y_i/p³ + 2*(1-y_i)/(1-p)³]`

Because each point's loss depends only on its own `p` before pooling, the pool's Hessian and third-order
tensor (as functions of a per-point prediction vector) are diagonal — there are no cross terms between
points. So for any direction vector `v` (one entry per point in the pool), the 1st/2nd/3rd directional
derivatives of the pool's loss along `v`, evaluated at `p_k`, are plain sums:

```
d1 = Σ l_i'(p_k)  * v_i
d2 = Σ l_i''(p_k) * v_i²
d3 = Σ l_i'''(p_k)* v_i³
```

`d1` is the ordinary gradient dotted with `v`; it's positive when `v` points toward *worse* solutions (away
from the pool optimum), since `p_k` is already the pool's loss-minimizing value.

The shape of `v` itself: take `g_i = l_i'(p_k)`, run weighted isotonic regression on `g` restricted to the
pool (same `increasing`/`decreasing` direction as the overall fit), giving a monotone `g_iso`. Subtract its
weighted mean to get `v = g_iso - weighted_mean(g_iso)`. (PAVA exactly preserves weighted sum, so `g_iso`
should already have ~zero weighted mean up to floating-point drift — this subtraction is a defensive
guard in the same spirit as the ULP clamps already used elsewhere in this module, not expected to do
meaningful work in exact arithmetic.)

### Open questions

1. **Combining `d1`/`d2`/`d3` into a step size.** The original, first-order-only idea was: treat `d1` as the
   rate of an Exponential distribution and move by its mean, `1/d1`. One proposed generalization: treat
   `d1, d2, d3` as the Taylor coefficients of a *hazard rate* `hazard(t) ≈ d1 + d2*t + (d3/2)*t²` (this is
   exactly `d/dt` of the loss's own cubic Taylor expansion in `t`), define the survival function
   `S(t) = exp(-∫₀ᵗ hazard(s)ds)`, and take the step size as `E[t] = ∫₀^∞ S(t)dt` — which reduces to the
   original `1/d1` when `d2 = d3 = 0`. This isn't confirmed as the right generalization.

2. **Choosing `v` isn't just shaping-then-sizing.** The current framing turns this into an optimization:
   pick `v`, pointing into the locally feasible region, that maximizes the estimated step size from (1).
   That's a real search over directions, not a single heuristic formula.

3. **What "feasible" means is constraint-dependent, and some constraints are barely satisfied.** Whether a
   direction `v` is feasible depends on the neighbor-pool gaps it would have to cross, and PAVA's blocks only
   tell us which constraints are *exactly* tight (that's what made them one pool) — not which are *nearly*
   tight. The proposal is an active-set-style approach: order the not-quite-tight neighbor gaps by
   increasing slack, and tentatively treat the smallest-slack ones as tight to get several candidate
   preconditioned solutions, rather than committing to one.

None of (1)-(3) has a settled formulation yet, and none of this is coded. Working it out analytically first
risks over-fitting the theory to intuition rather than to how the chains actually behave.

## Plan

1. Give the library a pluggable preconditioning-method interface (`preconditioning_method`), so alternative
   strategies can be defined, swapped, and compared without forking `_build_y` — see
   `PreconditioningContext` in `src/expectation_isotonic/__init__.py`.
2. Build dev-side tooling to fit the same data under several preconditioning methods (same `random_state`)
   and compare their Gibbs diagnostics — mixing, chain means, and the PCA visualizations being added
   alongside this (3D, KDE-overlay, depth-colored).
3. Only after that tooling exists, prototype gradient-informed preconditioning (and any other ideas)
   empirically against real chains, before settling on a formulation or considering it as a new default.
